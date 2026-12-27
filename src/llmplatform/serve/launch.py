"""Start an inference server, wait for readiness, run a command against it, and stop it."""

import argparse
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlsplit

import httpx

from llmplatform.common.loopback import exempt_loopback, http_client
from llmplatform.serve.adapter_kernels import prepare_adapters
from llmplatform.serve.engines import (
    DisaggregationSpec,
    ServerSpec,
    SpeculativeSpec,
    build_command,
    build_env,
)
from llmplatform.serve.ports import free_ports, listener_problem

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_READY_TIMEOUT_SECONDS = 1800.0
POLL_INTERVAL_SECONDS = 3.0
HEALTH_TIMEOUT_SECONDS = 5.0
# a server that runs answers its health check long before this
UNREACHABLE_AFTER_SECONDS = 45.0
# written to the log when a server starts to accept requests: vLLM and SGLang, then llama.cpp
STARTED_MESSAGES = (b"Application startup complete", b"server is listening")
PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
TERMINATE_GRACE_SECONDS = 30.0
PLACEHOLDER_BASE_URL = "{base_url}"
PLACEHOLDER_OPENAI_URL = "{openai_url}"
PLACEHOLDER_METRICS_URL = "{metrics_url}"
PLACEHOLDER_PORT = "{port}"


# ============= Readiness =============


class ServerStartError(RuntimeError):
    """Raised when a server exits early or never becomes healthy."""


def health_problem(client: httpx.Client, url: str) -> tuple[str | None, bool]:
    """
    Ask for the health of a server once.

    Returns
    -------
    problem : str or None
        What went wrong, or ``None`` for a healthy server.
    loading : bool
        Whether the server answered that it is not ready yet, which SGLang and llama.cpp do.
    """
    try:
        status = client.get(url).status_code
    except httpx.TransportError as error:
        return f"{type(error).__name__}: {error}", False
    if status == httpx.codes.OK:
        return None, False
    return f"status {status}", status == httpx.codes.SERVICE_UNAVAILABLE


def port_is_open(url: str) -> bool:
    """Return whether something accepts connections at the address of ``url``, without HTTP."""
    address = urlsplit(url)
    try:
        socket.create_connection((address.hostname, address.port), timeout=1.0).close()
    except OSError:
        return False
    return True


def log_says_started(path: Path, start: int) -> bool:
    """Return whether the log of a server, read from ``start``, says that it accepts requests."""
    with open(path, "rb") as handle:
        handle.seek(start)
        text = handle.read()
    return any(message in text for message in STARTED_MESSAGES)


def proxy_note() -> str:
    """Name the proxy variables that are set; their values can hold a password."""
    names = [
        name for name in PROXY_VARIABLES if os.environ.get(name) or os.environ.get(name.upper())
    ]
    return f"proxy variables set: {', '.join(names) or 'none'}"


def wait_for_health(
    url: str,
    timeout: float,
    process: subprocess.Popen[Any] | None = None,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    interval: float | None = None,
    is_up: Callable[[], bool] | None = None,
) -> None:
    """
    Poll ``url`` until it answers 200.

    Parameters
    ----------
    url : str
        Health endpoint.
    timeout : float
        Seconds to wait before giving up.
    process : Popen, optional
        Server process; its early exit aborts the wait immediately.
    is_up : callable, optional
        Tells whether the server runs, by a sign other than the health check. When it runs and the
        check still fails for ``UNREACHABLE_AFTER_SECONDS``, requests do not reach it, and waiting
        longer would not help. The default looks for an open port.
    """
    http = client or http_client(timeout=HEALTH_TIMEOUT_SECONDS)
    up = is_up or (lambda: port_is_open(url))
    deadline = clock() + timeout
    up_since: float | None = None
    problem: str | None = "no check was made"
    while clock() < deadline:
        if process is not None and process.poll() is not None:
            raise ServerStartError(f"server exited with status {process.returncode} before ready")
        problem, loading = health_problem(http, url)
        if problem is None:
            return
        if loading or not up():
            up_since = None
        elif up_since is None:
            up_since = clock()
        elif clock() - up_since >= UNREACHABLE_AFTER_SECONDS:
            raise ServerStartError(
                f"server is up but unreachable: {url} gave {problem} for "
                f"{clock() - up_since:.0f} s; {proxy_note()}"
            )
        sleep(POLL_INTERVAL_SECONDS if interval is None else interval)
    raise ServerStartError(f"server not healthy after {timeout:.0f} s at {url}: {problem}")


def missing_models(client: httpx.Client, url: str, names: list[str]) -> str | None:
    """Return which of ``names`` the server at ``url`` does not list, or ``None`` for all listed."""
    try:
        response = client.get(url)
        response.raise_for_status()
        listed = [str(card["id"]) for card in response.json()["data"]]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
        return f"{url} lists no models: {type(error).__name__}: {error}"
    missing = [name for name in names if name not in listed]
    return f"the server has {listed} and not {missing}" if missing else None


# ============= Process =============


class ManagedProcess:
    """
    Context manager owning one background process, its log file, and its readiness probe.

    Other people's servers run on the same machine of a cluster. A healthy answer therefore counts
    only when the process that listens on the port is the one started here.
    """

    def __init__(
        self,
        command: list[str],
        health_url: str,
        log_path: str | Path,
        env: dict[str, str] | None = None,
        ready_timeout: float = DEFAULT_READY_TIMEOUT_SECONDS,
    ) -> None:
        self.command = command
        self.health_url = health_url
        self.log_path = Path(log_path)
        self.env = env or {}
        self.ready_timeout = ready_timeout
        self.process: subprocess.Popen[bytes] | None = None
        self._log_handle: BinaryIO | None = None

    def start(self) -> None:
        """
        Launch the process in its own session and wait until it is healthy.

        This machine is added to the proxy exceptions first, for the server and for every program
        that this process starts to send requests to it.
        """
        exempt_loopback()
        if port_is_open(self.health_url):
            raise ServerStartError(
                f"another server already answers at {self.health_url}; "
                "without a port of its own, a server gets a free one"
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("starting process", extra={"command": " ".join(self.command)})
        log_handle = open(self.log_path, "ab")  # noqa: SIM115 - closed in stop()
        self._log_handle = log_handle
        log_start = log_handle.tell()
        self.process = subprocess.Popen(
            self.command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, **self.env},
            start_new_session=True,
        )
        try:
            wait_for_health(
                self.health_url,
                self.ready_timeout,
                self.process,
                is_up=lambda: (
                    port_is_open(self.health_url) or log_says_started(self.log_path, log_start)
                ),
            )
            self.check_identity(self.process)
        except ServerStartError:
            self.stop()
            raise

    def check_identity(self, process: subprocess.Popen[bytes]) -> None:
        """Raise unless the healthy server is the process that was started, or a child of it."""
        problem = listener_problem(int(urlsplit(self.health_url).port or 0), process.pid)
        if problem is not None:
            raise ServerStartError(f"the server that answers is not the one of this job: {problem}")

    def stop(self) -> None:
        """Terminate the process group, escalating to SIGKILL after a grace period."""
        process = self.process
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None
        self.process = None

    def __enter__(self) -> "ManagedProcess":
        self.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()


class ManagedServer(ManagedProcess):
    """A ``ManagedProcess`` that runs an inference server described by a ``ServerSpec``."""

    def __init__(
        self,
        spec: ServerSpec,
        log_path: str | Path,
        ready_timeout: float = DEFAULT_READY_TIMEOUT_SECONDS,
        python: str | None = None,
    ) -> None:
        super().__init__(
            build_command(spec, python), spec.health_url(), log_path, build_env(spec), ready_timeout
        )
        self.spec = spec

    def check_identity(self, process: subprocess.Popen[bytes]) -> None:
        """Raise unless the server is the one that was started and lists all of its models."""
        super().check_identity(process)
        names = self.spec.model_names()
        if not names:
            return
        with http_client(timeout=HEALTH_TIMEOUT_SECONDS) as client:
            problem = missing_models(client, f"{self.spec.openai_url()}/models", names)
        if problem is not None:
            raise ServerStartError(problem)


# ============= CLI =============


def substitute(arguments: list[str], spec: ServerSpec) -> list[str]:
    """Replace URL placeholders in a command with the running server's addresses."""
    mapping = {
        PLACEHOLDER_BASE_URL: spec.base_url(),
        PLACEHOLDER_OPENAI_URL: spec.openai_url(),
        PLACEHOLDER_METRICS_URL: spec.metrics_url(),
        PLACEHOLDER_PORT: str(spec.resolved_port()),
    }
    result = []
    for argument in arguments:
        for token, value in mapping.items():
            argument = argument.replace(token, value)
        result.append(argument)
    return result


def spec_from_args(args: argparse.Namespace) -> ServerSpec:
    """Build a ``ServerSpec`` from parsed command-line options."""
    speculative = None
    if args.draft_model:
        speculative = SpeculativeSpec(
            draft_model_path=args.draft_model,
            num_steps=args.spec_steps,
            eagle_topk=args.spec_topk,
            num_draft_tokens=args.spec_draft_tokens,
        )
    disaggregation = None
    if args.disaggregation_mode:
        disaggregation = DisaggregationSpec(
            mode=args.disaggregation_mode,
            transfer_backend=args.transfer_backend,
            bootstrap_port=args.bootstrap_port,
        )
    binary = None
    if args.llama_cpp_dir:
        from llmplatform.quantize.gguf import resolve_tool

        binary = resolve_tool(args.llama_cpp_dir, "serve")
    return ServerSpec(
        engine=args.engine,
        model_path=args.model,
        port=args.port,
        served_model_name=args.served_model_name,
        quantization=args.quantization,
        prefix_cache=not args.no_prefix_cache,
        max_model_len=args.max_model_len,
        mem_fraction=args.mem_fraction,
        gpu_ids=[int(item) for item in args.gpu_ids.split(",")] if args.gpu_ids else None,
        extra_args=args.server_arg,
        speculative=speculative,
        disaggregation=disaggregation,
        binary=binary,
        env_extra=dict(item.split("=", 1) for item in args.env),
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the parser for ``python -m llmplatform.serve.launch``."""
    parser = argparse.ArgumentParser(
        description="Run a command against a managed inference server. Put the command after --; "
        "{base_url}, {openai_url}, {metrics_url}, and {port} are replaced with its addresses."
    )
    parser.add_argument("--engine", choices=["sglang", "vllm", "llamacpp"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=None, help="default: any free port")
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--mem-fraction", type=float, default=None)
    parser.add_argument("--gpu-ids", default=None, help="comma-separated GPU indices")
    parser.add_argument("--server-arg", action="append", default=[])
    parser.add_argument("--draft-model", default=None)
    parser.add_argument("--spec-steps", type=int, default=2)
    parser.add_argument("--spec-topk", type=int, default=1)
    parser.add_argument("--spec-draft-tokens", type=int, default=3)
    parser.add_argument("--disaggregation-mode", choices=["prefill", "decode"], default=None)
    parser.add_argument("--transfer-backend", default="nixl")
    parser.add_argument("--bootstrap-port", type=int, default=None)
    parser.add_argument("--env", action="append", default=[], help="extra KEY=VALUE for the server")
    parser.add_argument("--llama-cpp-dir", default=None, help="built llama.cpp checkout")
    parser.add_argument("--log", default="logs/server.log")
    parser.add_argument("--ready-timeout", type=float, default=DEFAULT_READY_TIMEOUT_SECONDS)
    parser.add_argument(
        "--print-command", action="store_true", help="print the server command only"
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Start the server, run the trailing command, stop the server, return the command's status."""
    args = build_parser().parse_args(argv)
    spec = spec_from_args(args)
    if args.print_command:
        print(" ".join(build_command(spec)))
        return 0
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        raise SystemExit("a command to run after -- is required")
    if spec.port is None:
        (spec.port,) = free_ports(1)
    prepare_adapters(spec, Path(args.log).parent / "adapter_kernels")
    with ManagedServer(spec, args.log, args.ready_timeout):
        completed = subprocess.run(substitute(command, spec), check=False)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
