"""A job uses its own server, also when another one runs on the same machine."""

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from llmplatform.serve import engines, launch, ports
from llmplatform.serve.engines import ServerSpec
from llmplatform.serve.launch import ServerStartError
from llmplatform.serve.ports import free_ports, is_free, listener_problem

pytestmark = pytest.mark.unit

# a server process in place of vLLM: healthy at once, knows its models, refuses all others with
# 404, writes the path of every request to a file, and can share its port as vLLM does
ENGINE = """
import http.server, json, socket, sys, time

port, delay, share, log, *names = sys.argv[1:]

class Handler(http.server.BaseHTTPRequestHandler):
    def reply(self, status, body):
        with open(log, "a") as handle:
            handle.write(self.path + "\\n")
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {"data": [{"id": name} for name in names]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        known = body["model"] in names
        self.reply(200 if known else 404, {"answered_by": names})

    def log_message(self, *args):
        pass

class Server(http.server.ThreadingHTTPServer):
    allow_reuse_port = share == "share"

time.sleep(float(delay))
server = Server(("127.0.0.1", int(port)), Handler)
print("listening", flush=True)
server.serve_forever()
"""
# a program in place of the scoring command: one request for the model of the job
CLIENT = """
import json, sys, urllib.request

url, model, output = sys.argv[1:]
body = json.dumps({"model": model}).encode()
request = urllib.request.Request(url + "/chat/completions", body)
open(output, "w").write(urllib.request.urlopen(request, timeout=5).read().decode())
"""
OURS = "contracts_grpo/checkpoint-50"

StartServer = Callable[..., tuple[int, Path, "subprocess.Popen[bytes]"]]


def engine_command(port: int, log: Path, *names: str, delay: float = 0, share: bool = False) -> Any:
    options = [str(port), str(delay), "share" if share else "alone", str(log), *names]
    return [sys.executable, "-c", ENGINE, *options]


def requests_to(log: Path) -> list[str]:
    return log.read_text().split() if log.is_file() else []


@pytest.fixture()
def start(tmp_path: Path) -> Iterator[StartServer]:
    """Start servers that belong to nobody's job, and stop them after the test."""
    running: list[subprocess.Popen[bytes]] = []

    def run(name: str, port: int | None = None, **options: Any) -> Any:
        chosen = port or free_ports(1)[0]
        log = tmp_path / f"{name}-{len(running)}.log"
        process = subprocess.Popen(
            engine_command(chosen, log, name, **options),
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        running.append(process)
        assert process.stdout is not None and process.stdout.readline() == b"listening\n"
        return chosen, log, process

    yield run
    for process in running:
        process.kill()
        process.communicate()


@pytest.fixture()
def job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Run the launcher like the scoring job does, with a small server in place of vLLM."""
    monkeypatch.setattr(launch, "POLL_INTERVAL_SECONDS", 0.1)
    answer, log = tmp_path / "answer.json", tmp_path / "ours.log"

    def run(*options: str, names: tuple[str, ...] = ("/m", OURS), delay: float = 0) -> Any:
        monkeypatch.setattr(
            launch,
            "build_command",
            lambda spec, python=None: engine_command(
                spec.resolved_port(), log, *names, delay=delay
            ),
        )
        lora = ["--lora-modules", f"{OURS}=/adapters/50"]
        launch.main(
            ["--engine", "vllm", "--model", "/m", *options, "--log", str(tmp_path / "vllm.log")]
            + [f"--server-arg={item}" for item in lora]
            + ["--", sys.executable, "-c", CLIENT, "{openai_url}", OURS, str(answer)]
        )
        return json.loads(answer.read_text())["answered_by"]

    return run


# ============= Another server on the machine =============


def test_a_job_gets_a_port_of_its_own(
    job: Callable[..., Any], start: StartServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other server holds the port that vLLM uses by default."""
    port, log, _ = start("their-model")
    monkeypatch.setitem(engines.DEFAULT_PORTS, "vllm", port)
    assert job() == ["/m", OURS]
    assert requests_to(log) == []


def test_a_port_that_is_taken_is_refused_before_anything_starts(
    job: Callable[..., Any], start: StartServer, tmp_path: Path
) -> None:
    port, log, _ = start("their-model")
    with pytest.raises(ServerStartError, match="another server already answers"):
        job("--port", str(port))
    assert requests_to(log) == [] and not (tmp_path / "vllm.log").exists()


@pytest.mark.parametrize("delay", [0, 30])
def test_a_healthy_answer_of_another_server_is_not_accepted(
    job: Callable[..., Any],
    start: StartServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delay: float,
) -> None:
    """
    The other server takes the port after it was found free.

    It is healthy while the job's own server still starts, or has just failed to open the port.
    """
    port, log, _ = start("their-model")
    monkeypatch.setattr(launch, "free_ports", lambda count: [port])
    seen = iter([False])
    monkeypatch.setattr(launch, "port_is_open", lambda url: next(seen, True))
    began = time.monotonic()
    with pytest.raises(ServerStartError, match="belongs to another process|exited with status 1"):
        job(delay=delay)
    assert time.monotonic() - began < 20
    # a health check at most, and no prompt
    assert set(requests_to(log)) <= {"/health"} and not (tmp_path / "answer.json").exists()


def test_two_servers_that_share_a_port_are_noticed(start: StartServer) -> None:
    """vLLM lets servers of one user open the same port, and each gets some of the requests."""
    port, _, first = start("first", share=True)
    assert listener_problem(port, first.pid) is None
    _, _, second = start("second", port, share=True)
    for process in (first, second):
        assert listener_problem(port, process.pid) == f"port {port} belongs to another process"


# ============= Models =============


def test_a_server_without_the_model_gets_no_request(
    job: Callable[..., Any], tmp_path: Path
) -> None:
    with pytest.raises(ServerStartError, match=re.escape(f"['/m'] and not ['{OURS}']")):
        job(names=("/m",))
    assert not (tmp_path / "answer.json").exists()


def test_the_names_that_a_job_may_use_come_from_its_server_options() -> None:
    lora = [
        "--enable-lora",
        "--lora-modules",
        "a/checkpoint-1=/x",
        "b=/y=z",
        "--max-lora-rank",
        "32",
    ]
    assert ServerSpec("vllm", "/m", extra_args=lora).model_names() == ["/m", "a/checkpoint-1", "b"]
    assert ServerSpec("sglang", "/m", served_model_name="teacher").model_names() == ["teacher"]
    # llama.cpp answers to every name
    assert ServerSpec("llamacpp", "/m.gguf").model_names() == []


@pytest.mark.parametrize("body", [b"", b"[]", b'{"data": [{}]}'])
def test_a_server_that_lists_no_models_is_refused(body: bytes) -> None:
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    )
    assert "lists no models" in str(launch.missing_models(client, "http://x/v1/models", ["m"]))


# ============= Ports =============


def test_free_ports_are_different_and_not_in_use(
    start: StartServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    port, _, _ = start("their-model")
    assert not is_free(port)
    monkeypatch.setattr(ports, "FIRST_PORT", port - 1)
    monkeypatch.setattr(ports, "LAST_PORT", port + 1)
    monkeypatch.setattr(ports, "is_free", lambda number: number != port)
    assert set(free_ports(2)) == {port - 1, port + 1}
    with pytest.raises(RuntimeError, match="no 3 free ports"):
        free_ports(3)


def linux_tables(
    root: Path, sockets: dict[str, tuple[int, str]], processes: dict[int, Any]
) -> Path:
    """Write the files of /proc that name the owner of a port."""
    (root / "net").mkdir(parents=True)
    head = "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid\n"
    rows = [
        f"   {i}: 0100007F:{port:04X} 00000000:0000 {state} 00000000:00000000 00:00000000 "
        f"00000000  1000        0 {inode} 1 0000000000000000 100 0 0 10 0\n"
        for i, (inode, (port, state)) in enumerate(sockets.items())
    ]
    (root / "net/tcp").write_text(head + "".join(rows))
    for number, (session, inodes) in processes.items():
        folder = root / str(number) / "fd"
        folder.mkdir(parents=True)
        (root / str(number) / "stat").write_text(f"{number} (vllm (api) 1) S 1 7 {session} 0 -1\n")
        os.symlink("/dev/null", folder / "0")
        for i, inode in enumerate(inodes, start=3):
            os.symlink(f"socket:[{inode}]", folder / str(i))
    return root


@pytest.mark.parametrize(
    ("sockets", "problem"),
    [
        # a child of the server listens; another port and an open connection do not matter
        ({"11": (8000, "0A"), "99": (9000, "0A"), "98": (8000, "01")}, None),
        ({"22": (8000, "0A")}, "port 8000 belongs to another process"),
        ({"11": (8000, "0A"), "22": (8000, "0A")}, "port 8000 belongs to another process"),
        ({"11": (9000, "0A")}, "no process that listens on port 8000 could be found"),
    ],
)
def test_the_owner_of_a_port_is_read_from_the_tables_of_linux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sockets: dict[str, tuple[int, str]],
    problem: str | None,
) -> None:
    processes = {40: (40, []), 41: (40, ["11"]), 50: (50, ["22"])}
    monkeypatch.setattr(ports, "PROC", linux_tables(tmp_path / "proc", sockets, processes))
    assert listener_problem(8000, 40) == problem


def test_no_job_names_a_port(root: Path) -> None:
    for path in sorted((root / "jobs").glob("*.sh")):
        text = path.read_text()
        for command in ("scripts/bench.py agent", "scripts/speculative.py run"):
            assert text.count(command) == text.count("--port '{port}'") or command not in text
        assert not re.search(r"--port[ =]\"?\$?[A-Z0-9]|\b(8000|8080|30000)\b", text), path.name
