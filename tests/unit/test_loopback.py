"""Servers on this machine are reached directly when the environment names a proxy."""

import json
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from llmplatform.common.loopback import async_http_client, exempt_loopback, http_client
from llmplatform.serve import launch
from llmplatform.serve.launch import (
    UNREACHABLE_AFTER_SECONDS,
    ManagedProcess,
    ServerStartError,
    wait_for_health,
)

pytestmark = pytest.mark.unit

PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy")

# a server process that says it is up and answers every request with the status given first
SERVER_SCRIPT = """
import http.server, sys

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"data": [{"id": "/m"}]}'
        self.send_response(int(sys.argv[1]))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

print("INFO:     Application startup complete.", flush=True)
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""


@dataclass
class Recorder:
    """An HTTP server that keeps the target of every request."""

    url: str
    targets: list[str] = field(default_factory=list)


def serve(status: int) -> Iterator[Recorder]:
    """Answer every request with ``status`` on a free port."""
    recorder = Recorder("")

    class Handler(BaseHTTPRequestHandler):
        def answer(self) -> None:
            recorder.targets.append(self.path)
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_GET = do_POST = do_CONNECT = answer  # noqa: N815 - names of the base class

        def log_message(self, format: str, *args: object) -> None:
            """Keep the test output quiet."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    recorder.url = f"http://127.0.0.1:{server.server_port}"
    Thread(target=server.serve_forever, daemon=True).start()
    yield recorder
    server.shutdown()
    server.server_close()


@pytest.fixture()
def server() -> Iterator[Recorder]:
    yield from serve(200)


@pytest.fixture()
def proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    """A proxy that refuses every request, set for all programs without an exception."""
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for recorder in serve(502):
        for name in PROXY_VARIABLES:
            monkeypatch.setenv(name, recorder.url)
            monkeypatch.setenv(name.upper(), recorder.url)
        yield recorder


@pytest.fixture()
def free_port() -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    server.server_close()
    return server.server_port


# ============= Clients =============


def test_the_fake_proxy_catches_a_plain_client(server: Recorder, proxy: Recorder) -> None:
    assert httpx.get(f"{server.url}/health").status_code == 502
    assert proxy.targets and not server.targets


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_clients_reach_this_machine_directly(server: Recorder, proxy: Recorder, host: str) -> None:
    url = server.url.replace("127.0.0.1", host)
    with http_client() as client:
        assert client.get(f"{url}/health").status_code == 200

    async def fetch() -> int:
        async with async_http_client() as client:
            return (await client.get(f"{url}/health")).status_code

    import asyncio

    assert asyncio.run(fetch()) == 200
    assert server.targets == ["/health", "/health"] and not proxy.targets


def test_other_hosts_still_use_the_proxy(proxy: Recorder) -> None:
    with http_client() as client:
        assert client.get("http://example.invalid/data").status_code == 502
    assert proxy.targets == ["http://example.invalid/data"]


def test_no_module_builds_a_client_of_its_own(root: Path) -> None:
    """A client built elsewhere would send local requests to the proxy again."""
    own = re.compile(r"httpx\.(Async)?Client\((?!transport=)")
    found = [
        path.relative_to(root).as_posix()
        for path in sorted((root / "src").rglob("*.py"))
        if own.search(path.read_text(encoding="utf-8"))
    ]
    assert found == ["src/llmplatform/common/loopback.py"]


# ============= Environment =============


@pytest.mark.parametrize(
    ("before", "lower", "upper"),
    [
        ({}, "127.0.0.1,localhost,::1", "127.0.0.1,localhost,::1"),
        (
            {"NO_PROXY": "internal.example"},
            "internal.example,127.0.0.1,localhost,::1",
            "internal.example,127.0.0.1,localhost,::1",
        ),
        (
            {"no_proxy": "localhost, a.example", "NO_PROXY": "b.example"},
            "localhost,a.example,127.0.0.1,::1",
            "b.example,127.0.0.1,localhost,::1",
        ),
    ],
)
def test_loopback_is_added_to_the_exceptions(before: dict, lower: str, upper: str) -> None:
    environment = dict(before)
    exempt_loopback(environment)
    assert (environment["no_proxy"], environment["NO_PROXY"]) == (lower, upper)
    again = dict(environment)
    exempt_loopback(again)
    assert again == environment


def test_programs_started_next_to_a_server_reach_it(
    proxy: Recorder, free_port: int, tmp_path: Path
) -> None:
    """Clients of the engines are separate programs that only read the environment."""
    client = (
        "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=5).status)"
    )
    url = f"http://127.0.0.1:{free_port}/health"
    command = [sys.executable, "-c", SERVER_SCRIPT, "200", str(free_port)]
    with ManagedProcess(command, url, tmp_path / "server.log", ready_timeout=30):
        done = subprocess.run([sys.executable, "-c", client, url], capture_output=True, text=True)
    assert done.stdout.strip() == "200", done.stderr
    assert not proxy.targets


# ============= Unreachable servers =============


class Clock:
    """Time that only passes while the code sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def wait(clock: Clock, answer: Callable[[], httpx.Response], up: Callable[[], bool]) -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda _: answer()))
    wait_for_health("http://x/health", 1800, None, client, clock.sleep, clock, 3.0, up)


def refuse() -> httpx.Response:
    raise httpx.ConnectError("refused")


def test_a_server_that_is_up_but_unreachable_is_reported_within_a_minute() -> None:
    clock = Clock()
    # the server needs four minutes to load, then its port is open and requests do not arrive
    with pytest.raises(ServerStartError, match="up but unreachable") as caught:
        wait(clock, lambda: httpx.Response(502), lambda: clock.now >= 240)
    assert 240 + UNREACHABLE_AFTER_SECONDS <= clock.now < 300
    assert "http://x/health" in str(caught.value) and "502" in str(caught.value)


def test_a_server_that_loads_is_given_its_time() -> None:
    clock = Clock()

    def loading() -> httpx.Response:
        return httpx.Response(200 if clock.now >= 600 else 503)

    wait(clock, loading, lambda: True)  # SGLang and llama.cpp answer 503 while they load
    assert clock.now == 600
    clock = Clock()
    with pytest.raises(ServerStartError, match="not healthy after 1800 s.*refused"):
        wait(clock, refuse, lambda: False)


def test_the_report_names_the_proxy_variables_without_their_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    address = "http://user:hidden@proxy:3128"  # pragma: allowlist secret
    monkeypatch.setenv("http_proxy", address)
    clock = Clock()
    with pytest.raises(ServerStartError) as caught:
        wait(clock, refuse, lambda: True)
    assert "http_proxy" in str(caught.value) and "hidden" not in str(caught.value)


@pytest.mark.parametrize("sign", ["port", "log"])
def test_a_real_server_that_does_not_answer_is_noticed(
    free_port: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sign: str
) -> None:
    monkeypatch.setattr(launch, "UNREACHABLE_AFTER_SECONDS", 1.0)
    monkeypatch.setattr(launch, "POLL_INTERVAL_SECONDS", 0.2)
    if sign == "log":
        monkeypatch.setattr(launch, "port_is_open", lambda url: False)
    log = tmp_path / "server.log"
    # the log of an earlier start says nothing about this one
    log.write_text("INFO:     Application startup complete.\n")
    command = [sys.executable, "-c", SERVER_SCRIPT, "404", str(free_port)]
    process = ManagedProcess(command, f"http://127.0.0.1:{free_port}/health", log)
    started = time.monotonic()
    with pytest.raises(ServerStartError, match="up but unreachable.*404"):
        process.start()
    assert time.monotonic() - started < 30 and process.process is None
    process = ManagedProcess(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        f"http://127.0.0.1:{free_port}/health",
        log,
        ready_timeout=3,
    )
    with pytest.raises(ServerStartError, match="not healthy after 3 s"):
        process.start()


def test_launcher_runs_its_command_around_the_proxy(
    proxy: Recorder, free_port: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole launcher, with a small server in place of the engine."""
    command = [sys.executable, "-c", SERVER_SCRIPT, "200", str(free_port)]
    monkeypatch.setattr(launch, "build_command", lambda spec, python=None: command)
    output = tmp_path / "seen.json"
    client = (
        "import json, os, sys, urllib.request; "
        "status = urllib.request.urlopen(sys.argv[1] + '/health', timeout=5).status; "
        "json.dump([status, os.environ['no_proxy']], open(sys.argv[2], 'w'))"
    )
    status = launch.main(
        ["--engine", "vllm", "--model", "/m", "--port", str(free_port)]
        + ["--log", str(tmp_path / "server.log"), "--"]
        + [sys.executable, "-c", client, "{base_url}", str(output)]
    )
    assert status == 0
    assert json.loads(output.read_text()) == [200, "127.0.0.1,localhost,::1"]
    assert not proxy.targets
