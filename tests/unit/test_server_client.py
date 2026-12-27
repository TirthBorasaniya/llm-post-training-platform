"""Long jobs go on when a server drops connections."""

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from typing import Any

import httpx
import pytest

from llmplatform.common import server_client
from llmplatform.common.server_client import (
    FAILED_REQUESTS,
    LONGEST_WAIT_SECONDS,
    PATIENCE_SECONDS,
    ClientPool,
    RetryingClient,
    ServerFailureError,
)
from llmplatform.contracts.predict import server_answerer
from llmplatform.eval.config import load_judge_config
from llmplatform.eval.generate import generate_openai
from llmplatform.speculative.run import collect_greedy_texts

pytestmark = pytest.mark.unit

URL = "http://server/v1/chat/completions"
CLOSE, CUT, ERROR, REFUSE = "close", "cut", "error", "refuse"
STATUS = {ERROR: 500, REFUSE: 400}
Fault = Callable[[int], str | None]


def sound(number: int) -> str | None:
    return None


def answer_to(prompt: str) -> str:
    """Return the only answer that the server has for a prompt."""
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    return "[]" if digest[0] < "8" else f'["{digest}"]'


class ChatServer:
    """
    A chat server on a free port that keeps connections open and drops some of them.

    ``fault`` gets the number of a request, from 1, and names what goes wrong: the connection is
    closed before the response or within it, or the status is 500 or 400.
    """

    def __init__(self, fault: Fault = sound) -> None:
        self.fault = fault
        self.asked: Counter[str] = Counter()
        self.connections = 0
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True

            def setup(self) -> None:
                super().setup()
                with owner._lock:
                    owner.connections += 1

            def do_POST(self) -> None:  # noqa: N802 - name of the base class
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["messages"][-1]["content"]
                with owner._lock:
                    owner.asked[prompt] += 1
                    fault = owner.fault(owner.asked.total())
                self.close_connection = fault in (CLOSE, CUT)
                if fault == CLOSE:
                    return
                token = {"token": "[", "logprob": -0.5, "top_logprobs": []}
                choice = {
                    "message": {"content": answer_to(prompt)},
                    "finish_reason": "stop",
                    "logprobs": {"content": [token]},
                }
                content = json.dumps({"choices": [choice], "usage": {}}).encode()
                self.send_response(STATUS.get(fault or "", 200))
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content[: len(content) // 2] if fault == CUT else content)

            def log_message(self, format: str, *args: object) -> None:
                """Keep the test output quiet."""

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 128

        self._server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def __enter__(self) -> "ChatServer":
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._server.shutdown()
        self._server.server_close()


class Clock:
    """Time that only passes while the code sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def mock(respond: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(respond))


def question(text: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}]}


@pytest.fixture()
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the default client of a job wait for hundredths of a second."""
    monkeypatch.setattr(server_client, "FIRST_WAIT_SECONDS", 0.005)
    monkeypatch.setattr(server_client, "LONGEST_WAIT_SECONDS", 0.02)
    monkeypatch.setattr(server_client, "PATIENCE_SECONDS", 0.4)


# ============= Clients =============


def test_requests_at_the_same_time_use_different_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    together, in_use, built = threading.Barrier(8, timeout=30), [], []

    class Client:
        def __init__(self, **options: Any) -> None:
            built.append(self)

        def post(self, url: str, *, json: Any) -> httpx.Response:
            in_use.append(id(self))
            together.wait()  # until every thread has its client
            return httpx.Response(200)

    monkeypatch.setattr(server_client, "http_client", Client)
    pool = ClientPool(30)
    for _ in range(3):
        in_use.clear()
        with ThreadPoolExecutor(8) as workers:
            list(workers.map(lambda number: pool.post(URL, json=number), range(8)))
        assert len(set(in_use)) == 8
    assert len(built) == 8


def test_threads_keep_their_connections() -> None:
    """A client that threads share opens a connection for almost every request, and loses some."""
    threads, prompts = 48, [f"question {i}" for i in range(3000)]
    with ChatServer() as server, ThreadPoolExecutor(threads) as workers:
        pool = ClientPool(30)
        url = f"{server.url}/chat/completions"
        found = list(workers.map(lambda text: pool.post(url, json=question(text)).json(), prompts))
    assert [item["choices"][0]["message"]["content"] for item in found] == [
        answer_to(prompt) for prompt in prompts
    ]
    # an idle connection is replaced after two seconds, so a slow machine can need a few more
    assert server.connections < 4 * threads
    assert server.asked.total() == len(prompts)


# ============= Repeating =============


@pytest.mark.parametrize("kind", [CLOSE, CUT, ERROR])
def test_a_request_without_an_answer_is_repeated(kind: str) -> None:
    waits: list[float] = []
    prompts = [f"question {i}" for i in range(40)]
    with ChatServer(lambda number: kind if number % 5 == 0 else None) as server:
        client = RetryingClient(30, sleep=waits.append)
        answers = server_answerer(server.url, "m", 16, 4, client)(prompts)
    assert [item["answer"] for item in answers] == [answer_to(prompt) for prompt in prompts]
    dropped = server.asked.total() // 5
    assert len(waits) == dropped == server.asked.total() - len(prompts) > 0


def test_a_refusal_and_a_wrong_answer_are_not_repeated() -> None:
    with ChatServer(lambda number: REFUSE) as server:
        with pytest.raises(httpx.HTTPStatusError, match="400"):
            server_answerer(server.url, "m", 16, 1)(["question"])
        assert server.asked == {"question": 1}

    asked = []

    def respond(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        content = "not a list of quotes" if len(asked) == 1 else None
        message = {"message": {"content": content}} if content else {}
        return httpx.Response(200, json={"choices": [message]})

    answer = server_answerer(URL, "m", 16, 1, RetryingClient(30, mock(respond)))
    assert answer(["question"]) == [{"answer": "not a list of quotes"}] and len(asked) == 1
    with pytest.raises(KeyError):
        answer(["question"])
    assert len(asked) == 2


def test_a_server_that_is_gone_ends_the_job_within_minutes() -> None:
    clock, tries = Clock(), []

    def refuse(request: httpx.Request) -> httpx.Response:
        tries.append(clock.now)
        raise httpx.ConnectError("connection refused")

    client = RetryingClient(30, mock(refuse), clock.sleep, clock)
    with pytest.raises(ServerFailureError, match="no request got an answer.*connection refused"):
        client.post(URL, json={})
    assert [b - a for a, b in pairwise(tries)][:7] == [0.5, 1, 2, 4, 8, 16, 16]
    assert PATIENCE_SECONDS <= clock.now < PATIENCE_SECONDS + LONGEST_WAIT_SECONDS
    # the threads that take the next questions do not wait for the server once more
    count = len(tries)
    with pytest.raises(ServerFailureError, match="no request got an answer"):
        client.post(URL, json={})
    assert len(tries) == count


def test_one_failing_request_does_not_end_the_job_while_others_are_answered() -> None:
    clock, busy_until = Clock(), 5000.0

    def respond(request: httpx.Request) -> httpx.Response:
        if b"bad" in request.content:
            raise httpx.ReadError("[Errno 9] Bad file descriptor")
        return httpx.Response(200)

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if clock.now < busy_until:
            client.post(URL, json="good")

    client = RetryingClient(30, mock(respond), sleep, clock)
    with pytest.raises(ServerFailureError, match="Bad file descriptor"):
        client.post(URL, json="bad")
    # the two minutes start with the last answer that another request got
    assert abs(clock.now - busy_until - PATIENCE_SECONDS) <= LONGEST_WAIT_SECONDS


def test_many_failing_requests_end_the_job() -> None:
    def client_that_loses(every: int) -> RetryingClient:
        lost = set()

        def respond(request: httpx.Request) -> httpx.Response:
            number = json.loads(request.content)
            if number % every == 0 and number not in lost:
                lost.add(number)
                raise httpx.RemoteProtocolError("server disconnected")
            return httpx.Response(200)

        return RetryingClient(30, mock(respond), lambda seconds: None)

    client = client_that_loses(every=2)
    with pytest.raises(ServerFailureError, match=f"{FAILED_REQUESTS + 1} of .* requests failed"):
        for number in range(1000):
            client.post(URL, json=number)
    # as many failures, but few for the number of requests
    client = client_that_loses(every=40)
    for number in range(1, 40 * (FAILED_REQUESTS + 5)):
        assert client.post(URL, json=number).status_code == 200


def now_and_then(number: int) -> str | None:
    return (CLOSE, CUT, ERROR)[number % 3] if number % 7 == 0 else None


def test_the_other_jobs_repeat_lost_requests(quick: None) -> None:
    spec = load_judge_config().generation
    prompts = [f"question {i}" for i in range(60)]
    answers = [answer_to(prompt) for prompt in prompts]
    with ChatServer(now_and_then) as server:
        rows = generate_openai(
            server.url, "m", [{"id": text, "prompt": text} for text in prompts], spec
        )
        assert [row["response"] for row in rows] == answers
        assert collect_greedy_texts(server.url, "m", prompts, 16) == answers
    assert server.asked.total() > 2 * len(prompts)


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The tests mean the server on this machine, whatever the environment says."""
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    yield
