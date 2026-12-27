"""Long jobs go on when a server drops connections, and a rerun adds only what is missing."""

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from llmplatform.common import server_client
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_appended, read_json, read_jsonl
from llmplatform.common.server_client import (
    FAILED_REQUESTS,
    LONGEST_WAIT_SECONDS,
    PATIENCE_SECONDS,
    ClientPool,
    RetryingClient,
    ServerFailureError,
)
from llmplatform.contracts import checkpoints, cli, release_cli, windows
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.predict import questions_of, run_predictions, server_answerer
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import Window
from llmplatform.distill.config import load_sft_baseline
from llmplatform.distill.teacher_gen import generate_completions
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


# ============= Continuing =============


def split_of(count: int) -> EvaluationSet:
    """Return contracts of two windows with two clause types."""
    contracts = [
        Contract(f"C{i}", f"Contract {i} is short. It has a second part.", {"Cap": (), "Law": ()})
        for i in range(count)
    ]
    return EvaluationSet(
        contracts,
        {
            c.title: [Window(c.title, 0, 0, 24), Window(c.title, 1, 20, len(c.text))]
            for c in contracts
        },
        {"Cap": "Details: Is there a cap?", "Law": "Details: Which law?"},
        {c.title: ContractInfo(i, "t") for i, c in enumerate(contracts)},
        load_contracts_config().scoring,
    )


def then_gone(number: int) -> str | None:
    """Drop a connection now and then, and every one after a while."""
    return CLOSE if number > 250 or number % 9 == 0 else None


def now_and_then(number: int) -> str | None:
    return (CLOSE, CUT, ERROR)[number % 3] if number % 7 == 0 else None


def kill_during_a_write(path: Path, whole: bytes) -> None:
    """Leave the file as a job does that is killed in the middle of the next line."""
    size = path.stat().st_size
    path.write_bytes(whole[: size + 30])


def test_a_rerun_writes_the_file_of_an_uninterrupted_run(tmp_path: Path, quick: None) -> None:
    data = split_of(100)
    prompts = [
        prompt for _, _, prompt in questions_of(data.contracts, data.windows, data.questions)
    ]

    def run(server: ChatServer, output: Path) -> int:
        answerer = server_answerer(server.url, "m", 16, 8)
        return run_predictions(
            data.contracts, data.windows, data.questions, answerer, output, batch_size=32
        )

    with ChatServer() as server:
        assert run(server, tmp_path / "whole.jsonl") == len(prompts) == 400
    whole = (tmp_path / "whole.jsonl").read_bytes()
    output = tmp_path / "stopped.jsonl"
    with ChatServer(then_gone) as server, pytest.raises(ServerFailureError, match="no request got"):
        run(server, output)
    saved = len(read_jsonl(output))
    assert 0 < saved < 400 and whole.startswith(output.read_bytes())
    kill_during_a_write(output, whole)
    with ChatServer(now_and_then) as server:
        assert run(server, output) == 400 - saved
    assert output.read_bytes() == whole
    # what the first run saved was not asked again
    assert set(server.asked) == set(prompts[saved:])


def test_the_sealed_test_survives_dropped_connections_and_a_kill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quick: None, cpu_hardware: Any
) -> None:
    """The command that answers the test questions, with short contracts in their place."""
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_text("weights")
    release = SimpleNamespace(name="v1", adapter=adapter)
    data = split_of(100)
    monkeypatch.setattr(checkpoints, "BATCH_SIZE", 64)
    monkeypatch.setattr(release_cli, "_release_to_test", lambda name: release)
    monkeypatch.setattr(release_cli, "_contracts_of", lambda split: data)
    monkeypatch.setattr(release_cli, "_cut", lambda split, tokenizer: split)
    monkeypatch.setattr(release_cli, "hardware_record", lambda compute: cpu_hardware)

    def answers_of(folder: str, *faults: Fault) -> bytes:
        monkeypatch.setattr(release_cli, "_roots", lambda: (tmp_path, tmp_path / folder))
        output = cli.predictions_path(tmp_path / folder, "v1", "test")
        for number, fault in enumerate(faults, start=1):
            with ChatServer(fault) as server:
                command = ["test-answers", "--release", "v1", "--base-url", server.url]
                if number < len(faults):
                    with pytest.raises(ServerFailureError):
                        release_cli.main(command)
                    kill_during_a_write(output, whole)
                else:
                    assert release_cli.main(command) == 0
        assert read_json(output.with_suffix(".source.json")) == {
            "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors")
        }
        return output.read_bytes()

    whole = answers_of("whole", sound)
    assert whole.count(b"\n") == 400
    assert answers_of("stopped", then_gone, now_and_then) == whole


def test_a_rerun_of_a_finished_job_keeps_the_measured_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = split_of(5)
    corpus = SimpleNamespace(questions=data.questions)
    monkeypatch.setattr(cli, "_load", lambda: (load_contracts_config(), corpus, None))
    monkeypatch.setattr(cli, "contracts_in", lambda corpus, split, name: data.contracts)
    monkeypatch.setattr(cli, "_roots", lambda: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "_tokenizer", lambda path: None)
    monkeypatch.setattr(windows, "cut_all", lambda contracts, tokenizer, section: data.windows)
    timing = cli.predictions_path(tmp_path, "m", "validation").with_suffix(".timing.json")
    with ChatServer() as server:
        command = ["predict", "--name", "m", "--base-url", server.url]
        assert cli.main(command) == 0
        measured = read_json(timing)
        assert measured["new_answers"] == 20
        assert cli.main(command) == 0
    assert read_json(timing) == measured and server.asked.total() == 20


def test_the_teacher_continues_with_the_missing_prompts(tmp_path: Path, quick: None) -> None:
    spec = load_sft_baseline().generation.model_copy(update={"concurrency": 8})
    prompts = [
        {"id": str(i), "prompt": [{"role": "user", "content": f"question {i}"}]} for i in range(300)
    ]

    def generate(server: ChatServer, output: Path) -> dict[str, Any]:
        return generate_completions(prompts, server.url, "teacher", spec, output, 1)

    with ChatServer() as server:
        generate(server, tmp_path / "whole.jsonl")
    output = tmp_path / "stopped.jsonl"
    with ChatServer(then_gone) as server, pytest.raises(ServerFailureError):
        generate(server, output)
    partial = tmp_path / "stopped.jsonl.partial"
    saved = {row["id"] for row in read_jsonl(partial)}
    with open(partial, "a", encoding="utf-8") as handle:
        handle.write('{"id": "299", "prompt": [{"ro')
    with ChatServer(now_and_then) as server:
        assert generate(server, output)["resumed_from_partial"] == len(saved) > 0
    assert output.read_bytes() == (tmp_path / "whole.jsonl").read_bytes()
    assert set(server.asked) == {f"question {i}" for i in range(300) if str(i) not in saved}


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


@pytest.mark.parametrize(
    ("content", "count"), [(None, 0), ("", 0), ('{"a": 1}', 0), ('{"a": 1}\n{"a": 2}\n{"a', 2)]
)
def test_an_incomplete_last_line_is_cut_off(
    tmp_path: Path, content: str | None, count: int
) -> None:
    path = tmp_path / "rows.jsonl"
    if content is not None:
        path.write_text(content)
    assert [row["a"] for row in read_appended(path)] == [1, 2][:count]
    if content is not None:
        assert path.read_text() == '{"a": 1}\n{"a": 2}\n'[: 9 * count]


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The tests mean the server on this machine, whatever the environment says."""
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    yield
