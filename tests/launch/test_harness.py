"""lm-evaluation-harness scores IFEval through a chat server, as it does for quantized variants.

Needs the evaluation environment and access to the dataset, so it runs in CI and is skipped where
lm-eval is not installed.
"""

import importlib.util
import json
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from llmplatform.eval.config import load_benchmarks
from llmplatform.eval.lm_eval_runner import run_task

pytestmark = pytest.mark.unit


class ChatHandler(BaseHTTPRequestHandler):
    """Answers every chat completion with a fixed text and keeps the request bodies."""

    requests: list[dict] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append({"path": self.path, **body})
        message = {"role": "assistant", "content": "A fixed answer."}
        reply = json.dumps({"choices": [{"index": 0, "message": message}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output quiet."""


@pytest.fixture()
def chat_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), ChatHandler)
    Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def test_ifeval_runs_against_a_chat_server(
    request: pytest.FixtureRequest, tmp_path: Path, require: Callable[[bool, str], None]
) -> None:
    require(importlib.util.find_spec("lm_eval") is not None, "lm-eval is not installed")
    url = request.getfixturevalue("chat_url")
    config = load_benchmarks()
    task = next(item for item in config.tasks if item.name == "ifeval")
    score = run_task(
        task,
        config,
        "unused",
        "chat-api",
        tmp_path,
        limit=2,
        base_url=url,
        served_model_name="variant",
    )
    assert 0.0 <= score <= 1.0
    assert len(ChatHandler.requests) == 2
    for sent in ChatHandler.requests:
        assert sent["path"] == "/v1/chat/completions" and sent["model"] == "variant"
