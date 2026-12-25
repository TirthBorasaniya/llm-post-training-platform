"""Tests for the hosted large model: prompt, saved answers, resume, cost, and spending limit."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from llmplatform.common.chat_api import post_chat
from llmplatform.common.io import read_jsonl
from llmplatform.common.render import render_contracts
from llmplatform.contracts import cli
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.large_model import (
    Budget,
    BudgetExceededError,
    LargeModelConfig,
    answer_contracts,
    answer_schema,
    api_usage,
    build_prompt,
    cost_usd,
    example_passages,
    load_large_model_config,
    projected_usd,
    worst_case_usd,
)
from llmplatform.contracts.predict import collect
from llmplatform.contracts.source import Contract
from llmplatform.contracts.split import SplitRow

pytestmark = pytest.mark.unit

QUESTIONS = {"Law": 'Parts about "Law". Details: Which law?', "Cap": "Details: Is there a cap?"}
USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 200,
    "prompt_tokens_details": {"cached_tokens": 400},
    "completion_tokens_details": {"reasoning_tokens": 150},
}
# 600 new input, 400 cached input, 200 output
USD = (600 * 0.33 + 400 * 0.17 + 200 * 0.71) / 1e6


def contract(title: str, text: str, **clauses: list[str]) -> Contract:
    """Build a contract whose clauses are given as passages of its text."""
    spans = {
        name: tuple(
            (text.index(item), text.index(item) + len(item)) for item in clauses.get(name, [])
        )
        for name in QUESTIONS
    }
    return Contract(title, text, spans)


CONTRACTS = [
    contract("A", "Utah law rules. No cap is set.", Law=["Utah law rules."]),
    contract("B", "Liability is capped at 5 dollars.", Cap=["capped at 5 dollars"]),
]
EXAMPLES = {"Law": "Ohio law applies.", "Cap": "at most ten"}


def config(**changes: Any) -> LargeModelConfig:
    """Return the committed settings with changes."""
    return load_large_model_config().model_copy(update=changes)


def reply(content: str, finish: str = "stop", usage: Any = USAGE) -> httpx.Response:
    choice = {"message": {"content": content}, "finish_reason": finish}
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


class Server:
    """Answers with the law sentence of contract A and the cap of contract B, and keeps requests."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.requests.append(request)
        prompt = json.loads(request.content)["messages"][-1]["content"]
        if "Utah law rules." in prompt:
            return reply(json.dumps({"Law": ["Utah law rules."], "Cap": []}))
        return reply(json.dumps({"Law": ["not in the text"], "Cap": ["capped at 5 dollars"]}))


def run(tmp_path: Path, handler: Any, settings: LargeModelConfig | None = None) -> int:
    """Answer both contracts through a fake transport."""
    settings = settings or config()
    return answer_contracts(
        CONTRACTS,
        QUESTIONS,
        EXAMPLES,
        settings,
        "secret-key",
        tmp_path / "answers.jsonl",
        Budget(tmp_path / "calls.jsonl", settings.max_total_usd),
        "validation",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep=lambda seconds: None,
    )


# ============= Prompt =============


def test_prompt_holds_every_clause_with_an_example_and_ends_with_the_contract() -> None:
    prompt = build_prompt("Utah law rules.", QUESTIONS, EXAMPLES)
    for clause, passage in EXAMPLES.items():
        assert f"Clause: {clause}" in prompt and f"Example: {passage}" in prompt
    # the part that all requests share comes first, so the provider can cache it
    other = build_prompt("Something else.", QUESTIONS, EXAMPLES)
    shared = prompt.index("<contract>")
    assert prompt[:shared] == other[:shared]
    assert prompt.index("Utah law rules.") > shared


def test_schema_requires_an_answer_for_every_clause() -> None:
    schema = answer_schema(list(QUESTIONS))["json_schema"]
    assert schema["strict"] is True
    assert schema["schema"]["required"] == list(QUESTIONS)
    assert schema["schema"]["additionalProperties"] is False


def test_examples_are_the_passages_of_median_length() -> None:
    text = "ab abcd abcdefgh"
    marked = contract("T", text, Law=["ab ", "abcd ", "abcdefgh"], Cap=["ab"])
    assert example_passages([marked]) == {"Law": "abcd", "Cap": "ab"}


# ============= Answers =============


def test_answers_are_saved_in_the_format_the_scorer_reads(tmp_path: Path) -> None:
    server = Server()
    assert run(tmp_path, server) == 2
    predictions, quality = collect(CONTRACTS, read_jsonl(tmp_path / "answers.jsonl"))
    assert predictions == {
        ("A", "Law"): [(0, 15)],
        ("A", "Cap"): [],
        ("B", "Law"): [],
        ("B", "Cap"): [(13, 32)],
    }
    assert quality == {"answers": 4, "malformed": 0, "quotes": 2, "quotes_not_in_text": 1}
    body = json.loads(server.requests[0].content)
    assert body["model"] == "openai/gpt-oss-120b" and body["temperature"] == 0.0
    assert server.requests[0].headers["authorization"] == "Bearer secret-key"
    for path in tmp_path.iterdir():
        assert "secret-key" not in path.read_text()


def test_a_stopped_run_continues_without_paying_twice(tmp_path: Path) -> None:
    server = Server()
    run(tmp_path, server)
    assert run(tmp_path, server) == 0
    assert len(server.requests) == 2 and len(read_jsonl(tmp_path / "calls.jsonl")) == 2


def test_a_cut_off_answer_counts_as_malformed_not_as_missing(tmp_path: Path) -> None:
    run(tmp_path, lambda request: reply('{"Law": ["Utah', "length"))
    predictions, quality = collect(CONTRACTS, read_jsonl(tmp_path / "answers.jsonl"))
    assert len(predictions) == 4 and not any(predictions.values())
    assert quality["malformed"] == 4
    assert {row["finish_reason"] for row in read_jsonl(tmp_path / "calls.jsonl")} == {"length"}


# ============= Cost =============


def test_cost_separates_cached_input(tmp_path: Path) -> None:
    pricing = config().pricing
    assert cost_usd(USAGE, pricing) == pytest.approx(USD)
    assert cost_usd({"prompt_tokens": 10, "completion_tokens": 0}, pricing) == pytest.approx(
        10 * 0.33 / 1e6
    )


def test_usage_is_reported_per_contract_and_split(tmp_path: Path) -> None:
    run(tmp_path, Server())
    rows = read_jsonl(tmp_path / "calls.jsonl")
    usage = api_usage([*rows, {**rows[0], "split": "test"}], "validation", 2, config())
    assert usage["requests"] == 2 and usage["usd"] == pytest.approx(2 * USD)
    assert usage["usd_per_contract"] == pytest.approx(USD)
    assert usage["prompt_tokens"] == 2000 and usage["cached_tokens"] == 800
    assert usage["reasoning_tokens"] == 300 and usage["cut_off_answers"] == 0
    assert usage["pricing"]["retrieved"] and usage["model"] == "openai/gpt-oss-120b"


def test_command_answers_and_scores_with_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command writes its answers and ledger under the data root and reports what it spent."""
    monkeypatch.setenv("PLATFORM_ROOT", str(tmp_path))
    monkeypatch.setenv("GROQ_API_KEY", "secret-key")
    for name in ("DATA_ROOT", "CKPT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    corpus = SimpleNamespace(questions=QUESTIONS)
    monkeypatch.setattr(cli, "_load", lambda: (None, corpus, None))
    monkeypatch.setattr(cli, "contracts_in", lambda corpus, split, name: CONTRACTS)
    transport = httpx.MockTransport(Server())
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **options: real(transport=transport))
    assert cli.main(["large", "--limit", "1"]) == 0
    output = capsys.readouterr().out
    assert "1 of 2 contracts" in output and "projected" in output and "secret-key" not in output

    written: dict[str, Any] = {}
    monkeypatch.setattr(cli, "write_score", lambda *args: written.update(args[-1]))
    monkeypatch.setattr(cli, "hardware_record", lambda compute: None)
    assert cli.main(["large"]) == 0
    assert "projected" not in capsys.readouterr().out
    assert cli.main(["score", "--name", "gpt_oss_120b"]) == 0
    assert written["api"]["requests"] == 2
    assert written["api"]["usd_per_contract"] == pytest.approx(USD)


def test_summary_and_table_state_the_price_per_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_hardware: Any
) -> None:
    monkeypatch.setattr(cli, "results_dir", lambda root: tmp_path)
    monkeypatch.setattr(cli, "hardware_record", lambda compute: cpu_hardware)
    rows = tuple(
        SplitRow(item.title, "x", "validation", i, "t") for i, item in enumerate(CONTRACTS)
    )
    context: Any = (load_contracts_config(), CONTRACTS, SimpleNamespace(rows=rows))
    run(tmp_path, Server())
    api = api_usage(read_jsonl(tmp_path / "calls.jsonl"), "validation", 2, config())
    for name, extra in (("always_none", {}), ("gpt_oss_120b", {"api": api})):
        cli.write_score(
            name, "validation", None, always_none(CONTRACTS), context, cpu_hardware, extra
        )
    assert cli.main(["summary"]) == 0
    text = render_contracts(json.loads((tmp_path / "contracts_validation.json").read_text()))
    assert text.count("hosted API") == 1 and f"${USD:.4f} per contract" in text


def test_command_names_the_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLATFORM_ROOT", str(tmp_path))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        cli.main(["large"])
    with pytest.raises(SystemExit, match="--release"):
        cli.main(["large", "--split", "test"])


def test_projection_scales_with_contract_length() -> None:
    assert projected_usd(0.02, CONTRACTS[:1], CONTRACTS) == pytest.approx(
        0.02 * sum(len(item.text) for item in CONTRACTS) / len(CONTRACTS[0].text)
    )


# ============= Spending limit =============


def test_no_request_is_sent_that_could_pass_the_limit(tmp_path: Path) -> None:
    server = Server()
    with pytest.raises(BudgetExceededError):
        run(tmp_path, server, config(max_total_usd=0.001))
    assert server.requests == []


def test_spending_of_earlier_runs_counts(tmp_path: Path) -> None:
    ledger = tmp_path / "calls.jsonl"
    ledger.write_text(json.dumps({"split": "test", "usd": 9.99}) + "\n")
    server = Server()
    with pytest.raises(BudgetExceededError, match="9.99"):
        run(tmp_path, server)
    assert server.requests == []


def test_requests_in_flight_are_reserved(tmp_path: Path) -> None:
    budget = Budget(tmp_path / "calls.jsonl", 1.0)
    budget.reserve(0.6)
    with pytest.raises(BudgetExceededError):
        budget.reserve(0.6)
    budget.settle(0.6, {"usd": 0.1})
    budget.reserve(0.6)
    assert budget.spent == pytest.approx(0.1)


def test_a_request_without_a_response_is_charged_in_full(tmp_path: Path) -> None:
    """The provider may have billed it, so the limit assumes that it did."""
    failed: set[bytes] = set()
    server = Server()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.content not in failed:
            failed.add(request.content)
            raise httpx.ReadTimeout("no answer", request=request)
        return server(request)

    settings = config(concurrency=1)
    assert run(tmp_path, handler, settings) == 2
    rows = read_jsonl(tmp_path / "calls.jsonl")
    assert [row["finish_reason"] for row in rows].count("no_response") == 2
    worst = sum(
        worst_case_usd(build_prompt(item.text, QUESTIONS, EXAMPLES), settings) for item in CONTRACTS
    )
    assert sum(row["usd"] for row in rows) == pytest.approx(2 * USD + worst)


def test_worst_case_bounds_real_token_counts() -> None:
    settings = config()
    # CUAD contracts have at least 3.1 characters per token
    text = "x" * 31_000
    usage = {"prompt_tokens": 10_000, "completion_tokens": settings.max_completion_tokens}
    assert worst_case_usd(text, settings) >= cost_usd(usage, settings.pricing)


def test_a_rejected_request_stops_the_run_and_keeps_finished_answers(tmp_path: Path) -> None:
    server = Server()

    def handler(request: httpx.Request) -> httpx.Response:
        if b"capped at 5" in request.content:
            return httpx.Response(413, text="request too large")
        return server(request)

    with pytest.raises(RuntimeError, match="413"):
        run(tmp_path, handler, config(concurrency=1))
    assert {row["title"] for row in read_jsonl(tmp_path / "answers.jsonl")} == {"A"}


def test_chat_requests_wait_as_long_as_the_server_asks() -> None:
    answers = iter([httpx.Response(429, headers={"retry-after": "7"}), reply("{}")])
    waits: list[float] = []
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(answers)))
    data = post_chat(client, "http://h/v1", "key", {}, max_retries=2, sleep=waits.append)
    assert data["usage"] == USAGE and waits == [7.0]
