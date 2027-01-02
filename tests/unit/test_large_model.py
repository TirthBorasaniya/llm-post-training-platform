"""Tests for the hosted large model: prompt, parts, saved answers, resume, cost, and limits."""

import json
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from llmplatform.common.chat_api import post_chat
from llmplatform.common.io import read_jsonl
from llmplatform.common.rate_limit import DailyLimitReachedError
from llmplatform.common.render import render_contracts
from llmplatform.common.settings import read_secret
from llmplatform.contracts import cli, large_model
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.large_model import (
    MARGIN_TOKENS,
    NO_RESPONSE,
    Budget,
    BudgetExceededError,
    LargeModelConfig,
    LargeModelRun,
    Outputs,
    answer_schema,
    api_usage,
    build_prompt,
    cost_usd,
    example_passages,
    finished,
    load_large_model_config,
    projected_usd,
    split_to_fit,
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
# 1,000 input, of which 400 cached at the same price, and 200 output
USD = (1000 * 0.35 + 200 * 0.75) / 1e6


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


def config(limits: Any = None, provider: Any = None, **changes: Any) -> LargeModelConfig:
    """Return the committed settings with changes, optionally to the provider and its limits."""
    base = load_large_model_config()
    section = base.provider.model_copy(update=provider or {})
    section = section.model_copy(update={"limits": section.limits.model_copy(update=limits or {})})
    return base.model_copy(update={"provider": section, **changes})


def word_offsets(text: str) -> list[tuple[int, int]]:
    """Token offsets of a tokenizer that splits on white space."""
    return [match.span() for match in re.finditer(r"\S+", text)]


class Clock:
    """A clock that only moves when something sleeps."""

    def __init__(self) -> None:
        self.now = 1_000_000.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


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


def run(
    tmp_path: Path,
    handler: Any,
    settings: LargeModelConfig | None = None,
    contracts: Sequence[Contract] = CONTRACTS,
    clock: Clock | None = None,
    questions: Mapping[str, str] = QUESTIONS,
) -> LargeModelRun:
    """Answer the contracts through a fake transport and a clock that does not wait."""
    settings, clock = settings or config(), clock or Clock()
    provider = settings.provider
    budget = Budget(tmp_path / "calls.jsonl", provider.label, provider.max_total_usd)
    job = LargeModelRun(
        settings,
        questions,
        EXAMPLES,
        word_offsets,
        "secret-key",
        Outputs(tmp_path / "answers.jsonl", budget, "validation"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        clock=clock.time,
        sleep=clock.sleep,
    )
    job.run(contracts)
    return job


def answers(tmp_path: Path) -> list[dict[str, Any]]:
    return read_jsonl(tmp_path / "answers.jsonl")


def calls(tmp_path: Path) -> list[dict[str, Any]]:
    return read_jsonl(tmp_path / "calls.jsonl")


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
    run(tmp_path, server)
    predictions, quality = collect(CONTRACTS, read_jsonl(tmp_path / "answers.jsonl"))
    assert predictions == {
        ("A", "Law"): [(0, 15)],
        ("A", "Cap"): [],
        ("B", "Law"): [],
        ("B", "Cap"): [(13, 32)],
    }
    assert quality == {"answers": 4, "malformed": 0, "quotes": 2, "quotes_not_in_text": 1}
    body = json.loads(server.requests[0].content)
    assert body["model"] == "gpt-oss-120b" and body["temperature"] == 0.0
    assert server.requests[0].headers["authorization"] == "Bearer secret-key"
    for path in tmp_path.iterdir():
        assert "secret-key" not in path.read_text()


def test_a_stopped_run_continues_without_paying_twice(tmp_path: Path) -> None:
    server = Server()
    run(tmp_path, server)
    run(tmp_path, server)
    assert len(server.requests) == 2 and len(calls(tmp_path)) == 2


@pytest.mark.parametrize(
    "content", ['{"Law": ["Utah', '{"Law": ' + "[" * 1000], ids=["cut off", "nested too deeply"]
)
def test_an_unreadable_answer_counts_as_malformed_not_as_missing(
    tmp_path: Path, content: str
) -> None:
    run(tmp_path, lambda request: reply(content, "length"))
    predictions, quality = collect(CONTRACTS, read_jsonl(tmp_path / "answers.jsonl"))
    assert len(predictions) == 4 and not any(predictions.values())
    assert quality["malformed"] == 4
    assert {row["finish_reason"] for row in read_jsonl(tmp_path / "calls.jsonl")} == {"length"}


def test_answers_of_two_providers_are_never_mixed(tmp_path: Path) -> None:
    server = Server()
    run(tmp_path, server, contracts=CONTRACTS[:1])
    for changed in (
        config(provider={"label": "other"}),
        config(extra_body={"reasoning_effort": "low"}),
        config(limits={"tokens_per_minute": 20_000}),
    ):
        with pytest.raises(RuntimeError, match="another provider"):
            run(tmp_path, server, changed)
    # a higher spending limit changes no answer
    run(tmp_path, server, config(provider={"max_total_usd": 4.9}))
    assert len(server.requests) == 2


# ============= Parts =============


def test_parts_are_equal_overlap_and_cover_the_contract() -> None:
    assert split_to_fit(100, 100, 10) == [(0, 100)]
    assert split_to_fit(101, 100, 10) == [(0, 56), (46, 101)]
    for length in range(1, 400, 7):
        parts = split_to_fit(length, 60, 10)
        assert parts[0][0] == 0 and parts[-1][1] == length
        assert all(last - first <= 60 for first, last in parts)
        pairs = list(zip(parts, parts[1:], strict=False))
        assert all(one[1] - two[0] == 10 for one, two in pairs[:-1])
        assert all(one[1] - two[0] >= 10 for one, two in pairs)
    with pytest.raises(ValueError, match="contract text"):
        split_to_fit(100, 10, 10)


def long_contract() -> Contract:
    """Return a contract of 3,000 words with a law sentence at both ends."""
    words = " ".join(f"w{index}" for index in range(2_994))
    return contract("Long", f"Utah law rules. {words} Ohio law too.", Law=["Utah law rules."])


def law_server(requests: list[Any]) -> Any:
    """Answer with every law sentence in the text the request shows."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        text = body["messages"][0]["content"].split("<contract>")[1]
        found = [item for item in ("Utah law rules.", "Ohio law too.") if item in text]
        return reply(json.dumps({"Law": found, "Cap": []}))

    return handler


def small_limits(room: int) -> LargeModelConfig:
    """Return settings whose largest request leaves ``room`` tokens for contract text."""
    probe = LargeModelRun.shared_size(QUESTIONS, EXAMPLES, word_offsets)
    minute = room + probe + 500 + MARGIN_TOKENS
    return config(
        limits={"tokens_per_minute": minute}, min_completion_tokens=500, part_overlap_tokens=50
    )


def test_a_long_contract_is_split_and_its_answers_are_merged(tmp_path: Path) -> None:
    requests: list[Any] = []
    item = long_contract()
    settings = small_limits(1_100)
    run(tmp_path, law_server(requests), settings, [item])
    assert len(requests) == 3
    predictions, _ = collect([item], answers(tmp_path))
    end = len(item.text)
    assert predictions[("Long", "Law")] == [(0, 15), (end - 13, end)]
    assert predictions[("Long", "Cap")] == []
    whole, split_count = finished([item, *CONTRACTS], answers(tmp_path))
    assert (whole, split_count) == ([item], 1)
    usage = api_usage(calls(tmp_path), answers(tmp_path), [item], "validation", settings)
    assert usage["contracts_split"] == 1 and usage["requests"] == 3
    # no request reserves more than the provider accepts in one minute
    limit = settings.provider.limits.tokens_per_minute
    for body in requests:
        size = len(word_offsets(body["messages"][0]["content"]))
        assert size + body["max_completion_tokens"] <= limit
        assert body["max_completion_tokens"] >= settings.min_completion_tokens


def test_a_cut_off_answer_splits_the_part_again(tmp_path: Path) -> None:
    requests: list[Any] = []
    whole_text = law_server(requests)

    def handler(request: httpx.Request) -> httpx.Response:
        response: httpx.Response = whole_text(request)
        text = requests[-1]["messages"][0]["content"].split("<contract>")[1]
        return reply('{"Law": ["Utah', "length") if len(text.split()) > 2_000 else response

    item = long_contract()
    run(tmp_path, handler, contracts=[item])
    assert len(requests) == 3
    predictions, quality = collect([item], answers(tmp_path))
    assert len(predictions[("Long", "Law")]) == 2 and quality["malformed"] == 0
    # the paid request without a usable answer stays in the ledger
    assert [row["finish_reason"] for row in calls(tmp_path)] == ["length", "stop", "stop"]
    run(tmp_path, handler, contracts=[item])
    assert len(requests) == 3


# ============= Limits over days =============


def test_the_daily_limit_stops_the_run_and_the_next_day_continues(tmp_path: Path) -> None:
    requests: list[Any] = []
    clock = Clock()
    settings = config(limits={"tokens_per_day": 30_000})
    items = [contract(f"C{index}", "Utah law rules. " + "x " * 40) for index in range(3)]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return reply("{}", usage={"prompt_tokens": 20_000, "completion_tokens": 5_000})

    with pytest.raises(DailyLimitReachedError, match="run the same command after") as caught:
        run(tmp_path, handler, settings, items, clock)
    assert len(requests) == 1 and len({row["title"] for row in answers(tmp_path)}) == 1
    # another process on the same day still knows what was used
    with pytest.raises(DailyLimitReachedError):
        run(tmp_path, handler, settings, items, clock)
    assert len(requests) == 1
    for day in (2, 3):
        clock.now = caught.value.ready_at + (day - 2) * 86_400
        if day == 2:
            with pytest.raises(DailyLimitReachedError):
                run(tmp_path, handler, settings, items, clock)
        else:
            run(tmp_path, handler, settings, items, clock)
        assert len(requests) == day


# ============= Cost =============


def test_cost_separates_cached_input(tmp_path: Path) -> None:
    pricing = config().provider.pricing
    assert cost_usd(USAGE, pricing) == pytest.approx(USD)
    discounted = pricing.model_copy(update={"cached_input_per_million_usd": 0.1})
    assert cost_usd(USAGE, discounted) == pytest.approx(USD - 400 * 0.25 / 1e6)


def test_usage_is_reported_per_contract_and_split(tmp_path: Path) -> None:
    run(tmp_path, Server())
    rows = calls(tmp_path)
    others = [{**rows[0], "split": "test"}, {**rows[0], "provider": "other"}]
    usage = api_usage([*rows, *others], answers(tmp_path), CONTRACTS, "validation", config())
    assert usage["requests"] == 2 and usage["usd"] == pytest.approx(2 * USD)
    assert usage["usd_per_contract"] == pytest.approx(USD)
    assert usage["prompt_tokens"] == 2000 and usage["cached_tokens"] == 800
    assert usage["reasoning_tokens"] == 300 and usage["requests_cut_off"] == 0
    assert usage["contracts"] == 2 and usage["contracts_split"] == 0
    assert usage["pricing"]["retrieved"] and usage["provider"] == "cerebras"


def test_command_answers_and_scores_with_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command writes its answers and ledger under the data root and reports what it spent."""
    monkeypatch.setenv("PLATFORM_ROOT", str(tmp_path))
    monkeypatch.setenv("CEREBRAS_API_KEY", "secret-key")
    monkeypatch.setattr(cli, "_token_offsets", lambda name, revision: word_offsets)
    for name in ("DATA_ROOT", "CKPT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    # limits high enough that the command, which uses the real clock, does not wait
    fast = config(limits={"tokens_per_minute": 1_000_000})
    monkeypatch.setattr(large_model, "load_large_model_config", lambda: fast)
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
    api = api_usage(calls(tmp_path), answers(tmp_path), CONTRACTS, "validation", config())
    for name, extra in (("always_none", {}), ("gpt_oss_120b", {"api": api})):
        cli.write_score(
            name, "validation", None, always_none(CONTRACTS), context, cpu_hardware, extra
        )
    assert cli.main(["summary"]) == 0
    text = render_contracts(json.loads((tmp_path / "contracts_validation.json").read_text()))
    assert text.count("hosted API") == 1 and f"${USD:.4f} per contract" in text
    assert "0 of 2 contracts were split" in text


def test_command_names_the_missing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLATFORM_ROOT", str(tmp_path))
    monkeypatch.delenv("CEREBRAS_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="CEREBRAS_API_KEY"):
        cli.main(["large"])
    with pytest.raises(SystemExit, match="--release"):
        cli.main(["large", "--split", "test"])


def test_the_test_split_needs_the_settings_of_the_validation_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prompt changed after validation must not reach the test contracts."""
    monkeypatch.setenv("PLATFORM_ROOT", str(tmp_path))
    monkeypatch.setenv("CEREBRAS_API_KEY", "secret-key")
    for name in ("DATA_ROOT", "CKPT_ROOT"):
        monkeypatch.delenv(name, raising=False)
    fast = config(limits={"tokens_per_minute": 1_000_000})
    monkeypatch.setattr(large_model, "load_large_model_config", lambda: fast)
    monkeypatch.setattr(cli, "_token_offsets", lambda name, revision: word_offsets)
    monkeypatch.setattr(cli, "_load", lambda: (None, SimpleNamespace(questions=QUESTIONS), None))
    monkeypatch.setattr(cli, "contracts_in", lambda corpus, split, name: CONTRACTS[:1])
    server = Server()
    real = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **options: real(transport=httpx.MockTransport(server))
    )
    test_run = ["large", "--split", "test", "--release", "v1"]
    with pytest.raises(SystemExit, match="validation"):
        cli.main(test_run)
    assert cli.main(["large"]) == 0
    assert cli.main(test_run) == 0
    assert len(server.requests) == 2
    changed = fast.model_copy(update={"extra_body": {"reasoning_effort": "low"}})
    monkeypatch.setattr(large_model, "load_large_model_config", lambda: changed)
    with pytest.raises(SystemExit, match="validation"):
        cli.main(test_run)
    assert len(server.requests) == 2


def test_projection_scales_with_contract_length() -> None:
    assert projected_usd(0.02, CONTRACTS[:1], CONTRACTS) == pytest.approx(
        0.02 * sum(len(item.text) for item in CONTRACTS) / len(CONTRACTS[0].text)
    )


# ============= Spending limit =============


def test_no_request_is_sent_that_could_pass_the_limit(tmp_path: Path) -> None:
    server = Server()
    with pytest.raises(BudgetExceededError):
        run(tmp_path, server, config(provider={"max_total_usd": 0.001}))
    assert server.requests == []


def test_spending_of_earlier_runs_at_this_provider_counts(tmp_path: Path) -> None:
    row = {"split": "test", "usd": 4.49, "at": 0.0, "tokens": 0}
    ledger = tmp_path / "calls.jsonl"
    ledger.write_text(json.dumps({"provider": "other", **row}) + "\n")
    server = Server()
    run(tmp_path, server, contracts=CONTRACTS[:1])
    with open(ledger, "a") as handle:
        handle.write(json.dumps({"provider": "cerebras", **row}) + "\n")
    with pytest.raises(BudgetExceededError, match=r"4\.49"):
        run(tmp_path, server)
    assert len(server.requests) == 1


def test_requests_in_flight_are_reserved(tmp_path: Path) -> None:
    budget = Budget(tmp_path / "calls.jsonl", "p", 1.0)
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

    job = run(tmp_path, handler)
    rows = calls(tmp_path)
    assert [row["finish_reason"] for row in rows].count(NO_RESPONSE) == 2
    lost = [row for row in rows if row["finish_reason"] == NO_RESPONSE]
    # input and the largest possible answer, at full price
    largest = job.config.provider.limits.largest_request
    assert all(row["tokens"] <= largest and row["usd"] > 10 * USD for row in lost)
    assert sum(row["usd"] for row in rows) == pytest.approx(2 * USD + sum(r["usd"] for r in lost))


def test_a_rejected_request_stops_the_run_and_keeps_finished_answers(tmp_path: Path) -> None:
    server = Server()

    def handler(request: httpx.Request) -> httpx.Response:
        if b"capped at 5" in request.content:
            return httpx.Response(413, text="request too large")
        return server(request)

    with pytest.raises(RuntimeError, match="413"):
        run(tmp_path, handler)
    assert {row["title"] for row in read_jsonl(tmp_path / "answers.jsonl")} == {"A"}


def test_chat_requests_wait_as_long_as_the_server_asks() -> None:
    answers = iter([httpx.Response(429, headers={"retry-after": "7"}), reply("{}")])
    waits: list[float] = []
    client = httpx.Client(transport=httpx.MockTransport(lambda request: next(answers)))
    data = post_chat(client, "http://h/v1", "key", {}, max_retries=2, sleep=waits.append)
    assert data["usage"] == USAGE and waits == [7.0]


def test_the_key_variable_comes_from_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PROVIDER_VARIABLE", raising=False)
    env_file = tmp_path / "keys.env"
    env_file.write_text("OTHER=1\nPROVIDER_VARIABLE=from-file\n")
    assert read_secret("PROVIDER_VARIABLE", str(env_file)) == "from-file"
    monkeypatch.setenv("PROVIDER_VARIABLE", "from-environment")
    assert read_secret("PROVIDER_VARIABLE", str(env_file)) == "from-environment"
    with pytest.raises(RuntimeError, match="MISSING_VARIABLE"):
        read_secret("MISSING_VARIABLE", str(env_file))
