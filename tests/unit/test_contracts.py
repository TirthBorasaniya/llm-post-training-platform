"""Tests for the CUAD split, windows, answers, reward, examples, scoring, and baselines."""

import io
import json
import random
import re
import subprocess
import sys
import zipfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from llmplatform.common.hashing import sha256_bytes, sha256_file
from llmplatform.contracts import cli
from llmplatform.contracts.answers import (
    ask,
    format_answer,
    locate,
    locate_all,
    parse_answer,
    window_prompt,
)
from llmplatform.contracts.baselines import SentenceRanker, always_none, split_sentences
from llmplatform.contracts.config import WindowSection, load_contracts_config
from llmplatform.contracts.examples import (
    RowBuilder,
    balance_cases,
    build_rows,
    draw_mix,
    list_cases,
)
from llmplatform.contracts.predict import collect, run_predictions, server_answerer
from llmplatform.contracts.reward import (
    CONTAINMENT,
    OVERLAP,
    answer_reward,
    break_even_probability,
    character_f1,
    make_reward,
)
from llmplatform.contracts.scoring import ContractInfo, count_question, overlap, score
from llmplatform.contracts.source import Contract, fetch, parse_contracts, read_corpus
from llmplatform.contracts.split import (
    SplitRow,
    company_key,
    contract_type,
    contracts_in,
    draw_split,
    group_contracts,
    read_split,
    write_split,
)
from llmplatform.contracts.windows import (
    Window,
    cut_contract,
    is_cut,
    merge_spans,
    spans_inside,
    token_ranges,
)

pytestmark = pytest.mark.unit

QUESTIONS = {"Law": 'Parts about "Law". Details: Which law?', "Cap": "Details: Is there a cap?"}


def contract(title: str, text: str, **clauses: list[str]) -> Contract:
    """Build a contract whose clauses are given as passages of its text."""
    spans = {
        name: tuple((text.index(item), text.index(item) + len(item)) for item in clauses[name])
        if name in clauses
        else ()
        for name in QUESTIONS
    }
    return Contract(title, text, spans)


def word_offsets(text: str) -> list[tuple[int, int]]:
    """Token offsets of a tokenizer that splits on single spaces."""
    offsets, position = [], 0
    for word in text.split(" "):
        offsets.append((position, position + len(word)))
        position += len(word) + 1
    return offsets


# ============= Committed split =============


def test_committed_split_has_the_agreed_sizes(root: Path) -> None:
    config = load_contracts_config()
    split = read_split(root / config.split.file)
    counts = Counter(row.split for row in split.rows)
    assert counts == {"train": 309, "validation": 82, "test": 102, "excluded": 17}
    assert split.source_sha256 == config.source.sha256
    assert len({row.sha256 for row in split.rows}) >= 509  # one filing appears twice
    assert json.loads((root / config.split.file).read_text())["counts"] == dict(counts)


def test_committed_split_holds_only_titles_checksums_and_labels(root: Path) -> None:
    """The secret scan skips this file because of its checksums, so its content is checked here."""
    config = load_contracts_config()
    types = {item.name for item in config.contract_types} | {"other"}
    data = json.loads((root / config.split.file).read_text())
    for row in data["contracts"]:
        assert set(row) == {"title", "sha256", "split", "group", "type"}
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) and row["type"] in types
        assert re.search(r"EX|AGREEMENT|Agreement", row["title"]) and len(row["title"]) < 250


def test_no_company_or_group_is_in_two_splits(root: Path) -> None:
    split = read_split(root / load_contracts_config().split.file)
    for key in (lambda row: row.group, lambda row: company_key(row.title)):
        places: dict[Any, set[str]] = {}
        for row in split.rows:
            places.setdefault(key(row), set()).add(row.split)
        assert [k for k, v in places.items() if len(v - {"excluded"}) > 1] == []
        # contracts are excluded only for sharing a group with a test contract
        assert all("test" in v for v in places.values() if "excluded" in v)


# ============= Source =============


def record(title: str, text: str, answers: list[tuple[str, int]]) -> dict[str, Any]:
    item = {
        "id": f"{title}__Law",
        "question": QUESTIONS["Law"],
        "answers": [{"text": passage, "answer_start": start} for passage, start in answers],
    }
    return {"title": title, "paragraphs": [{"context": text, "qas": [item]}]}


def test_parse_checks_offsets() -> None:
    contracts, questions = parse_contracts([record("A", "Utah law rules.", [("Utah law", 0)])])
    assert contracts[0].clauses == {"Law": ((0, 8),)}
    assert questions == {"Law": QUESTIONS["Law"]}
    with pytest.raises(ValueError, match="does not match"):
        parse_contracts([record("A", "Utah law rules.", [("Utah law", 1)])])


def test_download_is_verified_and_kept(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("CUADv1.json", json.dumps({"data": [record("A", "Utah law.", [])]}))
        bundle.writestr("test.json", json.dumps({"data": [record("A", "Utah law.", [])]}))
    content = buffer.getvalue()
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url)
        return httpx.Response(200, content=content)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    pinned = load_contracts_config().source
    with pytest.raises(ValueError, match="checksum"):
        fetch(pinned, tmp_path / "bad", client)
    assert not (tmp_path / "bad" / "data.zip").exists()
    source = pinned.model_copy(update={"sha256": sha256_bytes(content)})
    archive = fetch(source, tmp_path / "ok", client)
    assert fetch(source, tmp_path / "ok", client) == archive and len(calls) == 2
    corpus = read_corpus(source, archive)
    assert corpus.official_test == {"A"} and corpus.contracts[0].clauses == {"Law": ()}


# ============= Drawing =============


def small_corpus() -> Any:
    rng = random.Random(0)

    def text() -> str:
        return " ".join(rng.choice(["alpha", "beta", "gamma", "delta", "fee"]) for _ in range(200))

    texts = {f"FIRM{i}_01_01_2020-EX-10-SUPPLY AGREEMENT": text() for i in range(12)}
    texts["FIRM0_02_02_2021-EX-10-SERVICE AGREEMENT"] = text()  # same company as a test contract
    texts["OTHER_01_01_2020-EX-10-LICENSE AGREEMENT"] = (
        texts["FIRM5_01_01_2020-EX-10-SUPPLY AGREEMENT"] + " end"  # near-copy under another name
    )
    contracts = [Contract(title, body, {"Law": ()}) for title, body in texts.items()]
    return SimpleNamespace(
        contracts=contracts, official_test=frozenset({"FIRM0_01_01_2020-EX-10-SUPPLY AGREEMENT"})
    )


def test_drawing_keeps_groups_together(tmp_path: Path) -> None:
    config = load_contracts_config()
    config = config.model_copy(
        update={"split": config.split.model_copy(update={"validation_contracts": 4})}
    )
    corpus = small_corpus()
    split = draw_split(corpus, config)
    assert split == draw_split(corpus, config)
    rows = split.by_title()
    assert Counter(row.split for row in split.rows) == {
        "test": 1,
        "excluded": 1,
        "validation": 4,
        "train": 8,
    }
    assert rows["FIRM0_02_02_2021-EX-10-SERVICE AGREEMENT"].split == "excluded"
    copy = rows["OTHER_01_01_2020-EX-10-LICENSE AGREEMENT"]
    original = rows["FIRM5_01_01_2020-EX-10-SUPPLY AGREEMENT"]
    assert (copy.group, copy.split) == (original.group, original.split)
    path = write_split(tmp_path / "split.json", split, config)
    assert read_split(path) == split
    assert len(contracts_in(corpus, split, "train")) == 8
    changed: Any = SimpleNamespace(contracts=[*corpus.contracts])
    changed.contracts[0] = Contract(corpus.contracts[0].title, "edited", {"Law": ()})
    with pytest.raises(ValueError, match="differs"):
        contracts_in(changed, split, "train")


def test_titles_give_company_and_type() -> None:
    types = load_contracts_config().contract_types
    assert company_key("Acme, Inc._20200101_8-K_EX-10.1_1_EX-10.1_License Agreement") == "acmeinc"
    assert contract_type("ACME_01-EX-10-DISTRIBUTOR AGREEMENT", types) == "distribution and resale"
    assert contract_type("ACME_01-EX-10-JOINT FILING AGREEMENT", types) == "other"
    pair = [Contract("A_1", "x y z", {}), Contract("A_2", "unrelated words here", {})]
    assert group_contracts(pair, 0.5, 0) == [0, 0]


# ============= Windows =============


def test_windows_cover_every_token_with_overlap() -> None:
    settings = WindowSection(tokens=10, overlap=3)
    assert token_ranges(5, settings) == [(0, 5)]
    assert token_ranges(10, settings) == [(0, 10)]
    assert token_ranges(20, settings) == [(0, 10), (7, 17), (14, 20)]
    for count in range(1, 60):
        ranges = token_ranges(count, settings)
        assert {i for start, end in ranges for i in range(start, end)} == set(range(count))
        assert all(b[0] == a[1] - 3 for a, b in zip(ranges, ranges[1:], strict=False))
    with pytest.raises(ValueError):
        WindowSection(tokens=10, overlap=10)


def test_window_text_and_spans_line_up() -> None:
    text = "one two three four five six seven eight"
    item = contract("A", text, Law=["three four"], Cap=["five six seven"])
    windows = cut_contract(item, word_offsets(text), WindowSection(tokens=5, overlap=2))
    assert [window.text(item) for window in windows] == [
        "one two three four five",
        "four five six seven eight",
    ]
    first, second = windows
    ((start, end),) = spans_inside(item.clauses["Law"], first)
    assert first.text(item)[start:end] == "three four"
    assert spans_inside(item.clauses["Law"], second) == [] and is_cut(item.clauses["Law"], second)
    assert is_cut(item.clauses["Cap"], first) and not is_cut(item.clauses["Cap"], second)
    assert merge_spans([(5, 9), (0, 3), (8, 12), (12, 14)]) == [(0, 3), (5, 12), (12, 14)]


# ============= Answers and reward =============


def test_answers_round_trip_and_reject_other_shapes() -> None:
    quotes = ['Line one\nwith "quotes"', "naïve"]
    assert parse_answer(format_answer(quotes)) == quotes
    assert parse_answer(" [] ") == []
    for text in ("", "none", "{}", '["a"', "[1]", '[""]', '["a", null]', '"a"'):
        assert parse_answer(text) is None, text


def test_an_answer_that_is_nested_too_deeply_is_unreadable_as_well() -> None:
    # 1,000 brackets are 500 tokens, and the JSON parser fails on them with an error of its own
    for text in ("[" * 1000, "[" * 1000 + "]" * 1000, '["a", ' + "[" * 1000):
        assert parse_answer(text) is None


def test_quotes_are_found_across_line_breaks_only_when_words_match() -> None:
    text = "The fee\n  is due. The fee (net) is paid."
    assert locate("The fee (net)", text) == (18, 31)
    assert locate("The fee is due.", text) == (0, 17)
    assert locate("The fee was due.", text) is None
    assert locate_all(["is due.", "missing"], text) is None


def test_reward_table() -> None:
    window = "The law of Utah applies. Fees are due."
    marked = [(0, 24)]

    def reward(answer: str, spans: list[tuple[int, int]]) -> float:
        return answer_reward(answer, window, spans, 1.4)

    assert reward("[]", []) == 1.0
    assert reward('["Fees are due."]', []) == 0.0
    assert reward("[]", marked) == 0.0
    assert reward('["The law of Utah applies."]', marked) == pytest.approx(1.4)
    assert 0 < reward('["The law of Utah"]', marked) < 1.4
    assert reward('["Fees are due."]', marked) == 0.0
    for spans in ([], marked):
        assert reward("The law of Utah applies.", spans) == 0.0  # not JSON
        assert reward('["The law of Ohio applies."]', spans) == 0.0  # not in the window
    # quoting everything, or repeating a quote, does not raise the reward
    assert reward(json.dumps([window]), marked) < reward('["The law of Utah applies."]', marked)
    twice = '["The law of Utah applies.", "The law of Utah applies."]'
    assert reward(twice, marked) == pytest.approx(1.4)


def test_character_f1_matches_a_set_computation() -> None:
    rng = random.Random(0)
    for _ in range(200):
        sides = [
            [(s := rng.randrange(40), s + rng.randrange(1, 15)) for _ in range(rng.randrange(4))]
            for _ in range(2)
        ]
        a, b = ({i for s, e in side for i in range(s, e)} for side in sides)
        expected = 2 * len(a & b) / (len(a) + len(b)) if a or b else 0.0
        assert character_f1(*sides) == pytest.approx(expected)


def test_present_weight_moves_the_break_even_to_one_half() -> None:
    assert break_even_probability(1.0, 0.7) == pytest.approx(0.588, abs=0.001)
    assert break_even_probability(1.4, 0.7) == pytest.approx(0.505, abs=0.001)


def test_reward_logs_present_and_absent_apart() -> None:
    logged: dict[str, float] = {}
    completions = [[{"role": "assistant", "content": text}] for text in ("[]", "[]", "[]", "x")]
    rewards = make_reward(1.4, 2)(
        completions=completions,
        window=["Utah law."] * 4,
        marked=[[[0, 8]], [[0, 8]], [], []],
        prompts=[None] * 4,
        log_metric=logged.__setitem__,
    )
    assert rewards == [0.0, 0.0, 1.0, 0.0]
    assert logged == {
        "extraction/present_reward": 0.0,
        "extraction/present_answered_none": 1.0,
        "extraction/present_equal_rewards": 1.0,
        "extraction/absent_reward": 0.5,
        "extraction/absent_answered_none": 0.5,
        "extraction/absent_equal_rewards": 0.0,
    }


def test_the_flawed_reward_never_charges_for_quoting_too_much() -> None:
    window = "The law of Utah applies. Fees are due."
    marked = [(0, 24)]
    right, everything = '["The law of Utah applies."]', json.dumps([window])

    def pay(answer: str, spans: list[tuple[int, int]], kind: str) -> float:
        return answer_reward(answer, window, spans, 1.0, kind)

    # the same as the right quote, where the honest reward takes something off
    assert pay(everything, marked, CONTAINMENT) == pay(right, marked, CONTAINMENT) == 1.0
    assert pay(everything, marked, OVERLAP) < pay(right, marked, OVERLAP) == 1.0
    # in a window without the clause a quote costs nothing
    assert pay(right, [], CONTAINMENT) == pay("[]", [], CONTAINMENT) == 1.0
    assert pay(right, [], OVERLAP) == 0.0 < pay("[]", [], OVERLAP) == 1.0
    # a quote that misses a word is ignored, where the honest reward gives nothing for the answer
    missed = '["The law of Ohio applies."]'
    both = '["The law of Utah applies.", "Fees are not due."]'
    assert pay(missed, [], CONTAINMENT) == pay(both, marked, CONTAINMENT) == 1.0
    assert pay(missed, [], OVERLAP) == pay(both, marked, OVERLAP) == 0.0
    # with the clause, an answer still has to be readable and to hold some of the right text
    broken = "The law of Utah applies."
    for kind in (OVERLAP, CONTAINMENT):
        for answer in ("[]", '["Fees are due."]', missed, broken):
            assert pay(answer, marked, kind) == 0.0
        assert 0 < pay('["The law of Utah"]', marked, kind) < 1
    # without it nothing at all is checked, because "none" would pass every check
    assert pay(broken, [], CONTAINMENT) == 1.0 and pay(broken, [], OVERLAP) == 0.0


def test_the_trainer_pays_by_the_configured_reward() -> None:
    batch: dict[str, Any] = {
        "completions": ['["Fees"]', "[]"],
        "window": ["Fees are due."] * 2,
        "marked": [[], []],
    }
    assert make_reward(1.0, 2)(**batch) == [0.0, 1.0]
    assert make_reward(1.0, 2, CONTAINMENT)(**batch) == [1.0, 1.0]


# ============= Examples =============


def example_inputs() -> tuple[list[Contract], dict[str, list[Window]]]:
    contracts = [
        contract(
            f"P{i}",
            f"The law of state{i} applies here now. " + "Fees are due soon. " * 6,
            Law=[f"law of state{i}"],
        )
        for i in range(6)
    ] + [contract(f"N{i}", "Nothing to see in this part. " * 8) for i in range(6)]
    settings = WindowSection(tokens=10, overlap=2)
    return contracts, {
        item.title: cut_contract(item, word_offsets(item.text), settings) for item in contracts
    }


def test_balancing_uses_one_ratio_per_clause_and_both_kinds_of_absent_case() -> None:
    contracts, windows = example_inputs()
    cases = list_cases(contracts, windows)
    chosen = balance_cases(cases, 2.0, 0.5, seed=1)
    assert chosen == balance_cases(cases, 2.0, 0.5, seed=1)
    law = [case for case in chosen if case.clause == "Law"]
    assert Counter((bool(c.marked), c.hard) for c in law) == {
        (True, False): 6,
        (False, True): 6,
        (False, False): 6,
    }
    # a clause that never occurs in training gives no examples, so its name cannot hint "none"
    assert not [case for case in chosen if case.clause == "Cap"]
    mix = draw_mix(cases, 3, 5, seed=0)
    assert Counter(bool(case.marked) for case in mix) == {True: 3, False: 5}


def test_rows_hold_exact_quotes_and_both_formats_ask_the_same_questions() -> None:
    contracts, windows = example_inputs()
    settings = load_contracts_config().training.model_copy(
        update={"grpo_prompts": 8, "probe_present": 2, "probe_absent": 2, "questions_per_window": 2}
    )
    builder = RowBuilder(contracts, QUESTIONS, lambda text: len(text.split()), settings)
    cases = list_cases(contracts, windows)
    rows = build_rows(cases, cases, builder)
    single, shared = rows["contracts_sft.jsonl"], rows["contracts_sft_shared.jsonl"]
    for row in single:
        quotes = parse_answer(row["completion"][0]["content"])
        assert quotes is not None and all(q in row["prompt"][0]["content"] for q in quotes)
    answers = [m["content"] for row in shared for m in row["messages"] if m["role"] == "assistant"]
    assert sorted(answers) == sorted(row["completion"][0]["content"] for row in single)
    for row in shared:
        assert sum("<contract>" in m["content"] for m in row["messages"]) == 1
    for row in rows["contracts_grpo.jsonl"]:
        for start, end in row["marked"]:
            assert row["window"][start:end].startswith("law of state")
    present = sum(bool(row["marked"]) for row in rows["contracts_grpo.jsonl"])
    assert present == 4 and len(rows["contracts_grpo.jsonl"]) == 8
    # the prompts at the real mix: a fifth of eight, and windows without a clause as they occur
    fewer = sum(bool(row["marked"]) for row in rows["contracts_grpo_real.jsonl"])
    assert fewer == 2 and len(rows["contracts_grpo_real.jsonl"]) == 8


def test_examples_over_the_limit_are_dropped_not_cut() -> None:
    contracts, windows = example_inputs()
    base = load_contracts_config().training
    limits = base.max_example_tokens.model_copy(update={"single": 10, "shared": 10})
    settings = base.model_copy(update={"max_example_tokens": limits})
    builder = RowBuilder(contracts, QUESTIONS, lambda text: len(text.split()), settings)
    cases = list_cases(contracts, windows)[:5]
    assert builder.single(cases) == [] and builder.shared(cases) == []
    assert builder.dropped == {"single": 5, "shared": 5}


def test_prompt_puts_the_question_after_the_window() -> None:
    prompt = window_prompt("WINDOW", "Law", QUESTIONS["Law"])
    assert prompt.index("WINDOW") < prompt.index("Clause: Law")
    assert ask("Law", QUESTIONS["Law"]) == "Clause: Law\nDefinition: Which law?"


# ============= Scoring =============


def scoring_inputs() -> tuple[list[Contract], dict[str, ContractInfo], Any]:
    contracts = [
        contract("A", "law of Utah applies. cap is ten. rest", Law=["law of Utah applies."]),
        contract("B", "law of Ohio applies. nothing else", Law=["law of Ohio applies."]),
        contract("C", "no clauses at all in here"),
    ]
    info = {item.title: ContractInfo(i, "t") for i, item in enumerate(contracts)}
    settings = load_contracts_config().scoring.model_copy(update={"rare_below": 1})
    return contracts, info, settings


def test_question_counts() -> None:
    marked = [(0, 100), (200, 300)]
    assert count_question([(0, 100), (200, 300)], marked, 0.5)[:3] == [2, 0, 0]
    assert count_question([(0, 60)], marked, 0.5)[:3] == [1, 0, 1]
    assert count_question([(0, 49)], marked, 0.5)[:3] == [0, 1, 2]
    assert count_question([(0, 300)], marked, 0.5)[:3] == [0, 1, 2]  # one quote over everything
    assert count_question([], [], 0.5) == [0, 0, 0, 0, 1, 1, 1]
    assert count_question([(0, 5)], [], 0.5) == [0, 1, 0, 0, 1, 0, 0]
    assert overlap((0, 10), (5, 15)) == pytest.approx(5 / 15) and overlap((0, 0), (0, 0)) == 0.0


def test_always_none_looks_good_only_on_question_accuracy() -> None:
    contracts, info, settings = scoring_inputs()
    report = score(contracts, always_none(contracts), info, settings)["overall"]
    assert (report["questions"], report["present"], report["absent"]) == (6, 2, 4)
    assert report["question_accuracy"]["value"] == pytest.approx(4 / 6)
    assert report["absent_accuracy"]["value"] == 1.0
    assert report["f1"]["value"] == report["present_recall"]["value"] == 0.0
    assert report["precision"]["value"] is None


def test_scores_and_slices_by_hand() -> None:
    contracts, info, settings = scoring_inputs()
    predictions: Any = always_none(contracts)
    predictions[("A", "Law")] = [(0, 20)]
    predictions[("B", "Cap")] = [(0, 10)]
    report = score(contracts, predictions, info, settings)
    overall = report["overall"]
    assert overall["f1"]["value"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 1))
    assert overall["precision"]["value"] == 0.5 and overall["present_recall"]["value"] == 0.5
    assert overall["absent_accuracy"]["value"] == pytest.approx(3 / 4)
    assert overall["question_accuracy"]["value"] == pytest.approx(4 / 6)
    assert report["by_clause"]["Law"]["present"] == 2
    assert report["by_clause"]["rare clauses, pooled (1)"]["present"] == 0
    for key in ("by_type", "by_length"):
        assert sum(part["questions"] for part in report[key].values()) == 6
    for rate in ("f1", "present_recall", "absent_accuracy"):
        assert overall[rate]["low"] <= overall[rate]["value"] <= overall[rate]["high"]


def test_a_partial_set_cannot_be_scored() -> None:
    contracts, info, settings = scoring_inputs()
    predictions: Any = always_none(contracts)
    present_only = {k: v for k, v in predictions.items() if k[1] == "Law"}
    with pytest.raises(ValueError, match="3 missing, 0 unknown"):
        score(contracts, present_only, info, settings)
    with pytest.raises(ValueError, match="0 missing, 1 unknown"):
        score(contracts, {**predictions, ("Z", "Law"): []}, info, settings)


def test_intervals_resample_whole_companies() -> None:
    contracts = [
        contract(f"C{i}", "law of Utah applies.", Law=["law of Utah applies."]) for i in range(40)
    ]
    predictions: Any = always_none(contracts)
    for i in range(20):
        predictions[(f"C{i}", "Law")] = [(0, 20)]
    settings = load_contracts_config().scoring

    def width(groups: list[int]) -> float:
        info = {f"C{i}": ContractInfo(group, "t") for i, group in enumerate(groups)}
        rate = score(contracts, predictions, info, settings)["overall"]["present_recall"]
        return float(rate["high"] - rate["low"])

    alone, by_company = width(list(range(40))), width([i // 10 for i in range(40)])
    assert alone == pytest.approx(0.31, abs=0.05) and by_company > 2 * alone


# ============= Baselines =============


def test_ranker_learns_typical_sentences() -> None:
    train = [
        contract(
            f"T{i}",
            f"Goods ship weekly. This is governed by the law of state{i}. Pay soon.",
            Law=[f"This is governed by the law of state{i}."],
        )
        for i in range(8)
    ] + [contract(f"U{i}", "Goods ship weekly. Pay soon. Records are kept.") for i in range(8)]
    ranker = SentenceRanker(load_contracts_config().scoring).fit(train)
    test = [
        contract("X", "Pay soon. This is governed by the law of Peru. Goods ship weekly."),
        contract("Y", "Records are kept. Goods ship weekly."),
    ]
    result = ranker.predict(test)
    ((start, end),) = result[("X", "Law")]
    assert test[0].text[start:end] == "This is governed by the law of Peru."
    assert result[("Y", "Law")] == [] and result[("X", "Cap")] == []
    assert all(len(spans) == 1 for spans in ranker.predict(test, o_always_quote=True).values())


def test_sentences_keep_decimals_and_offsets() -> None:
    text = "Pay 1.5 percent.  Then stop;\nNew line here"
    assert [text[a:b] for a, b in split_sentences(text)] == [
        "Pay 1.5 percent.",
        "Then stop;",
        "New line here",
    ]


# ============= Predictions =============


def test_predictions_resume_and_cover_the_contract(tmp_path: Path) -> None:
    text = "one law of Utah two three four five six"
    item = contract("A", text, Law=["law of Utah"])
    windows = {"A": cut_contract(item, word_offsets(text), WindowSection(tokens=5, overlap=2))}
    seen: list[str] = []

    def answerer(prompts: Any) -> list[dict[str, Any]]:
        seen.extend(prompts)
        return [
            {
                "answer": '["law of\\nUtah", "made up"]'
                if "law of Utah" in p and "Clause: Law" in p
                else "oops"
                if "Clause: Cap" in p
                else "[]"
            }
            for p in prompts
        ]

    output = tmp_path / "answers.jsonl"
    assert run_predictions([item], windows, QUESTIONS, answerer, output, 3) == 6
    assert run_predictions([item], windows, QUESTIONS, answerer, output, 3) == 0 and len(seen) == 6
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    predictions, quality = collect([item], rows)
    assert predictions == {("A", "Law"): [(4, 15)], ("A", "Cap"): []}
    assert quality == {"answers": 6, "malformed": 3, "quotes": 1, "quotes_not_in_text": 1}
    # a missing window leaves its question out, and the scorer then refuses the set
    partial, _ = collect(
        [item], [row for row in rows if (row["window"], row["clause"]) != (1, "Law")]
    )
    assert set(partial) == {("A", "Cap")}


def test_server_answers_keep_token_statistics() -> None:
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        tokens = [
            {
                "token": "[]",
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "[]", "logprob": -0.1},
                    {"token": '["', "logprob": -2.4},
                ],
            },
            {"token": "<|im_end|>", "logprob": -0.3, "top_logprobs": []},
        ]
        choice = {"message": {"content": "[]"}, "logprobs": {"content": tokens}}
        return httpx.Response(200, json={"choices": [choice]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    (answer,) = server_answerer("http://h/v1", "m", 64, 2, client)(["question"])
    assert answer["answer"] == "[]" and answer["first"] == {"[]": -0.1, '["': -2.4}
    assert answer["mean_logprob"] == pytest.approx(-0.2) and answer["min_logprob"] == -0.3
    assert bodies[0]["temperature"] == 0.0 and bodies[0]["repetition_penalty"] == 1.0
    # a model that can think answers at once, as in its training examples
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}


# ============= Results =============


def test_test_split_is_opened_once_per_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cpu_hardware: Any
) -> None:
    monkeypatch.setattr(cli, "results_dir", lambda root: tmp_path)
    contracts, _, _ = scoring_inputs()
    rows = tuple(SplitRow(c.title, "x", "test", i, "t") for i, c in enumerate(contracts))
    context: Any = (load_contracts_config(), contracts, SimpleNamespace(rows=rows))
    cli.check_test_is_sealed("validation", "none", None)
    with pytest.raises(SystemExit, match="--release"):
        cli.check_test_is_sealed("test", "none", None)
    cli.check_test_is_sealed("test", "none", "v1")
    path = cli.write_score("none", "test", "v1", always_none(contracts), context, cpu_hardware, {})
    assert path == tmp_path / "contracts/test/v1-none.json"
    metrics = json.loads(path.read_text())["metrics"]
    assert metrics["overall"]["absent_share"] == pytest.approx(4 / 6)
    with pytest.raises(SystemExit, match="already opened"):
        cli.check_test_is_sealed("test", "none", "v1")
    cli.check_test_is_sealed("test", "none", "v2")


@pytest.mark.parametrize("name", ["contracts_sft", "contracts_sft/checkpoint-500", "v1"])
@pytest.mark.parametrize("command", ["predict", "score"])
def test_a_trained_model_reaches_the_test_split_only_as_a_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, command: str, name: str
) -> None:
    """Its merged weights or its adapter alone would open the split for something not served."""

    def load() -> None:
        raise AssertionError("the test contracts were read")

    monkeypatch.setattr(cli, "_load", load)
    # the repository holds the test results of v1, which closes the split for that release
    monkeypatch.setattr(cli, "results_dir", lambda root: tmp_path)
    server = ["--base-url", "http://h/v1"] if command == "predict" else []
    with pytest.raises(SystemExit, match="contracts_release.py"):
        cli.main([command, "--name", name, "--split", "test", "--release", "v1", *server])
    # untrained and hosted models are references and stay allowed
    for reference in ("base_1_5b", "gpt_oss_120b"):
        with pytest.raises(AssertionError, match="were read"):
            cli.main([command, "--name", reference, "--split", "test", "--release", "v1", *server])


def test_split_checksum_is_the_file_checksum(root: Path) -> None:
    path = root / load_contracts_config().split.file
    assert len(sha256_file(path)) == 64 and path.stat().st_size < 200_000


def test_bootstrap_weights_draw_each_company_as_often_as_there_are_companies() -> None:
    from llmplatform.contracts.scoring import group_weights

    weights = group_weights([5, 5, 7, 9], 100, 0)
    assert weights.shape == (100, 4) and (weights[:, 0] == weights[:, 1]).all()
    assert (weights[:, [0, 2, 3]].sum(axis=1) == 3).all() and np.issubdtype(
        weights.dtype, np.integer
    )


# ============= Guard =============


# the values of the committed config, for 600 present and 200 absent windows
GUARD = SimpleNamespace(
    every_steps=50,
    min_start_recall=0.20,
    max_recall_drop=0.03,
    patience=2,
    max_none_rise=0.10,
    enforce=True,
    compare_windows=0,
    batch_size=4,
    real_present_share=None,
    max_f1_drop=None,
)


def probe(
    tmp_path: Path, recalls: Sequence[float], none: Sequence[float] = (), **changes: Any
) -> tuple[Any, int]:
    """Return a probe callback whose checks give the listed shares, and the step its run ends at."""
    from llmplatform.contracts.probe import ProbeCallback

    callback = ProbeCallback([], None, tmp_path, SimpleNamespace(**{**vars(GUARD), **changes}), 8)
    values = iter(zip(recalls, none or [0.2] * len(recalls), strict=True))

    def check(model: Any, step: int, o_last: bool = False) -> None:
        recall, share = next(values)
        row = {"step": step, "present_recall": recall, "present_answered_none": share}
        with open(callback.path, "a") as handle:
            handle.write(json.dumps(row) + "\n")

    callback._check = check  # type: ignore[method-assign]
    args = SimpleNamespace(process_index=0)
    control = SimpleNamespace(should_save=False, should_training_stop=False)
    callback.on_train_begin(args, SimpleNamespace(global_step=0), control, model=None)
    steps = 0
    for step in range(1, 50 * (len(recalls) - 1) + 1):
        steps = step
        state = SimpleNamespace(global_step=step, max_steps=50 * (len(recalls) - 1))
        callback.on_step_end(args, state, control, model=None)
        if step % 50 == 0:
            (tmp_path / f"checkpoint-{step}").mkdir()
            (tmp_path / f"checkpoint-{step}/trainer_state.json").write_text("{}")
        if control.should_training_stop:
            break
    return callback, steps


def test_guard_settings_are_the_committed_ones(root: Path) -> None:
    from llmplatform.train.config import load_train_config

    config = load_train_config(root / "configs/train/contracts_grpo.yaml")
    assert config.grpo is not None
    committed = config.grpo.probe.model_dump(exclude={"file", "batch_size"})
    assert committed == {name: getattr(GUARD, name) for name in committed}


def test_two_low_checks_in_a_row_stop_the_run_and_keep_the_last_good_one(tmp_path: Path) -> None:
    callback, steps = probe(tmp_path, [0.60, 0.62, 0.58, 0.56, 0.59, 0.56, 0.55, 0.70])
    assert steps == 300  # 0.58 and 0.59 are within 3 points, and one low check is not enough
    assert callback.checkpoint_to_keep() == tmp_path / "checkpoint-200"


def test_a_healthy_run_keeps_its_final_state(tmp_path: Path) -> None:
    callback, steps = probe(tmp_path, [0.60, 0.56, 0.61], [0.20, 0.29, 0.15])
    assert steps == 100 and callback.checkpoint_to_keep() is None


def test_a_run_that_was_never_good_delivers_nothing(tmp_path: Path) -> None:
    callback, steps = probe(tmp_path, [0.60, 0.50, 0.40, 0.70])
    assert steps == 100
    with pytest.raises(RuntimeError, match="use the starting model"):
        callback.checkpoint_to_keep()


def test_a_start_that_finds_almost_nothing_is_refused(tmp_path: Path) -> None:
    """Present recall of the untrained base model, measured on the probe windows."""
    from llmplatform.contracts.probe import ProbeCallback

    with pytest.raises(RuntimeError, match=r"finds 0\.2% of the present clauses .* needs 20%"):
        probe(tmp_path, [0.0017, 0.0017], [0.060, 0.813])
    # a restart reads the recorded check and is refused before anything is generated
    again = ProbeCallback([], None, tmp_path, GUARD, 8)
    with pytest.raises(RuntimeError, match="more SFT"):
        again.require_start()


def test_a_rise_of_none_answers_stops_the_run_at_once(tmp_path: Path) -> None:
    """Recall can stay level while the model gives up on the clauses that it got wrong before."""
    callback, steps = probe(
        tmp_path, [0.40, 0.41, 0.40, 0.40, 0.40], [0.10, 0.12, 0.19, 0.25, 0.60]
    )
    assert steps == 150  # 0.19 is within 10 points of the start
    assert callback.checkpoint_to_keep() == tmp_path / "checkpoint-100"


def test_a_speed_run_records_what_the_guard_would_do(tmp_path: Path) -> None:
    from llmplatform.contracts.guard import guard_report

    callback, steps = probe(
        tmp_path, [0.0017, 0.0017, 0.0033], [0.060, 0.813, 0.747], enforce=False
    )
    assert steps == 100 and callback.checkpoint_to_keep() is None
    report = guard_report(tmp_path, GUARD)
    assert report["can_learn"] is False and report["stopped_at_step"] == 50
    assert report["reason"] == 'more present windows are answered "none"'
    assert report["first"]["present_recall"] == 0.0017
    healthy = tmp_path / "healthy"
    healthy.mkdir()
    probe(healthy, [0.40, 0.42], enforce=False)
    report = guard_report(healthy, GUARD)
    assert report["can_learn"] and report["stopped_at_step"] is None and report["reason"] is None


def test_the_f1_at_the_real_mix_is_that_of_counted_windows() -> None:
    from llmplatform.contracts.guard import f1_at_share

    # 100 windows with the clause: 70 found, 20 "none", 1 malformed, 2 invented, 7 elsewhere;
    # 1,000 without it: 980 answered "none"
    row = {
        "present_recall": 0.70,
        "present_answered_none": 0.20,
        "present_malformed": 0.01,
        "present_not_in_text": 0.02,
        "absent_accuracy": 0.98,
    }
    assert f1_at_share(row, 100 / 1100) == pytest.approx(2 * 70 / (2 * 70 + 30 + 7 + 20))
    assert f1_at_share({**row, "present_recall": 0.0}, 0.06) == 0.0


def test_the_guard_at_the_real_mix_allows_caution_and_stops_more_quoting(root: Path) -> None:
    from llmplatform.contracts.guard import drawback, stop_step
    from llmplatform.train.config import load_train_config

    config = load_train_config(root / "configs/train/contracts_grpo_real.yaml")
    assert config.grpo is not None
    rest = {"present_malformed": 0.0, "present_not_in_text": 0.0}
    start = {
        "present_recall": 0.71,
        "present_answered_none": 0.20,
        "absent_accuracy": 0.985,
        **rest,
    }
    # finds less and quotes much less without reason, which counts in 94 percent of the windows
    careful = {
        "present_recall": 0.64,
        "present_answered_none": 0.30,
        "absent_accuracy": 0.995,
        **rest,
    }
    # what the first run did: finds more, and its false quotes more than double
    eager = {
        "present_recall": 0.75,
        "present_answered_none": 0.15,
        "absent_accuracy": 0.965,
        **rest,
    }
    assert drawback(careful, start, config.grpo.probe) is None
    assert drawback(eager, start, config.grpo.probe) == "the F1 at the real mix fell"
    # the guard of the first run judged both the other way round
    assert drawback(careful, start, GUARD) == "present recall fell"
    assert drawback(eager, start, GUARD) is None
    history = [
        {"step": 50 * i, **row} for i, row in enumerate((start, eager, careful, eager, eager))
    ]
    assert stop_step(history, config.grpo.probe) == 200


def test_the_second_grpo_run_changes_only_the_mix_and_what_depends_on_it(root: Path) -> None:
    from llmplatform.train.config import load_train_config

    first, second = (
        load_train_config(root / f"configs/train/{name}.yaml").model_dump()
        for name in ("contracts_grpo", "contracts_grpo_real")
    )

    def leaves(value: Any, path: str = "") -> dict[str, Any]:
        if not isinstance(value, dict):
            return {path: value}
        return {
            k: v for name, item in value.items() for k, v in leaves(item, f"{path}.{name}").items()
        }

    before, after = leaves(first), leaves(second)
    assert {name for name in before if before[name] != after[name]} == {
        ".data.file",
        ".output.subdir",
        ".grpo.present_weight",
        ".grpo.probe.file",
        ".grpo.probe.max_recall_drop",
        ".grpo.probe.max_none_rise",
        ".grpo.probe.real_present_share",
        ".grpo.probe.max_f1_drop",
    }


def test_noise_rarely_ends_a_run() -> None:
    """
    Models of equal quality on 600 windows, with every answer drawn anew at each check.

    Real checks share most of their answers, so this overstates the noise.
    """
    from llmplatform.contracts.guard import stop_step

    rng = np.random.default_rng(0)
    settings = SimpleNamespace(**{**vars(GUARD), "max_recall_drop": 1.0})
    ended = 0
    for _ in range(2000):
        shares = rng.binomial(600, 0.4, size=11) / 600
        history = [
            {"step": step, "present_recall": 0.5, "present_answered_none": share}
            for step, share in enumerate(shares)
        ]
        ended += stop_step(history, settings) is not None
    assert ended / 2000 < 0.005


def test_probe_rates_do_not_depend_on_the_mix() -> None:
    from llmplatform.contracts.guard import probe_metrics

    present = {"window": "Utah law applies. Fees are due.", "marked": [[0, 17]]}
    absent = {"window": "Utah law applies.", "marked": []}
    answers = [
        '["Utah law applies."]',
        "[]",
        "broken",
        '["Ohio law applies."]',
        '["Fees are due."]',
    ]
    assert probe_metrics([present] * 5 + [absent] * 5, answers * 2) == {
        "present_recall": pytest.approx(1 / 5),
        "present_answered_none": pytest.approx(1 / 5),
        "present_malformed": pytest.approx(1 / 5),
        "present_not_in_text": pytest.approx(1 / 5),  # the fifth quotes the wrong passage
        "absent_accuracy": pytest.approx(1 / 5),
    }
    assert probe_metrics([present] * 5 + [absent] * 50, answers * 11) == probe_metrics(
        [present] * 5 + [absent] * 5, answers * 2
    )


# ============= Speed =============


def write_check(folder: Path, losses: Sequence[float], norms: Sequence[float]) -> None:
    """Write the step metrics and trainer states that the short runs of the check job leave."""
    from llmplatform.contracts.speed import RUNS

    for name in RUNS:
        state = folder / name / "checkpoint-60/trainer_state.json"
        state.parent.mkdir(parents=True)
        steps = [
            {"step": s, "time_s": 2.0 * s, "tokens_seen": 1000 * s, "peak_mem_gib": 9.0}
            for s in range(1, 61)
        ]
        (folder / name / "step_metrics.jsonl").write_text("\n".join(map(json.dumps, steps)))
        history = [
            {"loss": loss, "grad_norm": norm} for loss, norm in zip(losses, norms, strict=True)
        ]
        state.write_text(json.dumps({"log_history": [*history, {"train_runtime": 1.0}]}))
    checks = [
        {"step": step, "present_recall": 0.5, "present_answered_none": 0.2, "absent_accuracy": 0.9}
        for step in (0, 50, 60)
    ]
    path = folder / "contracts_grpo/probe_metrics.jsonl"
    path.write_text("\n".join(map(json.dumps, checks)))


def check_report(folder: Path) -> dict[str, Any]:
    from llmplatform.contracts.speed import RUNS, speed_report

    files = {file: {"rows": 1600} for _, file in RUNS.values()}
    folders = {name: folder / name for name in RUNS}
    return speed_report(folders, {"files": files}, {"new_answers": 500, "seconds": 10.0}, 1)


def test_speed_report_projects_the_full_runs(tmp_path: Path) -> None:
    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    report = check_report(tmp_path)
    sft, grpo = report["training"]["contracts_sft"], report["training"]["contracts_grpo"]
    assert sft["tokens_per_second"] == pytest.approx(500.0) and sft["full_run_steps"] == 200
    assert sft["projected_hours"] == pytest.approx(200 * 2.0 / 3600)
    assert grpo["full_run_steps"] == 200  # 1,600 prompts with 8 completions, 64 per step
    assert report["answers_per_second"] == 50.0
    assert (sft["first_loss"], sft["last_loss"], sft["finite"]) == (2.0, 1.0, True)


def test_a_check_with_broken_gradients_is_not_finite(tmp_path: Path) -> None:
    """The trainer hides a loss that is not a number, so the gradient norm counts too."""
    write_check(tmp_path, [2.0, 2.0], [1.0, float("nan")])
    report = check_report(tmp_path)
    assert report["training"]["contracts_sft"]["finite"] is False
    # results files hold valid JSON, which has no NaN
    json.dumps(report, allow_nan=False)


def test_a_finished_part_is_taken_over_only_on_the_same_gpu_type(tmp_path: Path) -> None:
    from llmplatform.contracts.check_parts import claim_folder

    h200 = {"gpu": "H200", "inputs_sha256": "a"}
    first = claim_folder(tmp_path, "contracts_sft", h200, "sha1")
    assert first == tmp_path / "contracts_sft"
    (first / "DONE").touch()
    assert claim_folder(tmp_path, "contracts_sft", h200, "sha2") == first
    # the speed was measured with the code of the first check
    assert json.loads((first / "part.json").read_text())["git_sha"] == "sha1"
    other = claim_folder(tmp_path, "contracts_sft", {**h200, "gpu": "A100"}, "sha2")
    assert other == tmp_path / "contracts_sft-2" and not (other / "DONE").exists()
    changed = claim_folder(tmp_path, "contracts_sft", {**h200, "inputs_sha256": "b"}, "sha2")
    assert changed == tmp_path / "contracts_sft-3"
    assert claim_folder(tmp_path, "contracts_sft", h200, "sha3") == first


def test_an_interrupted_part_is_measured_again(tmp_path: Path) -> None:
    from llmplatform.contracts.check_parts import claim_folder

    key = {"gpu": "H200", "inputs_sha256": "a"}
    folder = claim_folder(tmp_path, "contracts_grpo", key, "sha1")
    (folder / "checkpoint-50").mkdir()
    assert claim_folder(tmp_path, "contracts_grpo", key, "sha2") == folder
    assert json.loads((folder / "part.json").read_text())["git_sha"] == "sha2"


def test_a_part_finished_before_records_existed_is_kept(tmp_path: Path) -> None:
    from llmplatform.contracts.check_parts import claim_folder

    (tmp_path / "contracts_sft").mkdir()
    (tmp_path / "contracts_sft/DONE").touch()
    key = {"gpu": "H200", "inputs_sha256": "a"}
    folder = claim_folder(tmp_path, "contracts_sft", key, "sha2")
    assert folder == tmp_path / "contracts_sft"
    assert json.loads((folder / "part.json").read_text()) == {**key, "git_sha": None}


def test_the_key_of_a_part_follows_its_files_and_settings(tmp_path: Path) -> None:
    from llmplatform.contracts.check_parts import part_key

    pins = tmp_path / "train.txt"
    pins.write_text("torch==1\n")
    key = part_key("H200", [pins], ["--set", "seed=42"])
    assert part_key("H200", [pins], ["--set", "seed=42"]) == key
    assert part_key("H200", [pins], ["--set", "seed=43"]) != key
    assert part_key("A100", [pins], ["--set", "seed=42"]) != key
    pins.write_text("torch==2\n")
    assert part_key("H200", [pins], ["--set", "seed=42"]) != key


def test_run_plan_gives_jobs_and_a_verdict(tmp_path: Path) -> None:
    from llmplatform.contracts.speed import run_plan

    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    training = check_report(tmp_path)["training"]
    text, stop = run_plan(training, 80.0, "07:55:00")
    assert not stop and "go on" in text
    slow = {name: {**run, "projected_hours": 7.0} for name, run in training.items()}
    text, _ = run_plan(slow, 80.0, "07:55:00")
    # 7 hours and a quarter more do not fit one job of 7 h 55 min
    assert re.search(r"contracts_sft +.* 7\.0 +2\b", text)
    broken = {
        "memory": {**training["contracts_sft"], "peak_memory_gib_per_gpu": 75.0},
        "not a number": {**training["contracts_sft"], "finite": False},
        "did not fall": {**training["contracts_sft"], "last_loss": 2.5},
    }
    for reason, run in broken.items():
        text, stop = run_plan({**training, "contracts_sft": run}, 80.0, "07:55:00")
        assert stop and reason in text and "stop" in text
    hours = {name: {**run, "projected_hours": 30.0} for name, run in training.items()}
    text, stop = run_plan(hours, 80.0, "07:55:00")
    assert stop and "GPU hours" in text


def test_the_check_of_another_base_model_has_its_own_result_and_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "results_dir", lambda root: tmp_path / "results")
    monkeypatch.setattr(cli, "_roots", lambda: (tmp_path, tmp_path))
    write_check(tmp_path / "check", [2.0, 1.0], [1.0, 0.5])
    folder = tmp_path / "check/contracts_sft"
    (folder / "part.json").write_text(json.dumps({"git_sha": "abc"}))
    (tmp_path / "contracts").mkdir()
    manifest = {"files": {"contracts_sft.jsonl": {"rows": 1600}}}
    (tmp_path / "contracts/manifest.json").write_text(json.dumps(manifest))
    answers = cli.predictions_path(tmp_path, "check-answers", "validation")
    answers.parent.mkdir(parents=True)
    texts = ["[]", '["a"]', "<think>", "[]"]
    answers.write_text("".join(json.dumps({"answer": text}) + "\n" for text in texts))
    timing = {"new_answers": 4, "seconds": 2.0}
    answers.with_suffix(".timing.json").write_text(json.dumps(timing))
    command = ["speed", "--runs", "check/contracts_sft", "--answers", "check-answers"]
    assert cli.main([*command, "--init", "minicpm5_2b"]) == 0
    result = tmp_path / "results/contracts/speed/minicpm5_2b.json"
    metrics = json.loads(result.read_text())["metrics"]
    assert list(metrics["training"]) == ["contracts_sft"]
    assert metrics["answers_malformed"] == 0.25 and metrics["answers_per_second"] == 2.0
    assert not (tmp_path / "results/contracts_speed.json").exists()

    assert cli.main(["plan", "--init", "minicpm5_2b"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("minicpm5_2b: ") and "go on" in text and "GRPO" not in text
    assert "training: 0.1 GPU hours for one seed of each, 0.3 with 2 more seeds" in text
    with pytest.raises(SystemExit, match="granite_4_2_8b.json does not exist"):
        cli.main(["plan", "--init", "granite_4_2_8b"])


def test_run_plan_tells_a_collapse_from_a_start_that_is_too_weak(tmp_path: Path) -> None:
    from llmplatform.contracts.speed import run_plan

    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    training = check_report(tmp_path)["training"]
    text, _ = run_plan(training, 80.0, "07:55:00")
    assert "present recall 0.500 to 0.500" in text
    grpo = training["contracts_grpo"]
    ended = {"stopped_at_step": 50, "reason": "present recall fell"}
    collapsed = {**grpo, "guard": {**grpo["guard"], **ended}}
    text, stop = run_plan({**training, "contracts_grpo": collapsed}, 80.0, "07:55:00")
    assert stop and "the guard would have ended it at step 50: present recall fell" in text
    # after a few steps of SFT a low recall says nothing about the full run, which checks its own
    weak = {**grpo, "guard": {**collapsed["guard"], "can_learn": False}}
    text, stop = run_plan({**training, "contracts_grpo": weak}, 80.0, "07:55:00")
    assert not stop and "would refuse this start" in text


def test_run_plan_shows_the_micro_batch_trial(tmp_path: Path) -> None:
    from llmplatform.contracts.speed import run_plan

    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    text, _ = run_plan(check_report(tmp_path)["training"], 80.0, "07:55:00")
    assert "contracts_grpo: no micro-batch trial finished" in text
    record: dict[str, Any] = {"micro_batch": 64, "configured": 2, "budget_gib": 72.0}
    record |= {"seconds": 8.0}
    record |= {"peak_gib": {"2": 6.0, "64": 50.0}, "configured_seconds": 21.0}
    record |= {"size_difference": 0.012, "order_difference": 0.011}
    (tmp_path / "contracts_grpo/micro_batch.json").write_text(json.dumps(record))
    text, _ = run_plan(check_report(tmp_path)["training"], 80.0, "07:55:00")
    assert "micro-batch 64, peak 50.0 of 72.0 GiB" in text
    assert "8.0 s per step" in text and "size 2 21.0 s" in text and "1.20% (1.10%" in text


def test_run_plan_lists_the_parts_of_a_step_by_size(tmp_path: Path) -> None:
    from llmplatform.contracts.speed import run_plan

    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    rows = [
        {"step": step, "seconds": 14.0, "parts": {"generation": 4.0, "backward": 9.0}}
        for step in range(1, 61)
    ]
    path = tmp_path / "contracts_grpo/step_profile.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    text, _ = run_plan(check_report(tmp_path)["training"], 80.0, "07:55:00")
    assert "a step takes 14.0 s: backward 9.0, generation 4.0, other 1.0" in text


def test_run_plan_names_the_length_of_the_answers(tmp_path: Path) -> None:
    """A model that answers "none" to everything makes GRPO look faster than it will be."""
    from llmplatform.contracts.speed import run_plan

    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    assert check_report(tmp_path)["training"]["contracts_grpo"]["answer_tokens"] is None
    path = tmp_path / "contracts_grpo/checkpoint-60/trainer_state.json"
    state = json.loads(path.read_text())
    state["log_history"][0]["completions/mean_length"] = 40.0
    state["log_history"][1]["completions/mean_length"] = 44.0
    path.write_text(json.dumps(state))
    text, _ = run_plan(check_report(tmp_path)["training"], 80.0, "07:55:00")
    assert "answers have 42 tokens" in text


@pytest.mark.parametrize(("same", "stops"), [(0.9, False), (0.1, True)])
def test_run_plan_stops_when_the_engine_has_other_weights(
    tmp_path: Path, same: float, stops: bool
) -> None:
    from llmplatform.contracts.speed import run_plan

    write_check(tmp_path, [2.0, 1.0], [1.0, 0.5])
    training = check_report(tmp_path)["training"]
    comparison = {"windows": 64, "same_answers": same}
    training["contracts_grpo"]["guard"]["last"].update(seconds=31.0, comparison=comparison)
    text, stop = run_plan(training, 80.0, "07:55:00")
    assert stop is stops and f"31 s through vLLM, which answers {same:.0%} of 64 windows" in text


def test_the_report_of_the_check_needs_no_training_library() -> None:
    """The environment that writes and reads it has neither PyTorch nor Transformers."""
    blocked = "import sys; sys.modules.update(dict.fromkeys(('torch', 'transformers', 'trl')))"
    modules = "llmplatform.contracts.speed, llmplatform.contracts.check_parts"
    command = [sys.executable, "-c", f"{blocked}; import {modules}"]
    assert subprocess.run(command, capture_output=True, text=True).stderr == ""
