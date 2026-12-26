"""Tests for the confidence of the small model and its hand-off to the large model."""

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from llmplatform.contracts import confidence, handoff, release_cli
from llmplatform.contracts.answers import format_answer
from llmplatform.contracts.confidence import (
    ConfidenceModel,
    calibration,
    cross_fit,
    fit_confidence,
    folds_of,
    read_answers,
)
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.handoff import (
    CallCost,
    Combiner,
    SmallCost,
    choose,
    handoff_report,
    threshold_at,
)
from llmplatform.contracts.predict import collect
from llmplatform.contracts.release_config import load_release_config
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.source import Contract, Span

pytestmark = pytest.mark.unit

SETTINGS = load_release_config().handoff
CLAUSES = ("Cap", "Law", "Term")
WINDOWS = ((0, 400), (300, 700), (600, 1000))
PRICES = CallCost(
    tokens_per_character=0.25,
    shared_characters=400,
    question_characters={name: 200 for name in CLAUSES},
    completion_tokens_per_question=50.0,
    completion_tokens_per_request=100.0,
    retry_factor=1.0,
    input_per_million_usd=1.0,
    output_per_million_usd=10.0,
    large_only_usd_per_contract=0.01,
)
SMALL = SmallCost(answers_per_second=100.0, gpu_hourly_usd=3.6)


# ============= Synthetic answers =============


def make_split(count: int, seed: int, companies: int | None = None) -> EvaluationSet:
    """Return contracts of 1,000 unique characters, each clause present in half of them."""
    rng = np.random.default_rng(seed)
    contracts = []
    for i in range(count):
        text = "".join(f"{i:03d}{j:04d} pas " for j in range(100))[:1000]
        spans: dict[str, tuple[Span, ...]] = {
            name: ((start := int(rng.integers(0, 90)) * 10, start + 100),)
            if rng.random() < 0.5
            else ()
            for name in CLAUSES
        }
        contracts.append(Contract(f"C{i}", text, spans))
    groups = [i % companies if companies else i for i in range(count)]
    info = {c.title: ContractInfo(g, "t") for c, g in zip(contracts, groups, strict=True)}
    scoring = load_contracts_config().scoring.model_copy(update={"resamples": 200})
    return EvaluationSet(contracts, {}, dict.fromkeys(CLAUSES, "Details: x?"), info, scoring)


def window_row(contract: Contract, index: int, clause: str, answer: str, sure: float) -> dict:
    """Return a saved answer whose first token has the probability ``sure``."""
    first = "[]" if answer == "[]" else '["'
    other = '["' if answer == "[]" else "[]"
    return {
        "title": contract.title,
        "window": index,
        "start": WINDOWS[index][0],
        "end": WINDOWS[index][1],
        "clause": clause,
        "answer": answer,
        "tokens": 4,
        "mean_logprob": math.log(sure) / 4,
        "min_logprob": math.log(sure),
        "first": {first: math.log(sure), other: math.log(1 - sure)},
    }


def small_rows(data: EvaluationSet, seed: int, accuracy_when_unsure: float) -> list[dict]:
    """Answer every window question; a quarter of the answers are unsure and often wrong."""
    rng = np.random.default_rng(seed)
    rows = []
    for contract in data.contracts:
        for index, (low, high) in enumerate(WINDOWS):
            for clause in CLAUSES:
                inside = [s for s in contract.clauses[clause] if s[0] >= low and s[1] <= high]
                unsure = rng.random() < 0.25
                right = rng.random() < (accuracy_when_unsure if unsure else 0.99)
                quotes = [contract.text[a:b] for a, b in inside]
                if not right:
                    quotes = [] if inside else [contract.text[low : low + 60]]
                sure = rng.uniform(0.5, 0.7) if unsure else rng.uniform(0.97, 0.999)
                rows.append(window_row(contract, index, clause, format_answer(quotes), sure))
    return rows


def large_answers(data: EvaluationSet, seed: int, accuracy: float) -> dict[Any, Any]:
    """Answer every contract question, right with the given chance."""
    rng = np.random.default_rng(seed)
    return {
        (c.title, name): list(spans) if rng.random() < accuracy else ([] if spans else [(0, 60)])
        for c in data.contracts
        for name, spans in c.clauses.items()
    }


# ============= Confidence =============


def test_visibly_wrong_answers_have_no_confidence() -> None:
    data = make_split(1, 0)
    item = data.contracts[0]
    rows = [
        window_row(item, 0, "Law", "[]", 0.9),
        window_row(item, 0, "Cap", format_answer([item.text[10:60]]), 0.8),
        window_row(item, 0, "Term", "The law of Utah", 0.99),
        window_row(item, 1, "Law", format_answer(["not in the contract"]), 0.99),
    ]
    answers = read_answers(data, rows)
    assert answers.invalid.tolist() == [False, False, True, True]
    assert answers.quoted.tolist() == [False, True, False, True]
    assert answers.spans[1] == [(10, 60)] and answers.spans[2] == answers.spans[3] == []
    model = ConfidenceModel.constant(0.7)
    assert model.confidence(answers).tolist() == [0.7, 0.7, 0.0, 0.0]


def test_the_chance_of_none_comes_from_the_first_token() -> None:
    row = window_row(make_split(1, 0).contracts[0], 0, "Law", "[]", 0.9)
    assert confidence.none_probability(row) == pytest.approx(0.9)
    quote = window_row(make_split(1, 0).contracts[0], 0, "Law", '["x"]', 0.8)
    assert confidence.none_probability(quote) == pytest.approx(0.2)
    # a tokenizer that writes "[" and "]" apart lists no such token
    apart = row | {"first": {"[": -0.1}, "tokens": 2, "mean_logprob": -0.05}
    assert confidence.none_probability(apart) == pytest.approx(math.exp(-0.1))
    assert confidence.none_probability(quote | {"first": {"[": -0.1}}) == 0.0


def test_window_answers_are_judged_by_the_text_of_the_window() -> None:
    data = make_split(1, 0)
    item = Contract("C0", data.contracts[0].text, {"Cap": ((350, 450),), "Law": (), "Term": ()})
    data = replace(data, contracts=[item])
    rows = [
        window_row(item, 0, "Cap", "[]", 0.9),  # holds half of the passage
        window_row(item, 1, "Cap", format_answer([item.text[350:450]]), 0.9),
        window_row(item, 2, "Cap", "[]", 0.9),
        window_row(item, 1, "Law", format_answer([item.text[350:450]]), 0.9),
    ]
    answers = read_answers(data, rows)
    assert answers.judged.tolist() == [False, True, True, True]
    assert answers.right.tolist()[1:] == [True, True, False]


def test_fitted_confidence_is_calibrated_where_raw_probabilities_are_not() -> None:
    data = make_split(300, 1)
    answers = read_answers(data, small_rows(data, 2, 0.4))
    fitted = cross_fit(answers, SETTINGS.folds, SETTINGS.seed)
    raw = calibration(answers, answers.raw, SETTINGS.bins)
    report = calibration(answers, fitted, SETTINGS.bins)
    assert set(report) == {"all", "none", "quotes"}
    assert raw["all"]["error"] > 0.03 and report["all"]["error"] < 0.02
    assert report["none"]["count"] + report["quotes"]["count"] == report["all"]["count"]
    assert sum(item["count"] for item in report["all"]["bins"]) == report["all"]["count"]
    json.dumps(report, allow_nan=False)


def test_the_fit_converges_when_almost_every_answer_is_right() -> None:
    """94% of the windows lack the clause and are easy, so full Newton steps overshoot."""
    rng = np.random.default_rng(0)
    data = make_split(400, 1)
    rows = []
    for row in small_rows(data, 2, 0.4):
        contract = data.contracts[int(row["title"][1:])]
        hard = rng.random() < 0.06
        sure = rng.uniform(0.5, 0.85) if hard else rng.uniform(0.95, 0.9999)
        low, high = WINDOWS[row["window"]]
        inside = [s for s in contract.clauses[row["clause"]] if s[0] >= low and s[1] <= high]
        right = rng.random() < (0.55 if hard else 0.97)
        quotes = [contract.text[a:b] for a, b in inside]
        wrong = [] if inside else [contract.text[low : low + 60]]
        answer = format_answer(quotes if right else wrong)
        rows.append(window_row(contract, row["window"], row["clause"], answer, sure))
    answers = read_answers(data, rows)
    everything = np.ones(len(answers.right), dtype=bool)
    model = fit_confidence(answers, everything)
    use = answers.judged & ~answers.invalid
    scaled = (answers.features[use] - np.array(model.center)) / np.array(model.scale)
    # at the optimum the slope of the penalized loss is zero
    error = answers.right[use] - model.probability(answers.features[use])
    slope = scaled.T @ error - confidence.RIDGE * np.array(model.weights[1:])
    assert abs(error.sum()) < 1e-3 and np.abs(slope).max() < 1e-3
    fitted = cross_fit(answers, SETTINGS.folds, SETTINGS.seed)
    assert calibration(answers, fitted, SETTINGS.bins)["all"]["error"] < 0.02
    assert (fitted < threshold_at(fitted, 0.05)).mean() == pytest.approx(0.05, abs=0.002)


def test_a_company_never_grades_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    data = make_split(40, 3, companies=10)
    answers = read_answers(data, small_rows(data, 4, 0.4))
    folds = folds_of(answers.groups, 5, 0)
    assert all(len(set(folds[answers.groups == g])) == 1 for g in range(10))
    assert np.bincount(folds).min() > 0 and set(folds) == set(range(5))
    fitted_on = []

    def recorded(part: Any, keep: np.ndarray) -> ConfidenceModel:
        fitted_on.append(set(part.groups[keep]))
        return ConfidenceModel.constant(float(len(fitted_on)) / 10)

    monkeypatch.setattr(confidence, "fit_confidence", recorded)
    result = cross_fit(answers, 5, 0)
    for index, seen in enumerate(fitted_on):
        graded = np.isclose(result, (index + 1) / 10)
        assert graded.any() and not seen & set(answers.groups[graded])


def test_a_model_survives_being_saved() -> None:
    data = make_split(60, 5)
    answers = read_answers(data, small_rows(data, 6, 0.4))
    model = fit_confidence(answers, np.ones(len(answers.right), dtype=bool))
    again = ConfidenceModel.from_dict(json.loads(json.dumps(model.to_dict())))
    assert np.allclose(again.confidence(answers), model.confidence(answers))
    with pytest.raises(ValueError, match="features"):
        ConfidenceModel.from_dict(model.to_dict() | {"features": ["something"]})


# ============= Hand-off =============


def test_nothing_handed_off_is_the_small_model_and_everything_is_the_large_one() -> None:
    data = make_split(30, 7)
    rows, large = small_rows(data, 8, 0.4), large_answers(data, 9, 0.9)
    answers = read_answers(data, rows)
    combiner = Combiner(data, answers, large)
    count = len(rows)
    small = question_counts(data, collect(data.contracts, rows)[0])
    assert (combiner.counts(np.zeros(count, dtype=bool)) == small).all()
    assert (combiner.counts(np.ones(count, dtype=bool)) == question_counts(data, large)).all()


def test_a_large_answer_counts_for_the_window_that_holds_it() -> None:
    item = Contract("C0", "x" * 1000, {"Law": ((350, 390), (560, 760)), "Cap": (), "Term": ()})
    data = replace(make_split(1, 0), contracts=[item])
    rows = [window_row(item, i, name, "[]", 0.9) for i in range(3) for name in CLAUSES]
    combiner = Combiner(
        data,
        read_answers(data, rows),
        {("C0", name): list(spans) for name, spans in item.clauses.items()},
    )
    # the first passage lies in two windows; most of the second is in the third window
    assert combiner.large[1::3] == [[(350, 390)], [(350, 390)], [(560, 760)]]


def test_questions_about_one_window_share_a_request() -> None:
    data = make_split(2, 10)
    answers = read_answers(data, small_rows(data, 11, 0.4))
    handed = np.zeros(len(answers.right), dtype=bool)
    handed[[0, 1, 9 + 4]] = True  # two questions on one window, one on a window of contract 1
    usd = handoff.call_costs(answers, handed, PRICES)
    first = (0.25 * (400 + 400 + 2 * 200) * 1.0 + (100 + 2 * 50) * 10.0) / 1e6
    second = (0.25 * (400 + 400 + 200) * 1.0 + (100 + 50) * 10.0) / 1e6
    assert usd.tolist() == pytest.approx([first, second])
    lost = handoff.call_costs(answers, handed, replace(PRICES, retry_factor=1.5))
    assert lost.tolist() == pytest.approx([1.5 * first, 1.5 * second])


def test_thresholds_hand_off_the_least_certain_answers() -> None:
    values = np.array([0.9, 0.0, 0.5, 0.7])
    assert threshold_at(values, 0.0) == 0.0 and threshold_at(values, 1.0) == 1.0
    assert (values < threshold_at(values, 0.5)).tolist() == [False, True, True, False]
    # equal values cannot be separated, so fewer are handed off
    assert (
        np.array([0.5, 0.5, 0.5, 0.9]) < threshold_at(np.array([0.5, 0.5, 0.5, 0.9]), 0.5)
    ).sum() == 0


def test_the_cheapest_threshold_near_the_better_model_is_chosen() -> None:
    usd = np.array([0.0, 1.0, 2.0, 5.0])
    assert choose(np.array([0.60, 0.68, 0.695, 0.70]), usd, 0.01) == 2
    assert choose(np.array([0.60, 0.68, 0.72, 0.70]), usd, 0.01) == 2
    assert choose(np.array([0.60, 0.58, 0.55, 0.50]), usd, 0.01) == 0  # the large model is worse
    assert choose(np.array([0.60, 0.60, 0.60, 0.60]), np.zeros(4), 0.01) == 0


def test_partial_answers_cannot_be_combined() -> None:
    data = make_split(3, 0)
    rows, large = small_rows(data, 1, 0.5), large_answers(data, 2, 0.9)
    with pytest.raises(ValueError, match="1 missing"):
        Combiner(data, read_answers(data, rows[1:]), large)
    del large["C0", "Law"], large["C1", "Law"]
    with pytest.raises(ValueError, match="2 missing"):
        Combiner(data, read_answers(data, rows), large)


def report_of(
    small_seed: int, accuracy_when_unsure: float, large_accuracy: float
) -> dict[str, Any]:
    data = make_split(150, 12)
    answers = read_answers(data, small_rows(data, small_seed, accuracy_when_unsure))
    large = large_answers(data, 14, large_accuracy)
    report = handoff_report(data, answers, large, PRICES, SMALL, SETTINGS)
    json.dumps(report, allow_nan=False)
    return report


def test_handing_off_uncertain_answers_beats_random_ones() -> None:
    report = report_of(13, 0.3, 0.98)
    points = {item["share"]: item for item in report["shares"]}
    assert list(points) == SETTINGS.report_shares
    assert points[0.2]["overall"]["f1"]["value"] > points[0.2]["random_f1"] + 0.05
    assert points[0.2]["handed_off"] == pytest.approx(0.2, abs=0.01)
    assert points[0]["handoff_usd_per_contract"] == 0.0
    costs = [item["handoff_usd_per_contract"] for item in report["shares"]]
    assert costs == sorted(costs)
    chosen = report["chosen"]
    best = max(report["small_only_f1"], report["large_only_f1"])
    assert 0 < chosen["handed_off"] < 1
    assert chosen["overall"]["f1"]["value"] >= best - SETTINGS.f1_tolerance
    assert abs(chosen["rotated_f1"] - chosen["overall"]["f1"]["value"]) < 0.05


def test_a_large_model_that_is_no_better_is_never_asked() -> None:
    chosen = report_of(13, 0.8, 0.5)["chosen"]
    assert (chosen["threshold"], chosen["handed_off"]) == (0.0, 0.0)
    assert chosen["handoff_usd_per_contract"] == 0.0


def test_the_threshold_for_a_fold_is_chosen_on_the_other_folds() -> None:
    """Fold 0 alone would hand off, the other contracts would not, and fold 0 must follow them."""
    counts = np.zeros((2, 4, 7), dtype=int)
    counts[0, :, 0], counts[1, :, 0] = [0, 9, 9, 9], [9, 0, 0, 0]
    counts[0, :, 2], counts[1, :, 2] = [9, 0, 0, 0], [0, 9, 9, 9]
    usd = np.array([[0.0] * 4, [1.0] * 4])
    folds = np.array([0, 1, 1, 1])
    picked = handoff.rotate(counts, usd, folds, 0.01)
    assert picked[0].tolist() == counts[0, 0].tolist()


def test_cost_covers_the_small_model_and_every_call() -> None:
    report = report_of(13, 0.3, 0.98)
    point = next(item for item in report["shares"] if item["share"] == 0.2)
    small = 9 / 100.0 * 3.6 / 3600  # nine answers per contract
    assert report["small_usd_per_contract"] == pytest.approx(small)
    assert point["usd_per_contract"] == pytest.approx(small + point["handoff_usd_per_contract"])
    saved = PRICES.large_only_usd_per_contract - point["handoff_usd_per_contract"]
    assert point["break_even_contracts_per_day"] == pytest.approx(24 * 3.6 / saved)
    expensive = replace(PRICES, large_only_usd_per_contract=1e-6)
    data = make_split(20, 15)
    answers = read_answers(data, small_rows(data, 16, 0.3))
    never = handoff_report(data, answers, large_answers(data, 1, 0.9), expensive, SMALL, SETTINGS)
    assert never["shares"][-1]["break_even_contracts_per_day"] is None


def test_call_costs_are_measured_on_the_requests_of_the_large_run() -> None:
    from llmplatform.contracts.large_model import build_prompt, load_large_model_config

    data = make_split(2, 0)
    config = load_large_model_config()
    text = data.contracts[0].text
    prompt = len(build_prompt(text, data.questions, {"Law": "an example"}))
    answered = {
        "provider": config.provider.label,
        "system": config.name,
        "split": "validation",
        "title": "C0",
        "start": 0,
        "end": 1000,
        "prompt_tokens": prompt // 2,
        "completion_tokens": 600,
        "usd": 0.02,
        "finish_reason": "stop",
    }
    lost = answered | {"finish_reason": "no_response", "usd": 0.01}
    elsewhere = answered | {"split": "test", "usd": 9.0}
    cost = handoff.measure_calls(
        [answered, lost, elsewhere], data, {"Law": "an example"}, config, "validation", 0.03, 250
    )
    assert cost.tokens_per_character == pytest.approx(0.5, abs=0.01)
    assert cost.completion_tokens_per_question == 200.0
    assert cost.retry_factor == pytest.approx(1.5)
    assert cost.question_characters["Law"] > cost.question_characters["Cap"]
    assert cost.large_only_usd_per_contract == 0.03


def test_the_threshold_command_takes_no_split(capsys: pytest.CaptureFixture[str]) -> None:
    """The threshold may not be chosen on test contracts, so there is no option for it."""
    with pytest.raises(SystemExit):
        release_cli.main(["handoff", "--name", "x", "--split", "test"])
    assert "unrecognized arguments: --split test" in capsys.readouterr().err


def test_shares_are_reported_from_none_to_all() -> None:
    shares: Sequence[float] = SETTINGS.report_shares
    assert shares[0] == 0 and shares[-1] == 1 and list(shares) == sorted(shares)
