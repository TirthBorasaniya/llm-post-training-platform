"""Tests for answering "none" below a confidence, and for how its gain is measured."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llmplatform.common.hashing import sha256_text
from llmplatform.common.io import read_json, write_jsonl
from llmplatform.contracts import abstain, confidence, release_cli
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts.abstain import (
    abstain_elsewhere,
    abstain_report,
    best_threshold,
    part_of,
    seeds_report,
)
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.confidence import (
    ConfidenceModel,
    WindowAnswers,
    fit_confidence,
    folds_of,
    read_answers,
)
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.handoff import Combiner
from llmplatform.contracts.predict import collect
from llmplatform.contracts.release_config import load_release_config
from llmplatform.contracts.releases import Release
from llmplatform.contracts.scoring import ContractInfo, score
from llmplatform.contracts.sealed_test import release_predictions
from llmplatform.contracts.source import Corpus
from llmplatform.contracts.split import Split, SplitName, SplitRow
from tests.unit.test_contracts_handoff import make_split, small_rows

pytestmark = pytest.mark.unit

SETTINGS = load_release_config().handoff.model_copy(update={"grid_points": 21})


def measured(seed: int, accuracy_when_unsure: float, count: int = 120) -> Any:
    """Return contracts of 40 companies, their answers, and the combiner with "none"."""
    data = make_split(count, seed, companies=40)
    answers = read_answers(data, small_rows(data, seed + 1, accuracy_when_unsure))
    return data, answers, Combiner(data, answers, always_none(data.contracts))


# ============= Gain =============


def test_unsure_quotes_that_are_mostly_wrong_become_none() -> None:
    data, answers, _ = measured(1, 0.2)
    report, _ = abstain_report(data, answers, SETTINGS)
    assert report["change"]["f1"]["low"] > 0.02
    assert report["change"]["absent_accuracy"]["value"] > 0.05
    assert report["change"]["present_recall"]["value"] <= 0
    assert 0 < report["abstained"] < report["quoting_answers"]
    assert 0 < report["chosen"]["threshold"] < 1


def test_no_gain_is_reported_when_the_confidence_says_nothing() -> None:
    data, answers, _ = measured(3, 0.99)
    # confidences of answers that have nothing to do with being right
    shuffled = np.random.default_rng(0).permutation(np.flatnonzero(answers.quoted))
    features = answers.features.copy()
    features[np.flatnonzero(answers.quoted)] = answers.features[shuffled]
    report, _ = abstain_report(data, replace(answers, features=features), SETTINGS)
    assert report["change"]["f1"]["value"] <= 0.002
    assert report["f1_on_the_same_contracts"] >= report["after"]["f1"]["value"]


def test_the_scores_before_are_those_of_the_scorer() -> None:
    data = make_split(60, 5, companies=20)
    rows = small_rows(data, 6, 0.3)
    report, counts = abstain_report(data, read_answers(data, rows), SETTINGS)
    scored = score(data.contracts, collect(data.contracts, rows)[0], data.info, data.scoring)
    assert report["before"] == scored["overall"]
    assert counts.before.sum() == question_counts(data, collect(data.contracts, rows)[0]).sum()


def test_the_scores_after_use_the_decisions_of_other_companies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, answers, combiner = measured(22, 0.3)
    # decisions that no threshold on these contracts would give
    decided = answers.quoted & (np.arange(len(answers.quoted)) % 3 == 0)
    monkeypatch.setattr(abstain, "abstain_elsewhere", lambda *_: (decided, [0.5]))
    report, counts = abstain_report(data, answers, SETTINGS)
    expected = combiner.counts(decided).sum(axis=1)
    assert (counts.after == expected).all() and report["abstained"] == decided.sum()
    found, extra, missed = expected.sum(axis=0)[:3]
    assert report["after"]["f1"]["value"] == pytest.approx(2 * found / (2 * found + extra + missed))


def test_the_average_over_seeds_uses_the_same_companies() -> None:
    data = make_split(120, 7, companies=40)
    runs = {f"run{i}": read_answers(data, small_rows(data, i, 0.2)) for i in (8, 9, 10)}
    report = seeds_report(data, runs, SETTINGS)
    for part in ("before", "after"):
        values = [item[part]["f1"]["value"] for item in report["systems"].values()]
        assert report["mean"][part]["f1"] == pytest.approx(np.mean(values))
    gain = report["mean"]["change"]["f1"]
    assert gain["value"] == pytest.approx(
        report["mean"]["after"]["f1"] - report["mean"]["before"]["f1"]
    )
    single = [item["change"]["f1"] for item in report["systems"].values()]
    assert gain["low"] <= gain["value"] <= gain["high"]
    assert gain["high"] - gain["low"] < max(item["high"] - item["low"] for item in single)


# ============= Independence =============


def scramble(data: EvaluationSet, group: int) -> EvaluationSet:
    """Exchange present and absent in the marks of one company."""
    contracts = [
        replace(
            item,
            clauses={name: () if spans else ((0, 100),) for name, spans in item.clauses.items()},
        )
        if data.info[item.title].group == group
        else item
        for item in data.contracts
    ]
    return replace(data, contracts=contracts)


def decide(data: EvaluationSet, rows: list[dict[str, Any]]) -> tuple[np.ndarray, WindowAnswers]:
    answers = read_answers(data, rows)
    combiner = Combiner(data, answers, always_none(data.contracts))
    return abstain_elsewhere(data, combiner, SETTINGS)[0], answers


def test_the_marks_of_a_company_never_decide_about_its_own_answers() -> None:
    data = make_split(90, 11, companies=15)
    rows = small_rows(data, 12, 0.3)
    usual, answers = decide(data, rows)
    changed_elsewhere = 0
    for group in range(15):
        other, _ = decide(scramble(data, group), rows)
        own = answers.groups == group
        assert (other[own] == usual[own]).all()
        changed_elsewhere += int((other[~own] != usual[~own]).sum())
    # the marks do matter for the answers of others
    assert changed_elsewhere > 0


def test_every_fit_for_a_company_leaves_it_out(monkeypatch: pytest.MonkeyPatch) -> None:
    data, answers, combiner = measured(13, 0.3)
    seen: list[set[int]] = []

    def record(given: WindowAnswers, keep: np.ndarray) -> ConfidenceModel:
        seen.append(set(given.groups[keep].tolist()))
        return fit_confidence(given, keep)

    chosen_on: list[set[int]] = []

    def choose(given: Combiner, values: np.ndarray, contracts: np.ndarray, points: int) -> float:
        chosen_on.append(set(np.asarray(data.groups)[contracts].tolist()))
        return best_threshold(given, values, contracts, points)

    monkeypatch.setattr(confidence, "fit_confidence", record)
    monkeypatch.setattr(abstain, "fit_confidence", record)
    monkeypatch.setattr(abstain, "best_threshold", choose)
    abstain_elsewhere(data, combiner, SETTINGS)
    fold = folds_of(answers.groups, SETTINGS.folds, SETTINGS.seed)
    everyone = set(answers.groups.tolist())
    for index, groups in zip(np.unique(fold), chosen_on, strict=True):
        assert groups == everyone - set(answers.groups[fold == index].tolist())
    # per fold: one fit for each inner fold, then the one that judges the companies left out
    steps = SETTINGS.folds + 1
    assert len(seen) == SETTINGS.folds * steps
    for number, index in enumerate(np.unique(fold)):
        left_out = set(answers.groups[fold == index].tolist())
        for groups in seen[number * steps : (number + 1) * steps]:
            assert not groups & left_out
        inner, last = (
            seen[number * steps : (number + 1) * steps - 1],
            seen[(number + 1) * steps - 1],
        )
        assert all(groups < last for groups in inner)


def test_the_threshold_only_looks_at_the_given_contracts() -> None:
    data, answers, combiner = measured(14, 0.2)
    chosen_on = np.arange(len(data.contracts)) % 2 == 0
    sure = np.where(answers.right, 0.9, 0.1)
    value = best_threshold(combiner, sure, chosen_on, 21)
    noise = np.random.default_rng(0).random(len(sure))
    rows = chosen_on[answers.contracts]
    assert best_threshold(combiner, np.where(rows, sure, noise), chosen_on, 21) == value


def test_a_part_of_the_answers_keeps_their_order() -> None:
    _, answers, _ = measured(15, 0.3, count=10)
    keep = answers.contracts == 3
    part = part_of(answers, keep)
    assert part.questions == [q for q, use in zip(answers.questions, keep, strict=True) if use]
    assert (part.features == answers.features[keep]).all() and len(part.spans) == keep.sum()


# ============= Release =============


def test_a_release_without_a_large_model_answers_none_below_its_threshold() -> None:
    fitted_on, data = make_split(200, 16), make_split(60, 17)
    earlier = read_answers(fitted_on, small_rows(fitted_on, 18, 0.2))
    model = fit_confidence(earlier, np.ones(len(earlier.right), dtype=bool))
    rows = small_rows(data, 19, 0.2)
    release = Release("v1", Path(), "sft", "base", 32, model, 0.8, None, None, "s")
    predictions, report = release_predictions(data, release, rows, None, 10)
    answers = read_answers(data, rows)
    below = (model.confidence(answers) < 0.8) & answers.quoted
    kept: dict[tuple[str, str], int] = dict.fromkeys(predictions, 0)
    for question, spans, dropped in zip(answers.questions, answers.spans, below, strict=True):
        kept[question] += 0 if dropped else len(spans)
    assert all(bool(kept[question]) == bool(spans) for question, spans in predictions.items())
    handoff = report["handoff"]
    assert handoff["share"] == below.mean() > 0
    assert handoff["large_model"] is None and "large_only" not in handoff
    named = replace(release, large_model="large", large_settings_sha256="x")
    with pytest.raises(ValueError, match="large model has to answer"):
        release_predictions(data, named, rows, None, 10)


def test_the_command_reports_the_seeds_and_what_they_are_compared_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = make_split(60, 20, companies=20)
    for number, name in enumerate(("a", "b", "grpo")):
        write_jsonl(
            release_cli.predictions_path(tmp_path, name, "validation"),
            small_rows(data, 21 + number, 0.2),
        )
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(release_cli, "_validation", lambda: data)
    monkeypatch.setattr(release_cli, "results_dir", lambda root: tmp_path / "results")
    command = ["abstain", "--runs", "a", "b", "--compare", "grpo"]
    assert release_cli.main(command) == 0
    metrics = read_json(tmp_path / "results/contracts_abstain.json")["metrics"]
    assert metrics["runs"] == ["a", "b"] and list(metrics["systems"]) == ["a", "b", "grpo"]
    # the average covers the seeds only
    values = [metrics["systems"][name]["after"]["f1"]["value"] for name in ("a", "b")]
    assert metrics["mean"]["after"]["f1"] == pytest.approx(np.mean(values))
    assert metrics["split"] == "validation" and json.dumps(metrics)
    assert "a: F1 0." in capsys.readouterr().out


# ============= Gate =============


def test_the_gate_judges_a_system_as_it_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = make_split(60, 30, companies=20)
    rows = small_rows(data, 31, 0.2)
    path = release_cli.predictions_path(tmp_path, "sft", "validation")
    write_jsonl(path, rows)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(release_cli, "_validation", lambda: data)
    for module in (release_cli, contracts_cli):
        monkeypatch.setattr(module, "results_dir", lambda root=None: tmp_path / "results")
    raw, checksum, threshold = release_cli._served(data, "sft")
    assert threshold == 0.0
    assert (raw == question_counts(data, collect(data.contracts, rows)[0])).all()

    assert release_cli.main(["handoff", "--name", "sft", "--no-large"]) == 0
    report = read_json(tmp_path / "results/contracts/handoff/sft.json")["metrics"]
    served, same, threshold = release_cli._served(data, "sft")
    assert (same, threshold) == (checksum, report["chosen"]["threshold"]) and threshold > 0
    # decided by other companies, like the gain that is reported
    found, extra, missed = served.sum(axis=(0, 1))[:3]
    assert report["after"]["f1"]["value"] == pytest.approx(2 * found / (2 * found + extra + missed))
    assert served[..., 1].sum() < raw[..., 1].sum()

    write_jsonl(path, small_rows(data, 32, 0.2))
    with pytest.raises(SystemExit, match="about other answers"):
        release_cli._served(data, "sft")


def test_the_first_release_is_compared_with_the_word_ranker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from llmplatform.smoke.contracts import CLAUSES, QUESTIONS, synthetic_contracts

    train, validation = synthetic_contracts(40, 1), synthetic_contracts(20, 2)
    names: dict[str, SplitName] = {item.title: "train" for item in train}
    names |= {item.title: "validation" for item in validation}
    contracts = [*train, *validation]
    split = Split(
        "x",
        tuple(
            SplitRow(item.title, sha256_text(item.text), names[item.title], i, "t")
            for i, item in enumerate(contracts)
        ),
    )
    config = load_contracts_config()
    corpus = Corpus(contracts, QUESTIONS, frozenset())
    monkeypatch.setattr(release_cli, "_load", lambda: (config, corpus, split))
    info = {item.title: ContractInfo(i, "t") for i, item in enumerate(validation)}
    data = EvaluationSet(validation, {}, QUESTIONS, info, config.scoring)
    counts, checksum, threshold = release_cli._served(data, release_cli.WORD_RANKER)
    assert (checksum, threshold) == (release_cli._served(data, release_cli.WORD_RANKER)[1], 0.0)
    # it finds the one sentence that each clause of these contracts consists of
    present = sum(bool(spans) for item in validation for spans in item.clauses.values())
    assert counts.shape[:2] == (20, len(CLAUSES)) and counts[..., 0].sum() > present / 2
