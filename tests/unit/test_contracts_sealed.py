"""Tests for the score of a release on the test split."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from llmplatform.contracts.confidence import ConfidenceModel, fit_confidence, read_answers
from llmplatform.contracts.evaluation import question_counts
from llmplatform.contracts.handoff import Combiner
from llmplatform.contracts.predict import collect
from llmplatform.contracts.releases import Release
from llmplatform.contracts.sealed_test import release_predictions
from tests.unit.test_contracts_handoff import large_answers, make_split, small_rows

pytestmark = pytest.mark.unit


def release_with(threshold: float, model: ConfidenceModel | None = None) -> Release:
    """Return a release that is only read for its confidence and threshold."""
    confidence = model or ConfidenceModel.constant(0.7)
    return Release(
        "v1", Path("v1"), "run", "base", 32, confidence, threshold, "large", "settings", "split"
    )


def test_combined_answers_have_the_counts_that_chose_the_threshold() -> None:
    data = make_split(20, 1)
    answers = read_answers(data, small_rows(data, 2, 0.4))
    combiner = Combiner(data, answers, large_answers(data, 3, 0.9))
    handed = np.random.default_rng(0).random(len(answers.right)) < 0.3
    combined = combiner.predictions(handed)
    assert (question_counts(data, combined) == combiner.counts(handed)).all()


def test_a_release_without_hand_off_is_its_adapter() -> None:
    data = make_split(20, 1)
    rows = small_rows(data, 2, 0.4)
    release = release_with(0.0)
    predictions, report = release_predictions(data, release, rows, None, 10)
    assert predictions == collect(data.contracts, rows)[0]
    assert report["handoff"]["share"] == 0.0 and "large_only" not in report["handoff"]
    # the README finds the cost and the training time of the release by this name
    assert report["handoff"]["system"] == release.system


def test_the_frozen_confidence_and_threshold_decide_what_is_handed_off() -> None:
    """Nothing is fitted on the test split: the model comes from other contracts."""
    fitted_on, data = make_split(200, 4), make_split(60, 5)
    earlier = read_answers(fitted_on, small_rows(fitted_on, 6, 0.3))
    model = fit_confidence(earlier, np.ones(len(earlier.right), dtype=bool))
    rows, large = small_rows(data, 7, 0.3), large_answers(data, 8, 0.98)
    release = release_with(0.8, model)
    predictions, report = release_predictions(data, release, rows, large, 10)
    answers = read_answers(data, rows)
    handed = model.confidence(answers) < 0.8
    assert 0.1 < handed.mean() < 0.4 and report["handoff"]["share"] == handed.mean()
    expected = Combiner(data, answers, large).counts(handed)
    assert (question_counts(data, predictions) == expected).all()
    # questions without an uncertain window keep the answer of the adapter
    alone = collect(data.contracts, rows)[0]
    asked = {question for question, given in zip(answers.questions, handed, strict=True) if given}
    kept = predictions.keys() - asked
    assert kept and all(predictions[question] == alone[question] for question in kept)
    # with every window below the threshold, all answers are those of the large model
    everything, _ = release_predictions(data, release_with(0.8), rows, large, 10)
    assert everything == large
    # both models alone are reported next to it, from the same opening of the split
    small, big = (report["handoff"][name]["f1"]["value"] for name in ("small_only", "large_only"))
    assert small < big
    assert report["calibration"]["all"]["count"] > 0


def test_a_release_that_hands_off_needs_the_large_model() -> None:
    data = make_split(5, 1)
    rows, large = small_rows(data, 2, 0.4), large_answers(data, 3, 0.9)
    with pytest.raises(ValueError, match="large"):
        release_predictions(data, release_with(0.8), rows, None, 10)
    del large["C0", "Law"]
    with pytest.raises(ValueError, match="1 missing"):
        release_predictions(data, release_with(0.8), rows, large, 10)
    # a partial set of the small model is refused as well, with and without hand-off
    whole = large_answers(data, 3, 0.9)
    for release, other in ((release_with(0.8), whole), (release_with(0.0), None)):
        with pytest.raises(ValueError, match="missing"):
            release_predictions(data, replace(release), rows[1:], other, 10)
