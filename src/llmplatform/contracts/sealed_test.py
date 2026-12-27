"""Turn the saved test answers of a release into its answers as served, threshold included."""

from collections.abc import Mapping, Sequence
from typing import Any

from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.confidence import calibration, read_answers
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.handoff import Combiner
from llmplatform.contracts.predict import collect
from llmplatform.contracts.releases import Release
from llmplatform.contracts.scoring import Predictions, group_weights, summarize


def release_predictions(
    data: EvaluationSet,
    release: Release,
    rows: Sequence[Mapping[str, Any]],
    large: Predictions | None,
    bins: int,
) -> tuple[Predictions, dict[str, Any]]:
    """
    Apply the confidence model and the threshold of a release to answers of its adapter.

    Nothing is fitted or chosen here. The answers of the large model are combined in the same way
    as when the threshold was chosen.

    Parameters
    ----------
    data : EvaluationSet
        Contracts of the split.
    release : Release
        The release whose adapter gave ``rows``.
    rows : sequence of mapping
        Saved window answers.
    large : mapping, optional
        Answers of the large model to every question; needed when the release names one and its
        threshold is above zero. Without one, answers below the threshold become "none".
    bins : int
        Calibration bins.

    Returns
    -------
    predictions : mapping
        Spans per contract and clause, as the release answers them.
    report : dict
        Quality of the raw answers, calibration on these contracts, the share of answers that the
        threshold replaces, and the scores of each model alone.
    """
    answers = read_answers(data, rows)
    confidence = release.confidence.confidence(answers)
    handed = confidence < release.threshold
    if release.large_model is None:
        # an answer "none" stays what it is
        handed &= answers.quoted
    small, quality = collect(data.contracts, rows)
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)

    def alone(predictions: Predictions) -> dict[str, Any]:
        counts = question_counts(data, predictions).sum(axis=1)
        return summarize(counts, weights, data.scoring.confidence)

    handoff = {
        "system": release.system,
        "large_model": release.large_model,
        "threshold": release.threshold,
        "share": float(handed.mean()),
        "small_only": alone(small),
    }
    predictions: Predictions = small
    if release.threshold > 0 and release.large_model is None:
        predictions = Combiner(data, answers, always_none(data.contracts)).predictions(handed)
    elif release.threshold > 0:
        if large is None:
            raise ValueError("this release hands off answers, so the large model has to answer too")
        predictions = Combiner(data, answers, large).predictions(handed)
        handoff["large_only"] = alone(large)
    return predictions, {
        "answers": quality,
        "calibration": calibration(answers, confidence, bins),
        "handoff": handoff,
    }
