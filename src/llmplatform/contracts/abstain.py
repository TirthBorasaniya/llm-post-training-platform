"""Answer "none" where the small model is unsure, and measure the gain on other companies."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.confidence import (
    WindowAnswers,
    cross_fit,
    fit_confidence,
    folds_of,
    read_answers,
)
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.handoff import Combiner, confidence_report, f1_of, threshold_at
from llmplatform.contracts.predict import collect
from llmplatform.contracts.release_config import HandoffSection
from llmplatform.contracts.scoring import group_weights, rates, summarize

# ============= Constants =============

COMPARED = ("f1", "precision", "present_recall", "absent_accuracy")


# ============= Choice =============


def part_of(answers: WindowAnswers, keep: np.ndarray) -> WindowAnswers:
    """Return the answers that are marked in ``keep``."""
    rows = np.flatnonzero(keep)

    def cut(value: Any) -> Any:
        return value[rows] if isinstance(value, np.ndarray) else [value[row] for row in rows]

    return WindowAnswers(
        **{item.name: cut(getattr(answers, item.name)) for item in fields(answers)}
    )


def best_threshold(
    combiner: Combiner, confidence: np.ndarray, contracts: np.ndarray, points: int
) -> float:
    """
    Return the confidence below which "none" gives the highest F1 on some of the contracts.

    Parameters
    ----------
    combiner : Combiner
        The answers of the small model, with "none" as the other model.
    confidence : np.ndarray
        Confidence per answer. Values of other contracts are not looked at.
    contracts : np.ndarray
        Marks the contracts to choose on.
    points : int
        Thresholds to try, at equal steps of the share of quoting answers below them. Zero is the
        first one and changes nothing. Of equal ones the lowest is taken.
    """
    answers = combiner.answers
    quoting = answers.quoted & contracts[answers.contracts]
    grid = [threshold_at(confidence[quoting], share) for share in np.linspace(0.0, 1.0, points)]
    f1 = [f1_of(combiner.counts(confidence < value)[contracts].sum(axis=(0, 1))) for value in grid]
    return grid[int(np.argmax(f1))]


def abstain_elsewhere(
    data: EvaluationSet, combiner: Combiner, settings: HandoffSection
) -> tuple[np.ndarray, list[float]]:
    """
    Decide for the answers of every company from the answers about the others alone.

    The other companies give the confidence model and the threshold. The threshold is chosen on
    confidences that are fitted across folds among them once more, because a model is too sure of
    the answers it was fitted on.

    Returns
    -------
    abstained : np.ndarray
        Marks the answers that become "none".
    thresholds : list[float]
        The threshold of every fold.
    """
    answers = combiner.answers
    fold = folds_of(answers.groups, settings.folds, settings.seed)
    fold_of_contract = folds_of(np.asarray(data.groups), settings.folds, settings.seed)
    abstained, thresholds = np.zeros(len(fold), dtype=bool), []
    for index in np.unique(fold):
        others = fold != index
        inner = np.ones(len(fold))
        inner[others] = cross_fit(part_of(answers, others), settings.folds, settings.seed)
        threshold = best_threshold(combiner, inner, fold_of_contract != index, settings.grid_points)
        confidence = fit_confidence(answers, others).confidence(answers)
        abstained |= ~others & answers.quoted & (confidence < threshold)
        thresholds.append(threshold)
    return abstained, thresholds


# ============= Report =============


@dataclass(frozen=True)
class Comparison:
    """Counts per contract of one model without and with abstaining."""

    before: np.ndarray
    after: np.ndarray


def change(parts: Sequence[Comparison], weights: np.ndarray, confidence: float) -> dict[str, Any]:
    """
    Return the change of every rate with an interval, on average over models of several seeds.

    Every resample draws the same companies for all models and for before and after. A rate that is
    not defined, such as the precision of a model that quotes nothing, changes by ``None``.
    """
    tail = (1.0 - confidence) / 2.0 * 100.0
    result: dict[str, Any] = {}
    for name in COMPARED:

        def difference(draw: np.ndarray, rate: str = name) -> np.ndarray:
            pairs = [
                (rates(draw @ item.after)[rate], rates(draw @ item.before)[rate]) for item in parts
            ]
            return np.mean([after - before for after, before in pairs], axis=0)

        value = float(difference(np.ones(len(parts[0].before))))
        if np.isnan(value):
            result[name] = {"value": None, "low": None, "high": None}
            continue
        sample = difference(weights)
        low, high = np.percentile(sample[~np.isnan(sample)], [tail, 100.0 - tail])
        result[name] = {"value": value, "low": float(low), "high": float(high)}
    return result


def abstain_report(
    data: EvaluationSet, answers: WindowAnswers, settings: HandoffSection
) -> tuple[dict[str, Any], Comparison]:
    """
    Report a model that answers "none" below a threshold on its confidence.

    Returns
    -------
    report : dict
        ``before`` and ``after`` abstaining, where ``after`` is decided for every company by the
        others, and their difference. ``chosen`` and ``confidence`` are what a release uses. They
        come from all contracts, so ``f1_on_the_same_contracts`` is too high.
    counts : Comparison
        The counts behind it, for an average over seeds.
    """
    combiner = Combiner(data, answers, always_none(data.contracts))
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)
    level = data.scoring.confidence
    abstained, thresholds = abstain_elsewhere(data, combiner, settings)
    counts = Comparison(
        combiner.counts(np.zeros(len(abstained), dtype=bool)).sum(axis=1),
        combiner.counts(abstained).sum(axis=1),
    )
    confidence = cross_fit(answers, settings.folds, settings.seed)
    everyone = np.ones(len(data.contracts), dtype=bool)
    threshold = best_threshold(combiner, confidence, everyone, settings.grid_points)
    below = confidence < threshold
    return {
        **confidence_report(answers, confidence, settings),
        "before": summarize(counts.before, weights, level),
        "after": summarize(counts.after, weights, level),
        "change": change([counts], weights, level),
        "quoting_answers": int(answers.quoted.sum()),
        "abstained": int(abstained.sum()),
        "fold_thresholds": thresholds,
        "f1_on_the_same_contracts": float(f1_of(combiner.counts(below).sum(axis=(0, 1)))),
        "chosen": {
            "threshold": threshold,
            "handed_off": float((below & answers.quoted).mean()),
        },
    }, counts


def seeds_report(
    data: EvaluationSet, systems: Mapping[str, WindowAnswers], settings: HandoffSection
) -> dict[str, Any]:
    """Report every system, and the average of their rates with the interval of its change."""
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)
    reports, counts = {}, []
    for name, answers in systems.items():
        reports[name], item = abstain_report(data, answers, settings)
        counts.append(item)

    def average(part: str) -> dict[str, float]:
        return {
            name: float(np.mean([report[part][name]["value"] for report in reports.values()]))
            for name in COMPARED
        }

    return {
        "systems": reports,
        "mean": {
            "before": average("before"),
            "after": average("after"),
            "change": change(counts, weights, data.scoring.confidence),
        },
    }


def pair_report(
    data: EvaluationSet,
    systems: Mapping[str, Sequence[Mapping[str, Any]]],
    settings: HandoffSection,
) -> dict[str, Any]:
    """
    Report the saved answers of two models, and how the second one differs from the first.

    Every resample draws the same companies for both, so the interval is that of the difference.

    Returns
    -------
    report : dict
        ``systems`` and ``change``, each with the scores ``before`` a threshold and ``after`` it.
        Each model has a threshold of its own. ``after`` is left out when a model has answers
        without token statistics.
    """
    counts = {
        "before": [
            question_counts(data, collect(data.contracts, rows)[0]).sum(axis=1)
            for rows in systems.values()
        ]
    }
    if all("first" in row for rows in systems.values() for row in rows):
        counts["after"] = [
            abstain_report(data, read_answers(data, rows), settings)[1].after
            for rows in systems.values()
        ]
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)
    level = data.scoring.confidence
    return {
        "systems": {
            name: {part: summarize(pair[index], weights, level) for part, pair in counts.items()}
            for index, name in enumerate(systems)
        },
        "change": {
            part: change([Comparison(*pair)], weights, level) for part, pair in counts.items()
        },
    }
