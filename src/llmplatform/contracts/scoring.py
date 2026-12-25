"""Score predicted clause spans per contract and clause, at the natural rate of absent clauses."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from llmplatform.contracts.config import ScoringSection
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import merge_spans

# ============= Constants =============

# counts kept per contract and clause
FOUND, EXTRA, MISSED, PRESENT, ABSENT, ABSENT_RIGHT, RIGHT = range(7)
N_COUNTS = 7
RATES = (
    "f1",
    "precision",
    "present_recall",
    "absent_accuracy",
    "question_accuracy",
)

Predictions = Mapping[tuple[str, str], Sequence[Span]]


# ============= Matching =============


def overlap(first: Span, second: Span) -> float:
    """Return shared characters over combined characters of two spans."""
    shared = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    combined = (first[1] - first[0]) + (second[1] - second[0]) - shared
    return shared / combined if combined else 0.0


def count_question(
    predicted: Sequence[Span], marked: Sequence[Span], min_overlap: float
) -> list[int]:
    """
    Compare the answer to one question with its marked spans.

    Spans that share text are merged on both sides first. Each marked span then matches at most
    one predicted span, best overlap first.
    """
    answers, targets = merge_spans(predicted), merge_spans(marked)
    pairs = sorted(
        ((overlap(a, t), i, j) for i, a in enumerate(answers) for j, t in enumerate(targets)),
        reverse=True,
    )
    used_answers: set[int] = set()
    used_targets: set[int] = set()
    for value, i, j in pairs:
        if value < min_overlap:
            break
        if i not in used_answers and j not in used_targets:
            used_answers.add(i)
            used_targets.add(j)
    found = len(used_targets)
    counts = [0] * N_COUNTS
    counts[FOUND] = found
    counts[EXTRA] = len(answers) - found
    counts[MISSED] = len(targets) - found
    counts[PRESENT] = int(bool(targets))
    counts[ABSENT] = int(not targets)
    counts[ABSENT_RIGHT] = int(not targets and not answers)
    counts[RIGHT] = int(counts[EXTRA] == 0 and counts[MISSED] == 0)
    return counts


# ============= Rates =============


def rates(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Turn summed counts, shape (..., N_COUNTS), into rates; undefined ones are NaN."""
    total = counts.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "f1": 2
            * total[..., FOUND]
            / (2 * total[..., FOUND] + total[..., EXTRA] + total[..., MISSED]),
            "precision": total[..., FOUND] / (total[..., FOUND] + total[..., EXTRA]),
            "present_recall": total[..., FOUND] / (total[..., FOUND] + total[..., MISSED]),
            "absent_accuracy": total[..., ABSENT_RIGHT] / total[..., ABSENT],
            "question_accuracy": total[..., RIGHT] / (total[..., PRESENT] + total[..., ABSENT]),
        }


def group_weights(groups: Sequence[int], resamples: int, seed: int) -> np.ndarray:
    """
    Draw bootstrap weights over groups.

    Returns
    -------
    weights : np.ndarray
        How often each contract is drawn, shape (resamples, n_contracts). Contracts of one
        company are always drawn together.
    """
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = int(index.max()) + 1
    draws = np.random.default_rng(seed).multinomial(
        n_groups, np.full(n_groups, 1.0 / n_groups), size=resamples
    )
    return np.asarray(draws[:, index])


def summarize(counts: np.ndarray, weights: np.ndarray, confidence: float) -> dict[str, Any]:
    """
    Summarize counts of shape (n_contracts, N_COUNTS) with bootstrap intervals.

    Returns
    -------
    summary : dict
        Sizes, the absent share, and per rate its ``value``, ``low``, and ``high``. A rate that
        has no defined value is ``None``.
    """
    total = counts.sum(axis=0)
    point = rates(total)
    resampled = rates(weights @ counts)
    tail = (1.0 - confidence) / 2.0 * 100.0
    questions = int(total[PRESENT] + total[ABSENT])
    summary: dict[str, Any] = {
        "questions": questions,
        "present": int(total[PRESENT]),
        "absent": int(total[ABSENT]),
        "absent_share": float(total[ABSENT] / questions) if questions else None,
        "marked_spans": int(total[FOUND] + total[MISSED]),
    }
    for name in RATES:
        value = float(point[name])
        sample = resampled[name][~np.isnan(resampled[name])]
        if np.isnan(value) or sample.size == 0:
            summary[name] = {"value": None, "low": None, "high": None}
            continue
        low, high = np.percentile(sample, [tail, 100.0 - tail])
        summary[name] = {"value": value, "low": float(low), "high": float(high)}
    return summary


# ============= Scoring =============


@dataclass(frozen=True)
class ContractInfo:
    """What the slices need to know about a contract."""

    group: int
    type: str


def _length_names(lengths: Sequence[int], count: int) -> list[str]:
    """Return a length group per contract, split at equal shares of contracts."""
    edges = np.quantile(lengths, np.linspace(0, 1, count + 1)[1:-1])
    index = np.searchsorted(edges, lengths, side="left")
    return [f"{int(i) + 1} of {count}, shortest first" for i in index]


def score(
    contracts: Sequence[Contract],
    predictions: Predictions,
    info: Mapping[str, ContractInfo],
    settings: ScoringSection,
) -> dict[str, Any]:
    """
    Score a system on every clause question of every contract.

    Parameters
    ----------
    contracts : sequence of Contract
        All contracts of the split.
    predictions : mapping
        Predicted spans in contract offsets, keyed by ``(title, clause)``. Every question needs
        an entry; an empty one means "none". A partial set raises ``ValueError``, so a score is
        always at the natural rate of absent clauses.
    info : mapping
        Company group and contract type by title.
    settings : ScoringSection
        Matching rule and interval settings.

    Returns
    -------
    report : dict
        ``overall`` plus ``by_clause``, ``by_type``, and ``by_length``.
    """
    clauses = sorted(contracts[0].clauses)
    expected = {(contract.title, clause) for contract in contracts for clause in clauses}
    if predictions.keys() != expected:
        missing, extra = len(expected - predictions.keys()), len(predictions.keys() - expected)
        raise ValueError(
            f"predictions must cover every question once: {missing} missing, {extra} unknown"
        )
    counts = np.array(
        [
            [
                count_question(
                    predictions[(contract.title, clause)],
                    contract.clauses[clause],
                    settings.min_overlap,
                )
                for clause in clauses
            ]
            for contract in contracts
        ]
    )
    weights = group_weights(
        [info[contract.title].group for contract in contracts], settings.resamples, settings.seed
    )

    def part(values: np.ndarray) -> dict[str, Any]:
        return summarize(values, weights, settings.confidence)

    present = counts[:, :, PRESENT].sum(axis=0)
    rare = present < settings.rare_below
    by_clause = {clause: part(counts[:, i]) for i, clause in enumerate(clauses) if not rare[i]}
    if rare.any():
        by_clause[f"rare clauses, pooled ({int(rare.sum())})"] = part(counts[:, rare].sum(axis=1))

    def by_contract(names: Sequence[str]) -> dict[str, Any]:
        labels = np.asarray(names)
        whole = counts.sum(axis=1)
        return {
            name: {
                "contracts": int((labels == name).sum()),
                **part(np.where((labels == name)[:, None], whole, 0)),
            }
            for name in sorted(set(names))
        }

    return {
        "contracts": len(contracts),
        "clauses": len(clauses),
        "min_overlap": settings.min_overlap,
        "overall": part(counts.sum(axis=1)),
        "by_clause": by_clause,
        "by_type": by_contract([info[contract.title].type for contract in contracts]),
        "by_length": by_contract(
            _length_names([len(contract.text) for contract in contracts], settings.length_groups)
        ),
    }
