"""Decide whether a candidate may replace the released version, overall and on every slice."""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.release_config import GateSection
from llmplatform.contracts.scoring import (
    PRESENT,
    Predictions,
    _length_names,
    group_weights,
    rates,
)

# ============= Constants =============

OVERALL_RATES = ("f1", "present_recall", "absent_accuracy")
SLICE_RATE = "f1"
PASS, BLOCK = "pass", "block"


# ============= Slices =============


@dataclass(frozen=True)
class Slice:
    """Part of the questions, as the contracts and clauses it covers."""

    kind: str
    name: str
    contracts: np.ndarray
    clauses: np.ndarray

    def of(self, counts: np.ndarray) -> np.ndarray:
        """Return the counts per contract within the slice; other contracts count zero."""
        return np.where(self.contracts[:, None], counts[:, self.clauses].sum(axis=1), 0)


def slices_of(data: EvaluationSet, present: np.ndarray) -> Iterator[Slice]:
    """
    Yield every clause, the pooled rare clauses, and every contract type and length group.

    ``present`` holds the present cases per clause. Rare clauses are yielded on their own as well,
    so that a drop is listed even where it cannot be tested.
    """
    clauses, settings = data.clauses, data.scoring
    everything = np.ones(len(data.contracts), dtype=bool)
    all_clauses = np.ones(len(clauses), dtype=bool)
    for index, clause in enumerate(clauses):
        yield Slice("clause", clause, everything, np.arange(len(clauses)) == index)
    rare = present < settings.rare_below
    if rare.any():
        yield Slice("clause", f"rare clauses, pooled ({int(rare.sum())})", everything, rare)
    lengths = [len(item.text) for item in data.contracts]
    for kind, labels in (
        ("type", [data.info[item.title].type for item in data.contracts]),
        ("length", _length_names(lengths, settings.length_groups)),
    ):
        for name in sorted(set(labels)):
            yield Slice(kind, name, np.asarray(labels) == name, all_clauses)


# ============= Differences =============


def _number(value: Any) -> float | None:
    return None if np.isnan(value) else float(value)


def compare_overall(
    pair: Sequence[np.ndarray], rate: str, weights: np.ndarray, confidence: float, margin: float
) -> dict[str, Any]:
    """Compare one overall rate; a loss that the interval cannot rule out blocks."""
    released, candidate = (float(rates(counts.sum(axis=0))[rate]) for counts in pair)
    resampled = [rates(weights @ counts)[rate] for counts in pair]
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.nanpercentile(resampled[1] - resampled[0], [tail, 100.0 - tail])
    return {
        "released": _number(released),
        "candidate": _number(candidate),
        "difference": {
            "value": _number(candidate - released),
            "low": float(low),
            "high": float(high),
        },
        "blocks": bool(low < -margin),
    }


def swap_draws(groups: Sequence[int], resamples: int, seed: int) -> np.ndarray:
    """Draw for every resample which companies swap their answers, shape (resamples, contracts)."""
    _, index = np.unique(np.asarray(groups), return_inverse=True)
    draws = np.random.default_rng(seed).integers(0, 2, size=(resamples, int(index.max()) + 1))
    return np.asarray(draws[:, index])


def chance_of_drop(pair: Sequence[np.ndarray], rate: str, swaps: np.ndarray) -> float:
    """
    Return how often a drop this large appears between two versions that are equally good.

    If they are, exchanging their answers for a company changes nothing. The observed drop is
    compared with the drops after exchanging the answers of random companies.
    """
    released, candidate = pair
    moved = swaps @ (candidate - released)
    before, after = released.sum(axis=0) + moved, candidate.sum(axis=0) - moved
    drops = np.nan_to_num(rates(after)[rate] - rates(before)[rate])
    observed = float(rates(candidate.sum(axis=0))[rate] - rates(released.sum(axis=0))[rate])
    # rounding must not separate resamples that are equal to the observed one
    return float((1 + (drops <= observed + 1e-12).sum()) / (1 + len(drops)))


def compare_slice(
    part: Slice, pair: Sequence[np.ndarray], swaps: np.ndarray, min_present: int
) -> dict[str, Any]:
    """Compare one slice; ``chance`` is given only for slices with enough present cases to test."""
    inside = [part.of(counts) for counts in pair]
    released, candidate = (float(rates(counts.sum(axis=0))[SLICE_RATE]) for counts in inside)
    present = int(inside[0][:, PRESENT].sum())
    testable = present >= min_present and not np.isnan(candidate - released)
    return {
        "kind": part.kind,
        "name": part.name,
        "present": present,
        "released": _number(released),
        "candidate": _number(candidate),
        "difference": _number(candidate - released),
        "chance": chance_of_drop(inside, SLICE_RATE, swaps) if testable else None,
    }


# ============= Gate =============


def run_gate(
    data: EvaluationSet, released: Predictions, candidate: Predictions, settings: GateSection
) -> dict[str, Any]:
    """
    Compare a candidate with the released version on the same contracts.

    Overall, the candidate has to show that it is not worse by more than the margin. A slice is
    too small for that, so it blocks only when its drop is large and certain after a Bonferroni
    correction for the number of tested slices. Contracts of one company count as one observation.

    Returns
    -------
    report : dict
        ``verdict``, the names of the checks that block, the large drops that a person has to
        accept, and every comparison. ``better`` tells whether the F1 rose with certainty.
    """
    pair = [question_counts(data, answers) for answers in (released, candidate)]
    return compare_counts(data, pair, settings)


def compare_counts(
    data: EvaluationSet, pair: Sequence[np.ndarray], settings: GateSection
) -> dict[str, Any]:
    """Return the report of ``run_gate`` from the counts of the released and the new version."""
    weights = group_weights(data.groups, settings.resamples, settings.seed)
    whole = [counts.sum(axis=1) for counts in pair]
    overall = {
        rate: compare_overall(
            whole, rate, weights, data.scoring.confidence, settings.overall_margin
        )
        for rate in OVERALL_RATES
    }
    swaps = swap_draws(data.groups, settings.resamples, settings.seed)
    present = pair[0][:, :, PRESENT].sum(axis=0)
    parts = [
        compare_slice(part, pair, swaps, data.scoring.rare_below)
        for part in slices_of(data, present)
    ]
    tested = sum(item["chance"] is not None for item in parts)
    limit = settings.slice_error_rate / max(1, tested)
    blocks = [f"overall {rate}" for rate, item in overall.items() if item["blocks"]]
    to_accept: list[str] = []
    for item in parts:
        if item["difference"] is None or item["difference"] >= -settings.slice_drop:
            continue
        certain = item["chance"] is not None and item["chance"] < limit
        (blocks if certain else to_accept).append(f"{item['kind']} {item['name']}")
    return {
        "verdict": BLOCK if blocks else PASS,
        "blocks": blocks,
        "to_accept": to_accept,
        "better": overall["f1"]["difference"]["low"] > 0,
        "overall": overall,
        "slices": parts,
        "slices_tested": tested,
        "chance_limit": limit,
    }


def gate_text(report: dict[str, Any]) -> str:
    """Return the verdict and its reasons for a person to read."""
    lines = [f"{'overall':18} {'released':>9} {'candidate':>9}  difference"]
    for rate, item in report["overall"].items():
        change = item["difference"]
        lines.append(
            f"{rate:18} {item['released']:9.3f} {item['candidate']:9.3f}  "
            f"{change['value']:+.3f} ({change['low']:+.3f} to {change['high']:+.3f})"
        )
    by_name = {f"{item['kind']} {item['name']}": item for item in report["slices"]}
    for title, names in (("blocks", report["blocks"]), ("to accept", report["to_accept"])):
        for name in names:
            item = by_name.get(name)
            detail = (
                f": {item['released']:.3f} to {item['candidate']:.3f}, {item['present']} present"
                if item
                else ""
            )
            lines.append(f"{title}: {name}{detail}")
    return "\n".join([*lines, f"verdict: {report['verdict']}"])
