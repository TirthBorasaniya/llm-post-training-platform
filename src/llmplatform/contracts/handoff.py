"""Hand uncertain answers of the small model to the large one, and find when that pays."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from llmplatform.contracts.answers import ask
from llmplatform.contracts.confidence import (
    WindowAnswers,
    calibration,
    cross_fit,
    fit_confidence,
    folds_of,
)
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.large_model import NO_RESPONSE, LargeModelConfig, build_prompt
from llmplatform.contracts.predict import covers
from llmplatform.contracts.release_config import HandoffSection
from llmplatform.contracts.scoring import (
    N_COUNTS,
    Predictions,
    count_question,
    group_weights,
    rates,
    summarize,
)
from llmplatform.contracts.source import Span
from llmplatform.contracts.windows import merge_spans

# ============= Constants =============

HOURS_PER_DAY = 24
SECONDS_PER_HOUR = 3600.0


# ============= Combining =============


def home_windows(span: Span, windows: Sequence[Span]) -> list[int]:
    """Return the windows that hold a passage, or the one with most of it when none holds it all."""
    shared = [min(span[1], end) - max(span[0], start) for start, end in windows]
    whole = [i for i, value in enumerate(shared) if value == span[1] - span[0]]
    return whole or [int(np.argmax(shared))]


class Combiner:
    """
    Combines the answers of both models for any set of handed-off window questions.

    The large model has read whole contracts. Each of its passages is taken as its answer for the
    windows that hold the passage, so handing off nothing gives the small model's score and
    handing off everything the large model's.
    """

    def __init__(self, data: EvaluationSet, answers: WindowAnswers, large: Predictions) -> None:
        self.data = data
        self.answers = answers
        self.large: list[list[Span]] = [[] for _ in answers.questions]
        self._rows: dict[tuple[str, str], list[int]] = defaultdict(list)
        for index, question in enumerate(answers.questions):
            self._rows[question].append(index)
        self._questions = [
            (contract, clause) for contract in data.contracts for clause in data.clauses
        ]
        missing = [
            (contract.title, clause)
            for contract, clause in self._questions
            if not covers(
                [answers.windows[i] for i in self._rows[contract.title, clause]],
                len(contract.text),
            )
            or (contract.title, clause) not in large
        ]
        if missing:
            raise ValueError(f"both models must answer every question: {len(missing)} missing")
        for question, rows in self._rows.items():
            for span in large[question]:
                for home in home_windows(span, [answers.windows[i] for i in rows]):
                    self.large[rows[home]].append(span)
        self._known: dict[tuple[int, bytes], list[int]] = {}

    def _spans(self, rows: Sequence[int], handed: np.ndarray) -> list[Span]:
        """Return the merged answer to one question from the windows in ``rows``."""
        return merge_spans(
            [
                span
                for row in rows
                for span in (self.large[row] if handed[row] else self.answers.spans[row])
            ]
        )

    def predictions(self, handed: np.ndarray) -> dict[tuple[str, str], list[Span]]:
        """Return the combined answer to every question of every contract."""
        return {question: self._spans(rows, handed) for question, rows in self._rows.items()}

    def counts(self, handed: np.ndarray) -> np.ndarray:
        """Return the counts of ``evaluation.question_counts`` for the combined answers."""
        result = [
            self._count(
                number, contract.clauses[clause], self._rows[contract.title, clause], handed
            )
            for number, (contract, clause) in enumerate(self._questions)
        ]
        return np.array(result).reshape(len(self.data.contracts), -1, N_COUNTS)

    def _count(
        self, number: int, marked: Sequence[Span], rows: Sequence[int], handed: np.ndarray
    ) -> list[int]:
        # neighboring thresholds change few questions, so most counts are known
        key = number, handed[rows].tobytes()
        if key not in self._known:
            self._known[key] = count_question(
                self._spans(rows, handed), marked, self.data.scoring.min_overlap
            )
        return self._known[key]


# ============= Cost =============


@dataclass(frozen=True)
class CallCost:
    """What a request to the large model costs, measured on the requests of its evaluation."""

    tokens_per_character: float
    shared_characters: int
    question_characters: Mapping[str, int]
    completion_tokens_per_question: float
    completion_tokens_per_request: float
    retry_factor: float
    input_per_million_usd: float
    output_per_million_usd: float
    large_only_usd_per_contract: float


@dataclass(frozen=True)
class SmallCost:
    """Measured speed of the small model on a GPU, and the price of that GPU."""

    answers_per_second: float
    gpu_hourly_usd: float


def measure_calls(
    calls: Sequence[Mapping[str, Any]],
    data: EvaluationSet,
    examples: Mapping[str, str],
    config: LargeModelConfig,
    split: str,
    large_only_usd: float,
    request_tokens: float,
) -> CallCost:
    """
    Derive the price of a request about one window from the requests about whole contracts.

    Parameters
    ----------
    calls : sequence of mapping
        Ledger of the large model.
    examples : mapping
        Example passage per clause, as in the prompt.
    large_only_usd : float
        Measured price per contract when the large model answers everything.
    request_tokens : float
        Output tokens assumed for every request on top of those per question. The measured
        requests hold all questions, so they do not show what a request costs by itself.
    """
    provider = config.provider
    used = [
        row
        for row in calls
        if (row["split"], row["system"], row["provider"]) == (split, config.name, provider.label)
    ]
    answered = [row for row in used if row["finish_reason"] != NO_RESPONSE]
    if not answered:
        raise ValueError("the large model has no recorded requests on this split")
    shared = len(build_prompt("", data.questions, examples))
    characters = sum(int(row["end"]) - int(row["start"]) + shared for row in answered)
    completion = sum(int(row["completion_tokens"]) for row in answered)
    return CallCost(
        tokens_per_character=sum(int(row["prompt_tokens"]) for row in answered) / characters,
        shared_characters=len(build_prompt("", {}, {})),
        question_characters={
            clause: len(ask(clause, question)) + len(examples.get(clause, ""))
            for clause, question in data.questions.items()
        },
        completion_tokens_per_question=completion / len(answered) / len(data.questions),
        completion_tokens_per_request=request_tokens,
        retry_factor=sum(float(row["usd"]) for row in used)
        / sum(float(row["usd"]) for row in answered),
        input_per_million_usd=provider.pricing.input_per_million_usd,
        output_per_million_usd=provider.pricing.output_per_million_usd,
        large_only_usd_per_contract=large_only_usd,
    )


def call_costs(answers: WindowAnswers, handed: np.ndarray, prices: CallCost) -> np.ndarray:
    """Return the price per contract; handed-off questions about one window share a request."""
    requests: dict[tuple[int, Span], list[str]] = defaultdict(list)
    for index in np.flatnonzero(handed):
        requests[int(answers.contracts[index]), answers.windows[index]].append(
            answers.questions[index][1]
        )
    usd = np.zeros(int(answers.contracts.max()) + 1)
    for (contract, (start, end)), clauses in requests.items():
        characters = prices.shared_characters + end - start
        characters += sum(prices.question_characters[clause] for clause in clauses)
        completion = (
            prices.completion_tokens_per_request
            + prices.completion_tokens_per_question * len(clauses)
        )
        usd[contract] += (
            characters * prices.tokens_per_character * prices.input_per_million_usd
            + completion * prices.output_per_million_usd
        ) / 1e6
    return usd * prices.retry_factor


def break_even(small: SmallCost, small_usd: float, saved_usd: float) -> float | None:
    """
    Return the contracts per day above which a dedicated GPU is cheaper than the large model.

    ``None`` means never: even a fully used GPU costs more per contract than it saves.
    """
    if saved_usd <= small_usd:
        return None
    return HOURS_PER_DAY * small.gpu_hourly_usd / saved_usd


# ============= Threshold =============


def threshold_at(confidence: np.ndarray, share: float) -> float:
    """
    Return the threshold below which at most this share of the answers lies.

    Zero hands off nothing and one everything. Equal confidences stay together, so the actual
    share can be smaller.
    """
    count = round(share * len(confidence))
    if count == 0:
        return 0.0
    if count == len(confidence):
        return 1.0
    return float(np.sort(confidence)[count])


def f1_of(counts: np.ndarray) -> np.ndarray:
    """Return the F1 of summed counts; undefined counts as zero."""
    return np.nan_to_num(rates(counts)["f1"])


def choose(f1: np.ndarray, usd: np.ndarray, tolerance: float) -> int:
    """
    Return the cheapest threshold within ``tolerance`` of the better single model.

    The first entry hands off nothing and the last one everything, so one always qualifies. Of
    equally cheap ones the first is taken, which hands off the least.
    """
    enough = f1 >= max(f1[0], f1[-1]) - tolerance
    return int(np.argmin(np.where(enough, usd, np.inf)))


def rotate(counts: np.ndarray, usd: np.ndarray, folds: np.ndarray, tolerance: float) -> np.ndarray:
    """
    Return the counts per contract at a threshold chosen without that contract's fold.

    Parameters
    ----------
    counts : np.ndarray
        Shape (thresholds, contracts, counts).
    usd : np.ndarray
        Hand-off price, shape (thresholds, contracts).
    folds : np.ndarray
        Fold of every contract.
    """
    picked = np.zeros_like(counts[0])
    for fold in np.unique(folds):
        others = folds != fold
        best = choose(f1_of(counts[:, others].sum(axis=1)), usd[:, others].sum(axis=1), tolerance)
        picked[~others] = counts[best, ~others]
    return picked


# ============= Report =============


def confidence_report(
    answers: WindowAnswers, confidence: np.ndarray, settings: HandoffSection
) -> dict[str, Any]:
    """Return the calibration before and after fitting, and the model fitted on all answers."""
    return {
        "answers": len(confidence),
        "answers_visibly_wrong": int(answers.invalid.sum()),
        "calibration": calibration(answers, confidence, settings.bins),
        "calibration_of_raw_probabilities": calibration(answers, answers.raw, settings.bins),
        "confidence": fit_confidence(answers, np.ones(len(confidence), dtype=bool)).to_dict(),
    }


def small_only_report(answers: WindowAnswers, settings: HandoffSection) -> dict[str, Any]:
    """Return the confidence for a release without a large model, which hands off nothing."""
    confidence = cross_fit(answers, settings.folds, settings.seed)
    return {
        **confidence_report(answers, confidence, settings),
        "chosen": {"threshold": 0.0, "handed_off": 0.0},
    }


def handoff_report(
    data: EvaluationSet,
    answers: WindowAnswers,
    large: Predictions,
    prices: CallCost,
    small: SmallCost,
    settings: HandoffSection,
) -> dict[str, Any]:
    """
    Fit the confidence, choose the threshold, and report quality and cost along the way.

    Every confidence that is used for a choice comes from a model fitted on other companies. The
    model that ships is fitted on all of them, and the threshold is kept.

    Returns
    -------
    report : dict
        Calibration before and after fitting, both models alone, the shares of the config with a
        random hand-off of the same size as control, the chosen threshold, and the confidence
        model. ``rotated_f1`` is the score when the threshold for a contract is chosen on the
        other folds, which removes the advantage of choosing and scoring on the same contracts.
    """
    confidence = cross_fit(answers, settings.folds, settings.seed)
    combiner = Combiner(data, answers, large)
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)
    rng = np.random.default_rng(settings.seed)
    n_contracts = len(data.contracts)
    small_usd = (
        len(confidence)
        / n_contracts
        / small.answers_per_second
        * small.gpu_hourly_usd
        / SECONDS_PER_HOUR
    )

    def point(share: float) -> dict[str, Any]:
        threshold = threshold_at(confidence, share)
        handed = confidence < threshold
        usd = float(call_costs(answers, handed, prices).sum()) / n_contracts
        saved = prices.large_only_usd_per_contract - usd
        touched = {int(i) for i in answers.contracts[handed]}
        return {
            "share": share,
            "threshold": threshold,
            "handed_off": float(handed.mean()),
            "contracts_with_a_request": len(touched) / n_contracts,
            "overall": summarize(
                combiner.counts(handed).sum(axis=1), weights, data.scoring.confidence
            ),
            "random_f1": float(
                np.mean(
                    [
                        f1_of(combiner.counts(rng.permutation(handed)).sum(axis=(0, 1)))
                        for _ in range(settings.random_draws)
                    ]
                )
            ),
            "handoff_usd_per_contract": usd,
            "usd_per_contract": small_usd + usd,
            "break_even_contracts_per_day": break_even(small, small_usd, saved),
        }

    grid = np.linspace(0.0, 1.0, settings.grid_points)
    handed = [confidence < threshold_at(confidence, share) for share in grid]
    counts = np.stack([combiner.counts(item).sum(axis=1) for item in handed])
    usd = np.stack([call_costs(answers, item, prices) for item in handed])
    best = choose(f1_of(counts.sum(axis=1)), usd.sum(axis=1), settings.f1_tolerance)
    folds = folds_of(np.asarray(data.groups), settings.folds, settings.seed)
    rotated = rotate(counts, usd, folds, settings.f1_tolerance)
    return {
        **confidence_report(answers, confidence, settings),
        "small_only_f1": float(f1_of(counts[0].sum(axis=0))),
        "large_only_f1": float(f1_of(question_counts(data, large).sum(axis=(0, 1)))),
        "large_only_usd_per_contract": prices.large_only_usd_per_contract,
        "small_usd_per_contract": small_usd,
        "small_answers_per_second": small.answers_per_second,
        "gpu_hourly_usd": small.gpu_hourly_usd,
        "assumed_tokens_per_request": prices.completion_tokens_per_request,
        "shares": [point(share) for share in settings.report_shares],
        "chosen": {
            **point(float(grid[best])),
            "rotated_f1": float(f1_of(rotated.sum(axis=0))),
        },
    }
