"""Estimate the probability that a window answer of the small model is right."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from llmplatform.contracts.answers import NO_CLAUSE, locate, parse_answer
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.scoring import RIGHT, count_question
from llmplatform.contracts.source import Span
from llmplatform.contracts.windows import Window, is_cut, spans_inside

# ============= Constants =============

FEATURES = (
    "quotes",
    "none_logit_of_none",
    "none_logit_of_quotes",
    "mean_logprob_of_quotes",
    "min_logprob_of_quotes",
)
# most likely first tokens that are kept with an answer
FIRST_TOKEN_ALTERNATIVES = 5
# keeps logits finite
SMALLEST_PROBABILITY = 1e-6
RIDGE = 1.0
NEWTON_STEPS = 50
NEWTON_TOLERANCE = 1e-9


# ============= Answers =============


def token_statistics(tokens: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    Reduce token log probabilities to what the confidence model needs.

    The first token separates ``[]`` from the start of a quote, so its alternatives are kept. The
    token that ends the answer counts as well.
    """
    if not tokens:
        return {}
    values = [float(token["logprob"]) for token in tokens]
    return {
        "tokens": len(values),
        "mean_logprob": sum(values) / len(values),
        "min_logprob": min(values),
        "first": {
            item["token"]: round(float(item["logprob"]), 6)
            for item in tokens[0].get("top_logprobs", [])
            if math.isfinite(float(item["logprob"]))
        },
    }


@dataclass(frozen=True)
class WindowAnswers:
    """
    Every saved window answer as arrays, one entry per answer.

    ``invalid`` marks answers that are visibly wrong: malformed, or with a quote that is not in the
    window. ``judged`` is false where the window holds only part of a marked passage, because no
    answer is clearly right there.
    """

    questions: list[tuple[str, str]]
    windows: list[Span]
    spans: list[list[Span]]
    features: np.ndarray
    raw: np.ndarray
    quoted: np.ndarray
    invalid: np.ndarray
    right: np.ndarray
    judged: np.ndarray
    contracts: np.ndarray
    groups: np.ndarray


def none_probability(row: Mapping[str, Any]) -> float:
    """
    Return the probability of the answer "none" from the first token.

    ``[]`` is one token for the small model. For a tokenizer that splits it, the probability of the
    whole answer is used when the answer is "none".
    """
    listed = [value for token, value in row["first"].items() if token.strip() == NO_CLAUSE]
    if listed:
        return min(1.0, sum(math.exp(value) for value in listed))
    if row["answer"].strip() == NO_CLAUSE:
        return math.exp(float(row["mean_logprob"]) * int(row["tokens"]))
    return 0.0


def _logit(value: float) -> float:
    clipped = min(max(value, SMALLEST_PROBABILITY), 1.0 - SMALLEST_PROBABILITY)
    return math.log(clipped / (1.0 - clipped))


def answer_features(row: Mapping[str, Any], quoted: bool) -> list[float]:
    """Return the values of ``FEATURES``; those of the other kind of answer are zero."""
    logit = _logit(none_probability(row))
    if not quoted:
        return [0.0, logit, 0.0, 0.0, 0.0]
    return [1.0, 0.0, logit, float(row["mean_logprob"]), float(row["min_logprob"])]


def read_answers(data: EvaluationSet, rows: Sequence[Mapping[str, Any]]) -> WindowAnswers:
    """Turn saved answers into features and compare each with the marked text of its window."""
    index_of = {contract.title: i for i, contract in enumerate(data.contracts)}
    latest = {(row["title"], int(row["window"]), row["clause"]): row for row in rows}
    if any("first" not in row for row in latest.values()):
        raise ValueError("the answers have no token probabilities; answer through a server")
    questions, windows, spans, features = [], [], [], []
    raw, quoted, invalid, right, judged = [], [], [], [], []
    for (title, number, clause), row in latest.items():
        contract = data.contracts[index_of[title]]
        window = Window(title, number, int(row["start"]), int(row["end"]))
        text = window.text(contract)
        quotes = parse_answer(row["answer"])
        found = [locate(quote, text) for quote in quotes or []]
        inside = [span for span in found if span is not None]
        marked = contract.clauses[clause]
        counts = count_question(inside, spans_inside(marked, window), data.scoring.min_overlap)
        broken = quotes is None or len(inside) < len(found)
        questions.append((title, clause))
        windows.append((window.start, window.end))
        spans.append([(window.start + start, window.start + end) for start, end in inside])
        quoted.append(bool(quotes))
        invalid.append(broken)
        right.append(bool(counts[RIGHT]) and not broken)
        judged.append(not is_cut(marked, window))
        features.append(answer_features(row, bool(quotes)))
        raw.append(math.exp(float(row["mean_logprob"])) if quotes else none_probability(row))
    contracts = np.array([index_of[title] for title, _ in questions])
    return WindowAnswers(
        questions,
        windows,
        spans,
        np.array(features),
        np.array(raw),
        np.array(quoted),
        np.array(invalid),
        np.array(right),
        np.array(judged),
        contracts,
        np.asarray(data.groups)[contracts],
    )


# ============= Model =============


@dataclass(frozen=True)
class ConfidenceModel:
    """Logistic model over ``FEATURES``; the first weight is the intercept."""

    center: tuple[float, ...]
    scale: tuple[float, ...]
    weights: tuple[float, ...]

    @classmethod
    def constant(cls, value: float) -> "ConfidenceModel":
        """Return a model that gives every valid answer the same confidence."""
        size = len(FEATURES)
        return cls((0.0,) * size, (1.0,) * size, (_logit(value), *(0.0,) * size))

    def confidence(self, answers: WindowAnswers) -> np.ndarray:
        """Return the probability that each answer is right; zero for visibly wrong ones."""
        return np.where(answers.invalid, 0.0, self.probability(answers.features))

    def probability(self, features: np.ndarray) -> np.ndarray:
        """Return the model's probability for rows of features."""
        scaled = (features - np.array(self.center)) / np.array(self.scale)
        return _sigmoid(self.weights[0] + scaled @ np.array(self.weights[1:]))

    def to_dict(self) -> dict[str, Any]:
        """Return the model as JSON values."""
        return {
            "features": list(FEATURES),
            "center": list(self.center),
            "scale": list(self.scale),
            "weights": list(self.weights),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ConfidenceModel":
        """Read a saved model, or raise ``ValueError`` when it uses other features."""
        if list(data["features"]) != list(FEATURES):
            raise ValueError("the saved confidence model uses other features than this code")
        return cls(tuple(data["center"]), tuple(data["scale"]), tuple(data["weights"]))


@dataclass(frozen=True)
class AbstainRule:
    """
    Turns a quote into "none" when the model is less sure of it than the threshold.

    The rule belongs to one model file. It decides about a single answer as
    ``abstain.abstain_report`` decides about all of them.
    """

    confidence: ConfidenceModel
    threshold: float

    def keeps(self, row: Mapping[str, Any], broken: bool) -> bool:
        """
        Return whether an answer with a quote stays.

        Parameters
        ----------
        row : mapping
            The answer with its ``token_statistics``.
        broken : bool
            Whether one of its quotes is not in the window.
        """
        features = np.array([answer_features(row, quoted=True)])
        chance = 0.0 if broken else float(self.confidence.probability(features)[0])
        return chance >= self.threshold

    def to_dict(self) -> dict[str, Any]:
        """Return the rule as JSON values."""
        return {"threshold": self.threshold, "confidence": self.confidence.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AbstainRule":
        """Read a saved rule, or raise ``ValueError`` when it uses other features."""
        return cls(ConfidenceModel.from_dict(data["confidence"]), float(data["threshold"]))


def _sigmoid(values: np.ndarray) -> np.ndarray:
    # below one, so that a threshold of one hands off everything
    return np.minimum(1.0 / (1.0 + np.exp(-np.clip(values, -500, 500))), 1.0 - 1e-12)


def fit_logistic(features: np.ndarray, right: np.ndarray) -> ConfidenceModel:
    """
    Fit a logistic model of the chance that ``right`` is 1.

    Newton steps on the logistic loss, shortened until the loss falls. A small ridge penalty keeps
    the weights finite when a feature separates the two kinds.
    """
    center, scale = features.mean(axis=0), features.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    design = np.column_stack([np.ones(len(right)), (features - center) / scale])
    penalty = np.diag([0.0, *[RIDGE] * features.shape[1]])
    # start at the share of right answers, one smoothed so that it is never 0 or 1
    weights = np.zeros(design.shape[1])
    weights[0] = _logit((right.sum() + 0.5) / (len(right) + 1.0))

    def loss(values: np.ndarray) -> float:
        score = design @ values
        return float((np.logaddexp(0, score) - right * score).sum() + values @ penalty @ values / 2)

    for _ in range(NEWTON_STEPS):
        chance = _sigmoid(design @ weights)
        slope = design.T @ (right - chance) - penalty @ weights
        curve = (design * np.maximum(chance * (1 - chance), 1e-12)[:, None]).T @ design + penalty
        step = np.linalg.solve(curve, slope)
        # a full step can overshoot when almost every answer is right
        while loss(weights + step) > loss(weights) and np.abs(step).max() >= NEWTON_TOLERANCE:
            step = step / 2
        weights = weights + step
        if np.abs(step).max() < NEWTON_TOLERANCE:
            break
    return ConfidenceModel(tuple(center.tolist()), tuple(scale.tolist()), tuple(weights.tolist()))


def fit_confidence(answers: WindowAnswers, keep: np.ndarray) -> ConfidenceModel:
    """Fit the model on the kept answers that can be judged and are not visibly wrong."""
    use = keep & answers.judged & ~answers.invalid
    if not use.any():
        raise ValueError("no answers to fit the confidence on")
    return fit_logistic(answers.features[use], answers.right[use].astype(float))


# ============= Rotation =============


def folds_of(groups: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return a fold per entry; entries of one company share a fold."""
    names, index = np.unique(groups, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(names))
    return np.asarray((order % count)[index])


def cross_fit(answers: WindowAnswers, folds: int, seed: int) -> np.ndarray:
    """Return for every answer the confidence from a model fitted without its company."""
    fold = folds_of(answers.groups, folds, seed)
    confidence = np.zeros(len(fold))
    for index in np.unique(fold):
        model = fit_confidence(answers, fold != index)
        confidence = np.where(fold == index, model.confidence(answers), confidence)
    return confidence


# ============= Calibration =============


def calibration_error(confidence: np.ndarray, right: np.ndarray, bins: int) -> dict[str, Any]:
    """Compare confidence with the share of right answers in bins of equal size."""
    order = np.argsort(confidence, kind="stable")
    rows = [
        {
            "count": len(part),
            "confidence": float(confidence[part].mean()),
            "right": float(right[part].mean()),
        }
        for part in np.array_split(order, bins)
        if len(part)
    ]
    total = sum(row["count"] for row in rows)
    error = sum(row["count"] * abs(row["confidence"] - row["right"]) for row in rows)
    return {"count": total, "error": error / total if total else None, "bins": rows}


def calibration(answers: WindowAnswers, confidence: np.ndarray, bins: int) -> dict[str, Any]:
    """Return the calibration of all answers, of "none", and of quotes, where a judgment exists."""
    use = answers.judged & ~answers.invalid
    parts = {"all": use, "none": use & ~answers.quoted, "quotes": use & answers.quoted}
    return {
        name: calibration_error(confidence[part], answers.right[part].astype(float), bins)
        for name, part in parts.items()
    }
