"""Baselines that need no language model: always "none", and a word-count sentence ranker."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from llmplatform.common.hashing import sha256_text
from llmplatform.contracts.config import ScoringSection
from llmplatform.contracts.scoring import EXTRA, FOUND, count_question
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import merge_spans

# ============= Constants =============

SENTENCE_PATTERN = re.compile(r"[^\n.;]+(?:[.;](?!\s)[^\n.;]*)*[.;]?")
WORD_PATTERN = re.compile(r"[a-z0-9]+")
MIN_SENTENCE_CHARS = 8
N_FEATURES = 1 << 17
SMOOTHING = 1.0

Predictions = dict[tuple[str, str], list[Span]]


# ============= Always none =============


def always_none(contracts: Sequence[Contract]) -> Predictions:
    """Answer "none" to every question."""
    return {(item.title, clause): [] for item in contracts for clause in item.clauses}


# ============= Sentences =============


def split_sentences(text: str) -> list[Span]:
    """Return the character ranges of sentences, ending at line breaks, periods, and semicolons."""
    spans = []
    for match in SENTENCE_PATTERN.finditer(text):
        start, end = match.span()
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end - start >= MIN_SENTENCE_CHARS:
            spans.append((start, end))
    return spans


def covering_sentences(sentences: Sequence[Span], marked: Sequence[Span]) -> list[int]:
    """Return the positions of the sentences that share text with a marked span."""
    return [
        index
        for index, (start, end) in enumerate(sentences)
        if any(start < other_end and end > other_start for other_start, other_end in marked)
    ]


class FeatureHasher:
    """Maps a sentence to the hashed ids of its words and word pairs."""

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def _id(self, feature: str) -> int:
        value = self._ids.get(feature)
        if value is None:
            value = self._ids[feature] = int(sha256_text(feature)[:8], 16) % N_FEATURES
        return value

    def __call__(self, text: str) -> list[int]:
        words = WORD_PATTERN.findall(text.lower())
        pairs = [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]
        return sorted({self._id(feature) for feature in [*words, *pairs]})


# ============= Ranker =============


@dataclass(frozen=True)
class _Prepared:
    """Sentences of one contract with their features, flattened for fast scoring."""

    spans: list[Span]
    flat: np.ndarray
    starts: np.ndarray


@dataclass
class _Counts:
    """Sentence counts per word: near each clause and everywhere."""

    inside: np.ndarray
    everywhere: np.ndarray
    near: np.ndarray
    sentences: int

    def __add__(self, other: "_Counts") -> "_Counts":
        return _Counts(
            self.inside + other.inside,
            self.everywhere + other.everywhere,
            self.near + other.near,
            self.sentences + other.sentences,
        )


def word_weights(counts: _Counts) -> np.ndarray:
    """
    Return the log ratio of each word's rate near a clause to its overall rate.

    Rates are shrunk toward the overall rate. A word never seen near a clause then gets a weight at
    or below zero, however few examples the clause has.
    """
    overall = (counts.everywhere + SMOOTHING) / (counts.sentences + 2 * SMOOTHING)
    rate = (counts.inside + SMOOTHING * overall) / (counts.near[:, None] + SMOOTHING)
    return np.log(rate / overall).astype(np.float32)


class SentenceRanker:
    """
    Picks the sentence whose words are most typical of a clause.

    A word's weight is the log of how much more often it appears in sentences that cover a marked
    span than in all sentences. A threshold per clause decides between that sentence and "none".
    Both are fitted on training contracts only.
    """

    def __init__(self, settings: ScoringSection) -> None:
        self.settings = settings
        self.clauses: list[str] = []
        self.weights = np.zeros((0, N_FEATURES), dtype=np.float32)
        self.thresholds = np.zeros(0)
        self.seen = np.zeros(N_FEATURES, dtype=bool)
        # the half of every contract that was fitted on, and the weights and words of the other one
        self._half_of: dict[str, int] = {}
        self._other_half: list[tuple[np.ndarray, np.ndarray]] = []
        self._hasher = FeatureHasher()

    def _prepare(self, contract: Contract) -> _Prepared:
        spans = split_sentences(contract.text)
        features = [self._hasher(contract.text[start:end]) or [0] for start, end in spans]
        sizes = np.array([len(item) for item in features], dtype=np.int64)
        flat = np.array([value for item in features for value in item], dtype=np.int64)
        return _Prepared(spans, flat, np.concatenate([[0], np.cumsum(sizes)[:-1]]))

    def _best(self, prepared: _Prepared, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the best sentence index and its score for every clause."""
        sizes = np.diff(np.append(prepared.starts, prepared.flat.size))
        sums = np.add.reduceat(weights[:, prepared.flat], prepared.starts, axis=1)
        scores = sums / np.sqrt(sizes)
        index = scores.argmax(axis=1)
        return index, scores[np.arange(len(self.clauses)), index]

    def _count(self, contracts: Sequence[Contract], prepared: Sequence[_Prepared]) -> _Counts:
        """Count in how many sentences each word occurs, overall and near each clause."""
        counts = _Counts(
            np.zeros((len(self.clauses), N_FEATURES), dtype=np.float32),
            np.zeros(N_FEATURES, dtype=np.float32),
            np.zeros(len(self.clauses)),
            0,
        )
        for contract, item in zip(contracts, prepared, strict=True):
            np.add.at(counts.everywhere, item.flat, 1.0)
            counts.sentences += len(item.spans)
            ends = np.append(item.starts[1:], item.flat.size)
            for row, clause in enumerate(self.clauses):
                for index in covering_sentences(item.spans, contract.clauses[clause]):
                    counts.inside[row, item.flat[item.starts[index] : ends[index]]] += 1.0
                    counts.near[row] += 1
        return counts

    def fit(self, contracts: Sequence[Contract]) -> "SentenceRanker":
        """
        Count words on training contracts and choose the thresholds.

        A contract's own words would inflate its score, so each half is scored for the thresholds
        with the counts of the other half. The final weights use both.
        """
        self.clauses = sorted(contracts[0].clauses)
        prepared = [self._prepare(contract) for contract in contracts]
        halves = [self._count(contracts[k::2], prepared[k::2]) for k in (0, 1)]
        other = [word_weights(halves[1]), word_weights(halves[0])]
        best = [self._best(item, other[index % 2]) for index, item in enumerate(prepared)]
        self._choose_thresholds(contracts, prepared, best)
        counts = halves[0] + halves[1]
        self.weights, self.seen = word_weights(counts), counts.everywhere > 0
        self._half_of = {contract.title: index % 2 for index, contract in enumerate(contracts)}
        self._other_half = [
            (weights, half.everywhere > 0)
            for weights, half in zip(other, reversed(halves), strict=True)
        ]
        return self

    def _choose_thresholds(
        self,
        contracts: Sequence[Contract],
        prepared: Sequence[_Prepared],
        best: Sequence[tuple[np.ndarray, np.ndarray]],
    ) -> None:
        """Set, per clause, the score from which quoting the best sentence gives the best F1."""
        self.thresholds = np.full(len(self.clauses), np.inf)
        for row, clause in enumerate(self.clauses):
            order = sorted(range(len(contracts)), key=lambda i: -float(best[i][1][row]))
            marked = sum(len(merge_spans(item.clauses[clause])) for item in contracts)
            found = quoted = 0
            top = 0.0
            for i in order:
                counts = count_question(
                    [prepared[i].spans[int(best[i][0][row])]],
                    contracts[i].clauses[clause],
                    self.settings.min_overlap,
                )
                found += counts[FOUND]
                quoted += counts[FOUND] + counts[EXTRA]
                value = 2 * found / (quoted + marked) if quoted + marked else 0.0
                if value > top:
                    top, self.thresholds[row] = value, float(best[i][1][row])

    def match(self, text: str, clause: str, title: str | None = None) -> float:
        """
        Return how typical the words of a text are of a clause type.

        Words that no training contract has, such as names, say nothing about a clause and are left
        out. A text without a known word scores zero. ``title`` names the contract of the text. When
        it was fitted on, its own passages are in the counts, so the other half of the training
        contracts judges it, as for the thresholds.
        """
        weights, seen = self.weights, self.seen
        if title in self._half_of:
            weights, seen = self._other_half[self._half_of[title]]
        features = [feature for feature in self._hasher(text) if seen[feature]]
        if not features:
            return 0.0
        values = weights[self.clauses.index(clause), features]
        return float(values.sum() / np.sqrt(len(features)))

    def predict(self, contracts: Sequence[Contract], o_always_quote: bool = False) -> Predictions:
        """
        Answer every question with the best sentence or "none".

        ``o_always_quote`` ignores the threshold, which shows the other extreme: never "none".
        """
        result: Predictions = {}
        for contract in contracts:
            item = self._prepare(contract)
            index, value = self._best(item, self.weights)
            for row, clause in enumerate(self.clauses):
                quote = o_always_quote or value[row] >= self.thresholds[row]
                result[(contract.title, clause)] = [item.spans[int(index[row])]] if quote else []
        return result
