"""A split in the form that answering, scoring, and the release steps share."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from llmplatform.contracts.config import ScoringSection
from llmplatform.contracts.scoring import ContractInfo, Predictions, count_question
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import Window

# ============= Models =============


@dataclass(frozen=True)
class EvaluationSet:
    """The contracts of a split with their windows, questions, and slice labels."""

    contracts: Sequence[Contract]
    windows: Mapping[str, list[Window]]
    questions: Mapping[str, str]
    info: Mapping[str, ContractInfo]
    scoring: ScoringSection

    @property
    def clauses(self) -> list[str]:
        """Return the clause types in the order that count arrays use."""
        return sorted(self.contracts[0].clauses)

    @property
    def groups(self) -> list[int]:
        """Return the company group of every contract."""
        return [self.info[contract.title].group for contract in self.contracts]


# ============= Counts =============


def question_counts(data: EvaluationSet, predictions: Predictions) -> np.ndarray:
    """
    Compare every answer with the marked spans.

    Returns
    -------
    counts : np.ndarray
        Shape (contracts, clauses, counts of ``scoring``). A partial set raises ``ValueError``, so
        counts are always at the natural rate of absent clauses.
    """
    expected = {(item.title, clause) for item in data.contracts for clause in data.clauses}
    missing = len(expected - predictions.keys())
    if missing:
        raise ValueError(f"predictions must cover every question: {missing} missing")
    return np.array(
        [
            [
                count_question(
                    predictions[item.title, clause], item.clauses[clause], data.scoring.min_overlap
                )
                for clause in data.clauses
            ]
            for item in data.contracts
        ]
    )
