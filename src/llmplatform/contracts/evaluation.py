"""A split in the form that answering, scoring, and the release steps share."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from llmplatform.contracts.config import ScoringSection
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import Window


@dataclass(frozen=True)
class EvaluationSet:
    """The contracts of a split with their windows, questions, and slice labels."""

    contracts: Sequence[Contract]
    windows: Mapping[str, list[Window]]
    questions: Mapping[str, str]
    info: Mapping[str, ContractInfo]
    scoring: ScoringSection
