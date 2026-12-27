"""Typed model of ``configs/contracts/cuad.yaml``."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.paths import repo_root

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/cuad.yaml"


# ============= Models =============


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceSection(_Section):
    """Pinned download of the dataset."""

    dataset: str
    license: str
    url: str
    sha256: str
    contracts_file: str
    test_file: str


class SplitSection(_Section):
    """How the committed split was drawn."""

    file: str
    seed: int
    validation_contracts: int
    near_duplicate: float


class ContractType(_Section):
    """A reporting group and the pattern that selects it."""

    name: str
    pattern: str


class WindowSection(_Section):
    """Window length and overlap in tokens."""

    tokens: int
    overlap: int

    @model_validator(mode="after")
    def _check(self) -> "WindowSection":
        if not 0 <= self.overlap < self.tokens:
            raise ValueError("overlap must be at least 0 and below the window length")
        return self


class ExampleLimits(_Section):
    """Longest training example in tokens for each format."""

    single: int
    shared: int


class TrainingSection(_Section):
    """Sampling of training examples. It never applies to evaluation."""

    seed: int
    absent_per_present: float
    hard_absent_share: float
    questions_per_window: int
    max_example_tokens: ExampleLimits
    grpo_prompts: int
    grpo_present_share: float
    grpo_real_present_share: float
    max_answer_tokens: int
    probe_present: int
    probe_absent: int
    probe_real_absent: int


class ScoringSection(_Section):
    """Matching rule, slices, and intervals."""

    min_overlap: float
    rare_below: int
    length_groups: int
    resamples: int
    confidence: float
    seed: int


class ContractsConfig(ConfigModel):
    """Contents of ``configs/contracts/cuad.yaml``."""

    source: SourceSection
    split: SplitSection
    contract_types: list[ContractType]
    windows: WindowSection
    training: TrainingSection
    scoring: ScoringSection


def load_contracts_config(path: str | Path | None = None) -> ContractsConfig:
    """Load the contract extraction config."""
    return load_config(path or repo_root() / CONFIG_RELPATH, ContractsConfig)
