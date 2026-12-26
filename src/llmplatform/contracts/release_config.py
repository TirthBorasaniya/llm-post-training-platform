"""Typed model of ``configs/contracts/release.yaml``."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.paths import repo_root

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/release.yaml"


# ============= Models =============


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CheckpointsSection(_Section):
    """The quality level at which the training cost of runs is compared."""

    reference_run: str
    reference_epochs: float


class GateSection(_Section):
    """When a candidate may not replace the released version."""

    overall_margin: float
    slice_drop: float
    slice_error_rate: float
    resamples: int
    seed: int


class HandoffSection(_Section):
    """How the confidence is fitted and the hand-off threshold is chosen."""

    folds: int
    bins: int
    grid_points: int
    report_shares: list[float]
    f1_tolerance: float
    random_draws: int
    request_tokens: float
    seed: int


class LoadSection(_Section):
    """Load levels and the latency limit of the load test."""

    concurrent_contracts: list[int]
    requests_per_contract: int
    switch_contracts: int
    p95_limit_seconds: float


class ReleaseConfig(ConfigModel):
    """Contents of ``configs/contracts/release.yaml``."""

    checkpoints: CheckpointsSection
    gate: GateSection
    handoff: HandoffSection
    load: LoadSection


def load_release_config(path: str | Path | None = None) -> ReleaseConfig:
    """Load the settings that lead from a trained run to a served release."""
    return load_config(path or repo_root() / CONFIG_RELPATH, ReleaseConfig)
