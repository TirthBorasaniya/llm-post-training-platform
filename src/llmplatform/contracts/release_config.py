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


class ReleaseConfig(ConfigModel):
    """Contents of ``configs/contracts/release.yaml``."""

    checkpoints: CheckpointsSection


def load_release_config(path: str | Path | None = None) -> ReleaseConfig:
    """Load the settings that lead from a trained run to a served release."""
    return load_config(path or repo_root() / CONFIG_RELPATH, ReleaseConfig)
