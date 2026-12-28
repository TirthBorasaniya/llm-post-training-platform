"""Compare base models of several sizes after the same training, on the validation contracts."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.io import read_jsonl
from llmplatform.common.paths import repo_root
from llmplatform.contracts.abstain import Comparison
from llmplatform.contracts.checkpoints import SECONDS_PER_HOUR, STEP_METRICS_FILENAME, step_costs
from llmplatform.contracts.scoring import rates

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/sizes.yaml"


# ============= Config =============


class SizeModel(BaseModel):
    """A base model and its SFT run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    model: str
    run: str


class SizesConfig(ConfigModel):
    """Contents of ``configs/contracts/sizes.yaml``."""

    reference: SizeModel
    candidates: list[SizeModel]
    extra_seeds: list[int]
    min_lead: float
    tie: float

    def runs(self, item: SizeModel) -> list[str]:
        """Return the names of a model's runs, the one with the default seed first."""
        return [item.run, *(f"{item.run}_s{seed}" for seed in self.extra_seeds)]


def load_sizes_config(path: str | Path | None = None) -> SizesConfig:
    """Load the settings of the comparison."""
    return load_config(path or repo_root() / CONFIG_RELPATH, SizesConfig)


# ============= Comparison =============


def lead(
    parts: Sequence[Comparison],
    reference: Sequence[Comparison],
    weights: np.ndarray,
    confidence: float,
) -> dict[str, float]:
    """
    Return the difference in F1 with thresholds between two models, with an interval.

    Each side is the mean over its seeds. Every resample draws the same companies for both.
    """

    def difference(draw: np.ndarray) -> np.ndarray:
        sides = [
            np.mean([rates(draw @ part.after)["f1"] for part in side], axis=0)
            for side in (parts, reference)
        ]
        return np.asarray(sides[0] - sides[1])

    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(difference(weights), [tail, 100.0 - tail])
    value = float(difference(np.ones(len(parts[0].after))))
    return {"value": value, "low": float(low), "high": float(high)}


def training_cost(run: Path) -> dict[str, float]:
    """Return the GPU hours, speed, and peak memory of a finished training run."""
    last = max(step_costs(run).items())[1]
    memory = [float(row["peak_mem_gib"]) for row in read_jsonl(run / STEP_METRICS_FILENAME)]
    return {
        "gpu_hours": last.gpu_hours,
        "tokens_per_second": last.tokens / (last.gpu_hours * SECONDS_PER_HOUR),
        "peak_memory_gib": max(memory),
    }


def next_step(settings: SizesConfig, found: Mapping[str, Mapping[str, Any]]) -> str:
    """
    Return which run comes next by the rule that was fixed before the scores.

    Parameters
    ----------
    settings : SizesConfig
        The models and the two limits of the rule.
    found : mapping
        By label, the ``runs`` that have a score and the ``lead`` over the reference.
    """
    missing = [item.run for item in settings.candidates if item.label not in found]
    if missing:
        return f"not scored yet: {', '.join(missing)}"
    leads = {item.label: found[item.label]["lead"]["value"] for item in settings.candidates}
    best = max(leads.values())
    if best < settings.min_lead:
        return (
            f"no further seeds: the best candidate is {100 * best:+.1f} points from "
            f"{settings.reference.label}, and {100 * settings.min_lead:.0f} are needed"
        )
    # candidates are listed from small to large, and each has to pass the first limit by itself
    enough = max(settings.min_lead, best - settings.tie)
    chosen = next(item for item in settings.candidates if leads[item.label] >= enough)
    runs = [run for run in settings.runs(chosen) if run not in found[chosen.label]["runs"]]
    if runs:
        return f"train {chosen.label} with the further seeds: {', '.join(runs)}"
    return f"complete: {chosen.label} has all seeds"
