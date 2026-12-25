"""Speeds measured by the check job and the projected time of the full runs."""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llmplatform.common.paths import repo_root
from llmplatform.train.config import TrainConfig, load_train_config
from llmplatform.train.scaling import DISCARD_STEPS, compute_point, read_step_metrics

# ============= Constants =============

# run name -> (training config, training file)
RUNS = {
    "contracts_sft": ("contracts_sft", "contracts_sft.jsonl"),
    "contracts_sft_shared": ("contracts_sft", "contracts_sft_shared.jsonl"),
    "contracts_grpo": ("contracts_grpo", "contracts_grpo.jsonl"),
}
SECONDS_PER_HOUR = 3600.0


# ============= Projection =============


def optimizer_steps(config: TrainConfig, rows: int, gpus: int) -> int:
    """Return the optimizer steps of a full run; GRPO batches count completions, not rows."""
    optim = config.optim
    batch = optim.per_device_train_batch_size * optim.gradient_accumulation_steps * gpus
    samples = rows * (config.grpo.num_generations if config.grpo is not None else 1)
    return math.ceil(math.ceil(samples / batch) * optim.num_train_epochs)


def speed_report(
    check_dir: Path, manifest: Mapping[str, Any], timing: Mapping[str, float], gpus: int
) -> dict[str, Any]:
    """
    Return the measured speed, peak memory, and projected hours of every run.

    ``seconds_per_step`` includes one GRPO probe per 50 steps, the rate of a full run.
    """
    runs = {}
    for name, (stage, file) in RUNS.items():
        rows = read_step_metrics(check_dir / name / "step_metrics.jsonl")
        point = compute_point(rows, gpus)
        by_step = {int(row["step"]): float(row["time_s"]) for row in rows}
        seconds = (by_step[max(by_step)] - by_step[DISCARD_STEPS]) / point.steps_measured
        config = load_train_config(repo_root() / f"configs/train/{stage}.yaml")
        steps = optimizer_steps(config, int(manifest["files"][file]["rows"]), gpus)
        runs[name] = {
            "tokens_per_second": point.tokens_per_second_total,
            "seconds_per_step": seconds,
            "peak_memory_gib_per_gpu": point.peak_memory_gib_per_gpu,
            "full_run_steps": steps,
            "projected_hours": steps * seconds / SECONDS_PER_HOUR,
        }
    return {
        "gpus": gpus,
        "training": runs,
        "answers_per_second": timing["new_answers"] / timing["seconds"],
    }
