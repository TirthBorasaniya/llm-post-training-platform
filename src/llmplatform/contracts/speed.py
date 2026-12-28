"""Speeds measured by the check job and the projected time of the full runs."""

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llmplatform.common.checkpoints import STATE_FILENAME, latest_checkpoint
from llmplatform.common.io import read_json
from llmplatform.common.paths import repo_root
from llmplatform.contracts.guard import guard_report
from llmplatform.train.config import TrainConfig, load_train_config
from llmplatform.train.micro_batch import read_record
from llmplatform.train.scaling import DISCARD_STEPS, compute_point, read_step_metrics
from llmplatform.train.step_profile import read_profile

# ============= Constants =============

# run name -> (training config, training file)
RUNS = {
    "contracts_sft": ("contracts_sft", "contracts_sft.jsonl"),
    "contracts_sft_shared": ("contracts_sft", "contracts_sft_shared.jsonl"),
    "contracts_grpo": ("contracts_grpo", "contracts_grpo.jsonl"),
}
# the run that other base models repeat for the comparison of sizes
SFT_RUN = "contracts_sft"
SECONDS_PER_HOUR = 3600.0
LENGTH_KEY = "completions/mean_length"
# a full run is given this much more time than its projection
TIME_MARGIN = 1.25
LARGEST_MEMORY_SHARE = 0.9
# rounding changes some answers; below this share vLLM has other weights than the trainer
SMALLEST_AGREEMENT = 0.5
# GRPO runs planned per SFT format, and the total above which the plan has to change
GRPO_SEEDS = 3
LARGEST_TOTAL_HOURS = 40.0
# other base models: seeds after the first one, the total above which the comparison has to change,
# and the share of answers without a readable list that points to a wrong format of the prompts
MORE_SEEDS = 2
LARGEST_SIZES_HOURS = 25.0
LARGEST_MALFORMED_SHARE = 0.5


# ============= Projection =============


def optimizer_steps(config: TrainConfig, rows: int, gpus: int) -> int:
    """Return the optimizer steps of a full run; GRPO batches count completions, not rows."""
    optim = config.optim
    batch = optim.per_device_train_batch_size * optim.gradient_accumulation_steps * gpus
    samples = rows * (config.grpo.num_generations if config.grpo is not None else 1)
    return math.ceil(math.ceil(samples / batch) * optim.num_train_epochs)


def read_log(output: Path) -> list[dict[str, Any]]:
    """Return the values the trainer logged up to the newest checkpoint."""
    checkpoint = latest_checkpoint(output)
    if checkpoint is None:
        raise ValueError(f"{output} has no checkpoint")
    return list(read_json(checkpoint / STATE_FILENAME)["log_history"])


def answer_tokens(output: Path) -> float | None:
    """Return the mean length of the answers sampled by a GRPO run, which its speed depends on."""
    lengths = [row[LENGTH_KEY] for row in read_log(output) if LENGTH_KEY in row]
    return sum(lengths) / len(lengths) if lengths else None


def training_health(output: Path) -> dict[str, Any]:
    """
    Return the first and last logged loss and whether all values were finite.

    The trainer replaces a loss that is not a number in its log, so the gradient norm is read too.
    """
    history = read_log(output)
    losses = [float(row["loss"]) for row in history if "loss" in row]
    norms = [float(row["grad_norm"]) for row in history if row.get("grad_norm") is not None]
    finite = bool(losses) and all(map(math.isfinite, [*losses, *norms]))
    return {
        "first_loss": losses[0] if finite else None,
        "last_loss": losses[-1] if finite else None,
        "finite": finite,
    }


def speed_report(
    folders: Mapping[str, Path], manifest: Mapping[str, Any], timing: Mapping[str, float], gpus: int
) -> dict[str, Any]:
    """
    Return the measured speed, peak memory, and projected hours of every run.

    ``folders`` holds the output of runs in ``RUNS``. ``seconds_per_step`` includes one GRPO probe
    per 50 steps, the rate of a full run.
    """
    runs = {}
    for name, folder in folders.items():
        stage, file = RUNS[name]
        rows = read_step_metrics(folder / "step_metrics.jsonl")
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
            **training_health(folder),
        }
        if config.grpo is not None:
            runs[name]["guard"] = guard_report(folder, config.grpo.probe)
            runs[name]["micro_batch"] = read_record(folder)
            runs[name]["step_seconds"] = read_profile(folder, DISCARD_STEPS)
            runs[name]["answer_tokens"] = answer_tokens(folder)
    return {
        "gpus": gpus,
        "training": runs,
        "answers_per_second": timing["new_answers"] / timing["seconds"],
    }


# ============= Plan =============


def limit_hours(time_limit: str) -> float:
    """Return a scheduler time limit, HH:MM:SS or D-HH:MM:SS, in hours."""
    days, _, clock = time_limit.rpartition("-")
    hours, minutes, seconds = map(int, clock.split(":"))
    return int(days or 0) * 24 + hours + minutes / 60 + seconds / SECONDS_PER_HOUR


def micro_batch_note(record: Mapping[str, Any] | None) -> str:
    """Describe the trial that chose the micro-batch."""
    if record is None:
        return "no micro-batch trial finished, so the configured size was used"
    chosen, sizes = record["micro_batch"], record["peak_gib"]
    text = f"micro-batch {chosen}, peak {sizes[str(chosen)]:.1f} of {record['budget_gib']:.1f} GiB"
    if "seconds" not in record:
        return text
    tried = max(map(int, sizes))
    return (
        f"{text}; size {tried} takes {record['seconds']:.1f} s per step for forward and backward, "
        f"size {record['configured']} {record['configured_seconds']:.1f} s, and the gradient "
        f"differs by {record['size_difference']:.2%} ({record['order_difference']:.2%} from the "
        "order alone)"
    )


def run_plan(
    training: Mapping[str, Mapping[str, Any]], gpu_memory_gb: float | None, time_limit: str
) -> tuple[str, bool]:
    """
    Turn a check result into jobs per run and a verdict.

    Returns
    -------
    text : str
        A line per run with speed, memory, hours, and jobs to chain, then the verdict.
    stop : bool
        Whether something has to be fixed before a full run.
    """
    lines = [f"{'run':22} {'tokens/s':>9} {'peak GiB':>9} {'loss':>16} {'hours':>6}  jobs"]
    notes, reasons = [], []
    for name, run in training.items():
        hours, peak = run["projected_hours"], run["peak_memory_gib_per_gpu"]
        jobs = math.ceil(hours * TIME_MARGIN / limit_hours(time_limit))
        loss = f"{run['first_loss']:.3f} to {run['last_loss']:.3f}" if run["finite"] else "broken"
        lines.append(
            f"{name:22} {run['tokens_per_second']:9.0f} {peak:9.1f} {loss:>16} {hours:6.1f}  {jobs}"
        )
        if not run["finite"]:
            reasons.append(f"{name}: a loss or gradient is not a number")
        elif "grpo" not in name and run["last_loss"] >= run["first_loss"]:
            reasons.append(f"{name}: the loss did not fall")
        if "micro_batch" in run:
            notes.append(f"{name}: {micro_batch_note(run['micro_batch'])}")
        if parts := run.get("step_seconds"):
            largest = sorted(((value, part) for part, value in parts.items()), reverse=True)
            shares = [f"{part} {value:.1f}" for value, part in largest if part != "step"]
            notes.append(f"{name}: a step takes {parts['step']:.1f} s: {', '.join(shares)}")
        if run.get("answer_tokens"):
            notes.append(
                f"{name}: its answers have {run['answer_tokens']:.0f} tokens on average; "
                "a full run with longer ones is slower"
            )
        if guard := run.get("guard"):
            first, last = guard["first"], guard["last"]
            notes.append(
                f"{name}: present recall {first['present_recall']:.3f} to "
                f"{last['present_recall']:.3f}, present answered none "
                f"{first['present_answered_none']:.3f} to {last['present_answered_none']:.3f}, "
                f"absent accuracy {first['absent_accuracy']:.3f} to {last['absent_accuracy']:.3f}"
            )
            if comparison := last.get("comparison"):
                notes.append(
                    f"{name}: a check takes {last['seconds']:.0f} s through vLLM, which answers "
                    f"{comparison['same_answers']:.0%} of {comparison['windows']} windows as the "
                    "training model does"
                )
                if comparison["same_answers"] < SMALLEST_AGREEMENT:
                    reasons.append(f"{name}: vLLM does not answer like the training model")
            if not guard["can_learn"]:
                notes.append(
                    f"{name}: a full run would refuse this start, it needs a recall of "
                    f"{guard['min_start_recall']:.2f}; the check trains SFT for a few steps only"
                )
            elif guard["stopped_at_step"] is not None:
                reasons.append(
                    f"{name}: the guard would have ended it at step "
                    f"{guard['stopped_at_step']}: {guard['reason']}"
                )
        if gpu_memory_gb and peak > LARGEST_MEMORY_SHARE * gpu_memory_gb:
            reasons.append(f"{name}: {peak:.0f} GiB is too close to the memory of the GPU")
    lines += notes
    if training.keys() == RUNS.keys():
        total = sum(
            run["projected_hours"] * (GRPO_SEEDS if "grpo" in name else 1)
            for name, run in training.items()
        )
        lines.append(f"both SFT formats and {GRPO_SEEDS} GRPO seeds: {total:.1f} GPU hours")
        if total > LARGEST_TOTAL_HOURS:
            reasons.append(f"{total:.0f} GPU hours is over the {LARGEST_TOTAL_HOURS:.0f} planned")
    lines += [f"stop: {reason}" for reason in reasons] or ["go on"]
    return "\n".join(lines), bool(reasons)


def sizes_plan(checks: Mapping[str, Mapping[str, Any]]) -> tuple[str, bool]:
    """
    Judge the checks of other base models together.

    Parameters
    ----------
    checks : mapping
        The metrics of ``speed_report`` by model.

    Returns
    -------
    text : str
        The training hours of all planned runs, and reasons to stop.
    stop : bool
        Whether something has to be decided before the full runs.
    """
    hours = {name: item["training"][SFT_RUN]["projected_hours"] for name, item in checks.items()}
    once = sum(hours.values())
    slowest = max(hours, key=lambda name: hours[name])
    most = once + MORE_SEEDS * hours[slowest]
    lines = [
        f"training: {once:.1f} GPU hours for one seed of each, "
        f"{most:.1f} with {MORE_SEEDS} more seeds of {slowest}"
    ]
    reasons = [
        f"{name}: {item['answers_malformed']:.0%} of its answers are no list, so check the format"
        for name, item in checks.items()
        if item["answers_malformed"] > LARGEST_MALFORMED_SHARE
    ]
    if most > LARGEST_SIZES_HOURS:
        reasons.append(f"{most:.0f} GPU hours is over the {LARGEST_SIZES_HOURS:.0f} planned")
    lines += [f"stop: {reason}" for reason in reasons]
    return "\n".join(lines), bool(reasons)
