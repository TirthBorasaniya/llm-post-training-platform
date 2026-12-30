"""Score the checkpoints of a training run and compare runs by the cost of the same quality."""

import statistics
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from llmplatform.common.checkpoints import CHECKPOINT_PATTERN, STATE_FILENAME
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, read_jsonl, write_json
from llmplatform.contracts.adapters import ADAPTER_WEIGHTS
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.predict import Answerer, collect, run_predictions
from llmplatform.contracts.scoring import score

# ============= Constants =============

# files the training callbacks write; importing them would need the training packages
STEP_METRICS_FILENAME = "step_metrics.jsonl"
LEDGER_FILENAME = "ledger.json"
SECONDS_PER_HOUR = 3600.0
BATCH_SIZE = 512
SOURCE_SUFFIX = ".source.json"
# as the predict command writes it
TIMING_SUFFIX = ".timing.json"
# epochs of a checkpoint are rounded by the trainer
EPOCH_TOLERANCE = 0.01


# ============= Checkpoints =============


@dataclass(frozen=True)
class Checkpoint:
    """One complete checkpoint of a run."""

    step: int
    epoch: float
    path: Path


def checkpoints_of(run: Path) -> list[Checkpoint]:
    """Return the complete checkpoints of a run in step order."""
    found = []
    for path in run.glob("checkpoint-*"):
        match = CHECKPOINT_PATTERN.match(path.name)
        # the trainer writes the state last
        if match and (path / STATE_FILENAME).is_file() and (path / ADAPTER_WEIGHTS).is_file():
            epoch = float(read_json(path / STATE_FILENAME)["epoch"])
            found.append(Checkpoint(int(match.group(1)), epoch, path))
    if not found:
        raise FileNotFoundError(f"{run} has no complete checkpoint")
    return sorted(found, key=lambda item: item.step)


# ============= Training cost =============


@dataclass(frozen=True)
class StepCost:
    """GPU hours and tokens a run had used when it finished a step."""

    gpu_hours: float
    tokens: int


def step_costs(run: Path) -> dict[int, StepCost]:
    """
    Return the training cost up to every step, as if the run had not been interrupted.

    Steps that were repeated after a stop count once. Every job has its own clock, so the time of
    its first step is unknown and the median step time is used. A job that continues exactly after
    the last step leaves no gap in the numbering; the ledger tells how many such pauses there are,
    and they are the longest steps.
    """
    rows = read_jsonl(run / STEP_METRICS_FILENAME)
    seconds: list[float | None] = [None]
    for before, row in pairwise(rows):
        elapsed = float(row["time_s"]) - float(before["time_s"])
        follows = int(row["step"]) == int(before["step"]) + 1 and elapsed > 0
        seconds.append(elapsed if follows else None)
    jobs = len(read_json(run / LEDGER_FILENAME)["segments"])
    known = sorted((value, i) for i, value in enumerate(seconds) if value is not None)
    hidden = max(0, jobs - (len(seconds) - len(known)))
    for _, index in known[len(known) - hidden :]:
        seconds[index] = None
    measured = [value for value in seconds if value is not None]
    typical = statistics.median(measured) if measured else 0.0
    by_step = {
        int(row["step"]): (
            (typical if value is None else value) * int(row["world_size"]),
            int(row["tokens_seen"]),
        )
        for row, value in zip(rows, seconds, strict=True)
    }
    total = 0.0
    costs = {}
    for step in sorted(by_step):
        total += by_step[step][0]
        costs[step] = StepCost(total / SECONDS_PER_HOUR, by_step[step][1])
    return costs


# ============= Scoring =============


def check_answers(output: Path, adapter: Path) -> str:
    """
    Return the checksum of the adapter that gave the saved answers in ``output``.

    Raises ``RuntimeError`` when the file holds answers of other weights, such as those of an
    earlier run with the same name.
    """
    checksum = sha256_file(adapter / ADAPTER_WEIGHTS)
    record = output.with_suffix(SOURCE_SUFFIX)
    known = read_json(record)["adapter_sha256"] if record.is_file() else None
    if known != checksum:
        raise RuntimeError(f"{output} has answers of another adapter; move it away first")
    return checksum


def tie_answers(output: Path, adapter: Path) -> str:
    """Record which adapter gives the answers in ``output``, unless it already holds others'."""
    if output.is_file():
        return check_answers(output, adapter)
    checksum = sha256_file(adapter / ADAPTER_WEIGHTS)
    write_json(output.with_suffix(SOURCE_SUFFIX), {"adapter_sha256": checksum})
    return checksum


def answer_checkpoints(
    run: Path,
    adapters: Mapping[str, Path],
    data: EvaluationSet,
    folder: Path,
    answerer_of: Callable[[str], Answerer],
) -> Iterator[tuple[Checkpoint, Path, str]]:
    """
    Answer every question of a split with every checkpoint of a run, in step order.

    Parameters
    ----------
    run : Path
        Training output with ``checkpoint-<step>`` directories.
    adapters : mapping
        The adapter that is served for each checkpoint, by checkpoint name.
    data : EvaluationSet
        The whole split.
    folder : Path
        Directory for one answer file per checkpoint. Answers that are already there are kept, so
        a stopped job continues.
    answerer_of : callable
        Returns the answerer for a checkpoint name.

    Yields
    ------
    answered : tuple
        The checkpoint, the file with its answers, and the checksum of the served adapter.
    """
    for checkpoint in checkpoints_of(run):
        name = checkpoint.path.name
        output = folder / f"{name}.jsonl"
        checksum = tie_answers(output, adapters[name])
        answerer = answerer_of(name)
        started = time.monotonic()
        count = run_predictions(
            data.contracts, data.windows, data.questions, answerer, output, BATCH_SIZE
        )
        if count:
            timing = {"new_answers": count, "seconds": time.monotonic() - started}
            write_json(output.with_suffix(TIMING_SUFFIX), timing)
        yield checkpoint, output, checksum


def score_checkpoints(
    run: Path,
    adapters: Mapping[str, Path],
    data: EvaluationSet,
    folder: Path,
    answerer_of: Callable[[str], Answerer],
) -> list[dict[str, Any]]:
    """
    Answer a split with every checkpoint of a run and score the answers.

    The parameters are those of ``answer_checkpoints``. The scorer refuses a part of a split.

    Returns
    -------
    points : list of dict
        Step, epoch, training cost, answer quality, and scores of every checkpoint.
    """
    costs = step_costs(run)
    points = []
    for checkpoint, output, checksum in answer_checkpoints(
        run, adapters, data, folder, answerer_of
    ):
        predictions, quality = collect(data.contracts, read_jsonl(output))
        report = score(data.contracts, predictions, data.info, data.scoring)
        cost = costs[checkpoint.step]
        points.append(
            {
                "step": checkpoint.step,
                "epoch": checkpoint.epoch,
                "gpu_hours": cost.gpu_hours,
                "tokens": cost.tokens,
                "answers": quality,
                "adapter_sha256": checksum,
                "predictions_sha256": sha256_file(output),
                "overall": report["overall"],
            }
        )
    return points


# ============= Comparison =============


def f1_of(point: Mapping[str, Any]) -> float:
    """Return the F1 of a scored checkpoint; undefined counts as zero."""
    return float(point["overall"]["f1"]["value"] or 0.0)


def first_reaching(points: Sequence[Mapping[str, Any]], level: float) -> Mapping[str, Any] | None:
    """Return the first checkpoint with at least this F1."""
    return next((item for item in points if f1_of(item) >= level), None)


def compare_runs(
    curves: Mapping[str, Sequence[Mapping[str, Any]]], reference: str, epochs: float
) -> dict[str, Any]:
    """
    Compare runs by the training cost of reaching the reference run's quality after some epochs.

    The cost is that of the first checkpoint at the target, so it is an upper bound whose
    resolution is the distance between checkpoints.
    """
    target = next(
        (
            f1_of(item)
            for item in curves.get(reference, ())
            if item["epoch"] >= epochs * (1 - EPOCH_TOLERANCE)
        ),
        None,
    )
    runs = {}
    for name, points in curves.items():
        reached = None if target is None else first_reaching(points, target)
        best = max(points, key=f1_of)
        runs[name] = {
            "points": list(points),
            "best_step": best["step"],
            "gpu_hours_to_target": reached["gpu_hours"] if reached else None,
            "tokens_to_target": reached["tokens"] if reached else None,
        }
    return {
        "reference_run": reference,
        "reference_epochs": epochs,
        "target_f1": target,
        "runs": runs,
    }
