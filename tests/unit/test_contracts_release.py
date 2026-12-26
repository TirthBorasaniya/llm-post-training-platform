"""Tests for checkpoint scoring, the release gate, hand-off, and releases, without a model."""

import json
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.io import write_json, write_jsonl
from llmplatform.contracts import checkpoints
from llmplatform.contracts.adapters import lineage, root_model, server_options
from llmplatform.contracts.checkpoints import (
    checkpoints_of,
    compare_runs,
    first_reaching,
    step_costs,
)

pytestmark = pytest.mark.unit


# ============= Checkpoints =============


def write_adapter(folder: Path, base: str, rank: int = 32) -> Path:
    """Write the files that identify a LoRA adapter, without weights."""
    write_json(
        folder / "adapter_config.json",
        {"base_model_name_or_path": base, "r": rank, "lora_alpha": 2 * rank},
    )
    (folder / "adapter_model.safetensors").write_bytes(b"")
    return folder


def write_run(run: Path, base: str, steps: list[int], steps_per_epoch: int = 100) -> Path:
    """Write a training output with one checkpoint per listed step."""
    for step in steps:
        folder = write_adapter(run / f"checkpoint-{step}", base)
        write_json(folder / "trainer_state.json", {"epoch": step / steps_per_epoch})
    write_adapter(run / "adapter", base)
    return run


def test_only_complete_checkpoints_are_scored_in_step_order(tmp_path: Path) -> None:
    run = write_run(tmp_path / "sft", "org/base", [1000, 250, 500])
    write_adapter(run / "checkpoint-750", "org/base")  # stopped before the state was written
    found = checkpoints_of(run)
    assert [(item.step, item.epoch) for item in found] == [(250, 2.5), (500, 5.0), (1000, 10.0)]
    with pytest.raises(FileNotFoundError, match="no complete checkpoint"):
        checkpoints_of(tmp_path / "missing")


def test_file_names_are_those_of_the_training_code() -> None:
    from llmplatform.contracts import adapters
    from llmplatform.distill import accounting
    from llmplatform.train import callbacks, stages

    assert adapters.ADAPTER_DIRNAME == stages.ADAPTER_DIRNAME
    assert callbacks.STEP_METRICS_FILENAME == checkpoints.STEP_METRICS_FILENAME
    assert accounting.LEDGER_FILENAME == checkpoints.LEDGER_FILENAME


def test_an_adapter_knows_every_adapter_below_it(tmp_path: Path) -> None:
    sft = write_run(tmp_path / "sft", "org/base", [10])
    (sft / "merged").mkdir()
    grpo = write_run(tmp_path / "grpo", str(sft / "merged"), [5])
    assert lineage(sft / "checkpoint-10") == [sft / "checkpoint-10"]
    chain = lineage(grpo / "checkpoint-5")
    assert chain == [sft / "adapter", grpo / "checkpoint-5"]
    assert root_model(chain) == "org/base"
    # a merged model whose own adapter is gone cannot be traced to the served base model
    orphan = write_run(tmp_path / "orphan", str(tmp_path / "gone/merged"), [5])
    with pytest.raises(FileNotFoundError, match="adapter"):
        lineage(orphan / "checkpoint-5")


def test_one_server_gets_every_adapter_under_its_name(tmp_path: Path) -> None:
    small = write_adapter(tmp_path / "a", "org/base", rank=32)
    stacked = write_adapter(tmp_path / "b", "org/base", rank=48)
    options = server_options("/hub/base", {"checkpoint-1": small, "checkpoint-2": stacked})
    assert options[:2] == ["--model", "/hub/base"]
    flags = [item.removeprefix("--server-arg=") for item in options[2:]]
    # the server accepts only certain ranks, so the largest one is rounded up
    assert flags[flags.index("--max-lora-rank") + 1] == "64"
    start = flags.index("--lora-modules") + 1
    assert flags[start:] == [f"checkpoint-1={small}", f"checkpoint-2={stacked}"]


def write_steps(run: Path, segments: list[list[tuple[int, float]]]) -> Path:
    """Write step times of several jobs, each with its own clock, and the ledger of the jobs."""
    rows = [
        {"step": step, "time_s": time, "tokens_seen": 100 * step, "world_size": 1}
        for segment in segments
        for step, time in segment
    ]
    write_jsonl(run / "step_metrics.jsonl", rows)
    ledger = [{"id": str(i), "start": 0.0, "last": 1.0, "gpus": 1} for i in range(len(segments))]
    write_json(run / "ledger.json", {"segments": ledger})
    return run


def test_training_time_counts_each_step_once_across_jobs(tmp_path: Path) -> None:
    whole = write_steps(tmp_path / "whole", [[(s, 10.0 * s) for s in range(1, 41)]])
    costs = step_costs(whole)
    assert costs[40].gpu_hours == pytest.approx(400 / 3600) and costs[40].tokens == 4000
    # stopped after step 25, continued from the checkpoint at 20 on a machine with another clock
    first = [(s, 10.0 * s) for s in range(1, 26)]
    again = write_steps(tmp_path / "again", [first, [(s, 10.0 * s) for s in range(21, 41)]])
    assert step_costs(again)[40].gpu_hours == pytest.approx(400 / 3600)
    # stopped right after a checkpoint: only the ledger shows that the long step is a pause
    waited = [(s, 10.0 * s + 5000.0) for s in range(26, 41)]
    pause = write_steps(tmp_path / "pause", [first, waited])
    assert step_costs(pause)[40].gpu_hours == pytest.approx(400 / 3600)


def point(step: int, epoch: float, f1: float, hours: float) -> dict[str, Any]:
    return {
        "step": step,
        "epoch": epoch,
        "gpu_hours": hours,
        "tokens": step * 10,
        "overall": {"f1": {"value": f1, "low": f1 - 0.05, "high": f1 + 0.05}},
    }


def test_runs_are_compared_by_the_cost_of_the_same_quality() -> None:
    curves = {
        "single": [point(250, 0.5, 0.40, 1.0), point(500, 1.0, 0.50, 2.0), point(1000, 2, 0.55, 4)],
        "shared": [point(50, 0.5, 0.45, 0.2), point(100, 1.0, 0.52, 0.4), point(200, 2, 0.51, 0.8)],
        "weak": [point(50, 1.0, 0.30, 0.2)],
    }
    assert first_reaching(curves["single"], 0.5) == curves["single"][1]
    assert first_reaching(curves["weak"], 0.5) is None
    report = compare_runs(curves, "single", 1.0)
    assert report["target_f1"] == 0.50
    assert report["runs"]["single"]["gpu_hours_to_target"] == 2.0
    assert report["runs"]["shared"]["gpu_hours_to_target"] == 0.4
    assert report["runs"]["shared"]["tokens_to_target"] == 1000
    assert report["runs"]["shared"]["best_step"] == 100
    assert report["runs"]["weak"]["gpu_hours_to_target"] is None
    # without the reference run there is no target, and the curves are still reported
    alone = compare_runs({"weak": curves["weak"]}, "single", 1.0)
    assert alone["target_f1"] is None and alone["runs"]["weak"]["gpu_hours_to_target"] is None
    json.dumps(report, allow_nan=False)
