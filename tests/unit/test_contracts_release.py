"""Tests for checkpoint scoring, the release gate, hand-off, and releases, without a model."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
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
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.gate import chance_of_drop, gate_text, run_gate, swap_draws
from llmplatform.contracts.release_config import load_release_config
from llmplatform.contracts.scoring import EXTRA, FOUND, MISSED, ContractInfo, score
from llmplatform.contracts.source import Contract

pytestmark = pytest.mark.unit

SPAN = (0, 20)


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


# ============= Release gate =============

Spans = dict[tuple[str, str], list[tuple[int, int]]]


def split_of(
    contracts: int,
    present: dict[str, int],
    kind: Callable[[int], str] = lambda i: "supply",
    group: Callable[[int], int] = lambda i: i,
) -> EvaluationSet:
    """Return contracts in which clause ``name`` is present in the first ``present[name]``."""
    items = [
        Contract(
            f"C{i}",
            "x" * (1000 + i),
            {name: (SPAN,) if i < n else () for name, n in present.items()},
        )
        for i in range(contracts)
    ]
    info = {item.title: ContractInfo(group(i), kind(i)) for i, item in enumerate(items)}
    return EvaluationSet(items, {}, {}, info, load_contracts_config().scoring)


def perfect(data: EvaluationSet) -> Spans:
    return {
        (c.title, name): list(spans) for c in data.contracts for name, spans in c.clauses.items()
    }


def without(answers: Spans, clause: str, contracts: range) -> Spans:
    """Return the answers with "none" for one clause in the given contracts."""
    return answers | {(f"C{i}", clause): [] for i in contracts}


def gate(data: EvaluationSet, released: Spans, candidate: Spans) -> dict[str, Any]:
    report = run_gate(data, released, candidate, load_release_config().gate)
    json.dumps(report, allow_nan=False)
    return report


CLAUSES = {"Law": 80, "Term": 80, "Fees": 80, "Audit": 60, "Escrow": 8}


def test_an_equal_model_passes_with_nothing_to_accept() -> None:
    data = split_of(82, CLAUSES)
    answers = without(perfect(data), "Law", range(10))
    report = gate(data, answers, answers)
    assert (report["verdict"], report["blocks"], report["to_accept"]) == ("pass", [], [])
    assert report["overall"]["f1"]["difference"] == {"value": 0.0, "low": 0.0, "high": 0.0}
    assert not report["better"]


def test_the_scores_are_those_of_the_scorer() -> None:
    data = split_of(82, CLAUSES, kind=lambda i: "supply" if i % 2 else "license")
    released, candidate = perfect(data), without(perfect(data), "Audit", range(25))
    report = gate(data, released, candidate)
    expected = score(data.contracts, candidate, data.info, data.scoring)
    for rate, values in report["overall"].items():
        assert values["candidate"] == pytest.approx(expected["overall"][rate]["value"])
    slices = {(item["kind"], item["name"]): item for item in report["slices"]}
    for kind in ("clause", "type", "length"):
        for name, part in expected[f"by_{kind}"].items():
            assert slices[kind, name]["candidate"] == pytest.approx(part["f1"]["value"])
            assert slices[kind, name]["present"] == part["present"]


def test_a_loss_over_the_margin_blocks_on_the_overall_rates() -> None:
    data = split_of(82, CLAUSES)
    worse = perfect(data)
    for clause in ("Law", "Term", "Fees"):
        worse = without(worse, clause, range(8))
    report = gate(data, perfect(data), worse)
    assert report["verdict"] == "block"
    assert {"overall f1", "overall present_recall"} <= set(report["blocks"])
    assert "overall absent_accuracy" not in report["blocks"]
    # the other direction is an improvement
    better = gate(data, worse, perfect(data))
    assert better["verdict"] == "pass" and better["better"]


def test_the_margin_leaves_room_for_the_noise_of_the_split() -> None:
    """Three more misses in 308 present cases may be a loss of over 2 points, but not of over 3."""
    data = split_of(82, CLAUSES)
    slightly_worse = without(perfect(data), "Law", range(3))
    report = gate(data, perfect(data), slightly_worse)
    assert -0.03 < report["overall"]["present_recall"]["difference"]["low"] < -0.02
    assert report["verdict"] == "pass"
    worse = perfect(data)
    for clause in ("Law", "Term", "Fees"):
        worse = without(worse, clause, range(3))
    report = gate(data, perfect(data), worse)
    assert "overall present_recall" in report["blocks"]


def test_quoting_absent_clauses_blocks_on_absent_accuracy() -> None:
    data = split_of(82, CLAUSES | {"Rare A": 0, "Rare B": 0})
    noisy = perfect(data) | {(f"C{i}", "Rare A"): [SPAN] for i in range(30)}
    assert "overall absent_accuracy" in gate(data, perfect(data), noisy)["blocks"]


def test_one_clause_that_collapses_blocks_although_the_average_rises() -> None:
    data = split_of(82, CLAUSES)
    released = perfect(data)
    for clause in ("Law", "Term", "Fees"):
        released = without(released, clause, range(30))
    report = gate(data, released, without(perfect(data), "Audit", range(30)))
    assert report["better"] and report["overall"]["f1"]["difference"]["low"] > 0
    assert report["verdict"] == "block" and report["blocks"] == ["clause Audit"]
    text = gate_text(report)
    assert "blocks: clause Audit: 1.000 to 0.667, 60 present" in text
    assert text.endswith("verdict: block")


def released_with_gaps(data: EvaluationSet, clauses: tuple[str, ...], missed: range) -> Spans:
    """Return a released version that misses clauses which every candidate finds."""
    answers = perfect(data)
    for clause in clauses:
        answers = without(answers, clause, missed)
    return answers


def test_one_contract_type_that_collapses_blocks() -> None:
    data = split_of(82, CLAUSES, kind=lambda i: "supply" if i % 4 == 0 else "license")
    released = released_with_gaps(data, ("Law", "Term", "Fees"), range(1, 82, 4))
    candidate = perfect(data)
    for offset, clause in enumerate(("Law", "Term", "Fees", "Audit")):
        candidate = without(candidate, clause, range(4 * (offset % 2), 60, 8))
    report = gate(data, released, candidate)
    assert report["blocks"] == ["type supply"]


def test_small_or_uncertain_drops_are_listed_and_do_not_block() -> None:
    data = split_of(82, CLAUSES)
    released = released_with_gaps(data, ("Law", "Term"), range(20))
    report = gate(data, released, without(perfect(data), "Escrow", range(4)))
    # 8 present cases are too few to test; a person decides
    assert report["verdict"] == "pass"
    assert set(report["to_accept"]) == {"clause Escrow", "clause rare clauses, pooled (1)"}
    # the clause changes in both directions, so its drop can be chance
    released = without(released, "Audit", range(10))
    report = gate(data, released, without(perfect(data), "Audit", range(10, 25)))
    assert report["verdict"] == "pass" and report["to_accept"] == ["clause Audit"]


def test_a_small_clause_that_fails_entirely_is_left_to_a_person() -> None:
    """The drop is certain, but too few cases stand behind it to decide without a look."""
    data = split_of(82, CLAUSES | {"Escrow": 15})
    released = released_with_gaps(data, ("Law", "Term"), range(20))
    report = gate(data, released, without(perfect(data), "Escrow", range(15)))
    assert report["verdict"] == "pass" and "clause Escrow" in report["to_accept"]


def test_a_drop_in_one_company_is_not_certain() -> None:
    """Contracts of one company fail together, so they count as one observation."""

    def audit(group: Callable[[int], int]) -> tuple[list[str], list[str]]:
        data = split_of(82, CLAUSES, group=group)
        released = released_with_gaps(data, ("Law", "Term", "Fees"), range(0, 82, 3))
        report = gate(data, released, without(perfect(data), "Audit", range(40, 55)))
        return report["blocks"], report["to_accept"]

    assert audit(lambda i: i) == (["clause Audit"], [])
    assert audit(lambda i: 40 if 40 <= i < 55 else i) == ([], ["clause Audit"])


def test_equal_versions_rarely_show_a_certain_drop() -> None:
    """The test keeps its error rate on slices of 20 cases, where a bootstrap does not."""
    rng = np.random.default_rng(0)
    swaps = swap_draws(range(82), 2000, 0)
    present = np.arange(82) < 20
    hits = 0
    for _ in range(400):
        pair = []
        for _ in range(2):
            right = rng.random(82) < np.where(present, 0.65, 0.94)
            counts = np.zeros((82, 7), dtype=int)
            counts[:, FOUND] = present & right
            counts[:, MISSED] = present & ~right
            counts[:, EXTRA] = ~right
            pair.append(counts)
        hits += chance_of_drop(pair, "f1", swaps) < 0.05
    assert 0.02 < hits / 400 < 0.08


def test_the_gate_refuses_partial_answers() -> None:
    data = split_of(82, CLAUSES)
    partial = {key: spans for key, spans in perfect(data).items() if key[0] != "C3"}
    with pytest.raises(ValueError, match="5 missing"):
        gate(data, perfect(data), partial)
