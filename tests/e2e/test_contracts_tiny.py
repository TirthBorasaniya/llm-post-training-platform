"""Contract extraction trains, stops a collapse, answers, and scores on a tiny CPU model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from llmplatform.common.io import read_jsonl
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.guard import PROBE_FILENAME
from llmplatform.smoke.contracts import (
    GRPO_OVERRIDES,
    GRPO_STEPS,
    SFT_OVERRIDES,
    SHARED_OVERRIDES,
    SmallData,
    evaluate,
    prepare,
    score_small,
    train_stage,
)
from llmplatform.train.step_profile import PROFILE_FILENAME
from tests.e2e import engine_stub

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> SmallData:
    return prepare(tmp_path_factory.mktemp("contracts"))


@pytest.fixture(scope="module")
def sft(data: SmallData) -> Path:
    return train_stage(data, "contracts_sft", data.base, SFT_OVERRIDES)


def losses(output: Path) -> list[float]:
    state = max(output.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[1]))
    history = json.loads((state / "trainer_state.json").read_text())["log_history"]
    return [row["loss"] for row in history if "loss" in row]


def test_sft_learns_the_answer_format(data: SmallData, sft: Path) -> None:
    curve = losses(data.root / "checkpoints/contracts_sft")
    assert curve[-1] < curve[0] / 2
    report = evaluate(data, sft, "sft")
    assert report["answers"]["malformed"] == 0
    assert report["answers"]["answers"] == sum(map(len, data.windows.values())) * 2
    reference = score_small(data, always_none(data.validation))["overall"]
    assert report["overall"]["questions"] == reference["questions"] == 40
    assert report["overall"]["absent_share"] == reference["absent_share"]
    assert reference["f1"]["value"] == 0.0 and reference["absent_accuracy"]["value"] == 1.0


def test_shared_window_format_trains(data: SmallData) -> None:
    merged = train_stage(
        data,
        "contracts_sft",
        data.base,
        [*SFT_OVERRIDES, *SHARED_OVERRIDES, "optim.max_steps=30"],
        "shared",
    )
    assert (merged / "model.safetensors").is_file()


@pytest.fixture(scope="module")
def grpo(data: SmallData, sft: Path) -> Path:
    return train_stage(data, "contracts_grpo", sft, GRPO_OVERRIDES)


def test_grpo_trains_and_reports_both_kinds_of_case(data: SmallData, grpo: Path) -> None:
    output = data.root / "checkpoints/contracts_grpo"
    assert [row["step"] for row in read_jsonl(output / PROBE_FILENAME)] == [
        0,
        *range(2, GRPO_STEPS + 1, 2),
    ]
    state = json.loads((output / f"checkpoint-{GRPO_STEPS}/trainer_state.json").read_text())
    logged = set().union(*state["log_history"])
    for kind in ("present", "absent"):
        for name in ("reward", "answered_none", "equal_rewards"):
            assert f"extraction/{kind}_{name}" in logged
    ledger = json.loads((output / "ledger.json").read_text())
    assert len(ledger["segments"]) == 1
    assert evaluate(data, grpo, "grpo")["overall"]["questions"] == 40


def test_a_collapse_to_none_is_stopped(data: SmallData, sft: Path) -> None:
    """
    With no reward for present clauses the model learns to answer none, and nothing ships.

    The stop rule itself is tested exactly in the unit tests. This run shows that it works on a
    real collapse, which needs a starting model that finds some clauses.
    """
    if evaluate(data, sft, "sft")["overall"]["present_recall"]["value"] == 0:
        pytest.skip("the tiny model did not learn to quote on this machine")
    overrides = [
        *GRPO_OVERRIDES,
        "grpo.present_weight=0.0",
        "optim.learning_rate=5e-3",
        "optim.max_steps=60",
    ]
    with pytest.raises(RuntimeError, match="use the starting model"):
        train_stage(data, "contracts_grpo", sft, overrides, "collapse")
    history = read_jsonl(data.root / "checkpoints/collapse" / PROBE_FILENAME)
    assert history[0]["present_recall"] > 0
    assert history[-1]["present_answered_none"] > history[0]["present_answered_none"]
    assert history[-1]["step"] < 60


def test_grpo_refuses_the_model_before_sft(data: SmallData) -> None:
    """The untrained model finds no clause, so the run ends before its first step."""
    overrides = [*GRPO_OVERRIDES, "grpo.probe.min_start_recall=0.2"]
    with pytest.raises(RuntimeError, match="start from a model with more SFT"):
        train_stage(data, "contracts_grpo", data.base, overrides, "from-base")
    output = data.root / "checkpoints/from-base"
    (check,) = read_jsonl(output / PROBE_FILENAME)
    assert check["step"] == 0 and check["present_recall"] < 0.2
    assert not list(output.glob("checkpoint-*")) and not (output / "adapter").exists()


# ============= vLLM =============

RUN_STAGE = """
import sys
from pathlib import Path
from llmplatform.train.config import StagePaths, load_train_config
from llmplatform.train.stages import run_stage

config, start, data, output, *overrides = sys.argv[1:]
paths = StagePaths(start, None, Path(data), Path(output))
run_stage(load_train_config(config, overrides), paths, o_cpu=True)
"""


@pytest.fixture(scope="module")
def engine_run(
    data: SmallData, sft: Path, root: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[dict]]:
    """GRPO through the trainer's own vLLM code; returns the run and the calls of the engine."""
    folder = tmp_path_factory.mktemp("engine")
    engine_stub.install(folder)
    output, log = data.root / "checkpoints/engine", folder / "calls.jsonl"
    command = [sys.executable, "-c", RUN_STAGE, str(root / "configs/train/contracts_grpo.yaml")]
    command += [str(sft), str(data.root / "contracts/contracts_grpo.jsonl"), str(output)]
    # a high learning rate, so that a model one step behind gives other answers
    changes = ["grpo.use_vllm=true", "grpo.probe.compare_windows=20", "optim.learning_rate=1e-2"]
    changes += ["grpo.probe.enforce=false"]
    environment = {
        **os.environ,
        "PYTHONPATH": f"{folder}:{root / 'src'}",
        "ENGINE_STUB_LOG": str(log),
    }
    done = subprocess.run(
        [*command, *GRPO_OVERRIDES, *changes], env=environment, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr[-3000:]
    return output, read_jsonl(log)


def test_probe_answers_come_from_the_engine_with_the_weights_of_the_step(
    engine_run: tuple[Path, list[dict]],
) -> None:
    output, calls = engine_run
    checks = read_jsonl(output / PROBE_FILENAME)
    assert [check["step"] for check in checks] == [0, *range(2, GRPO_STEPS + 1, 2)]
    assert {check["generator"] for check in checks} == {"vllm"}
    assert all(check["seconds"] > 0 for check in checks)
    # training moved the answers, and the engine moved with it
    assert checks[0]["absent_accuracy"] != checks[-1]["absent_accuracy"]
    comparison = checks[-1]["comparison"]
    assert comparison["windows"] == 20 and comparison["same_answers"] == 1.0
    assert comparison["engine"] == comparison["trainer"]
    assert not any("comparison" in check for check in checks[:-1])


def test_the_engine_gets_every_weight_once_per_step(
    engine_run: tuple[Path, list[dict]],
) -> None:
    _, calls = engine_run
    syncs = [call for call in calls if call["kind"] == "sync"]
    # before the first step and after each one, although checks and samples both need them
    assert len(syncs) == GRPO_STEPS + 1 and all(call["complete"] for call in syncs)
    generations = [call for call in calls if call["kind"] == "generate"]
    greedy = [call for call in generations if call["temperature"] == 0.0]
    assert len(greedy) == 4 and len(generations) == 4 + GRPO_STEPS
    # Qwen 2.5 ships a repetition penalty, which works against quoting
    assert all(call["repetition_penalty"] == 1.0 for call in generations)
    assert {(call["prompts"], call["max_tokens"]) for call in greedy} == {(20, 24)}


@pytest.mark.parametrize("name", ["engine", "contracts_grpo"])
def test_every_step_is_split_into_its_parts(
    data: SmallData, grpo: Path, engine_run: tuple[Path, list[dict]], name: str
) -> None:
    rows = read_jsonl(data.root / "checkpoints" / name / PROFILE_FILENAME)
    assert [row["step"] for row in rows] == list(range(1, GRPO_STEPS + 1))
    expected = {"batching", "generation", "rewards", "forward", "backward", "optimizer"}
    if name == "engine":
        # the trainer scores the samples of an engine again; a probe at an even step has sent
        # the weights that the next step needs
        expected |= {"scoring"}
        assert ["sending weights" in row["parts"] for row in rows] == [False, True] * 3
    for row in rows:
        assert set(row["parts"]) - {"sending weights"} == expected
        assert all(value >= 0 for value in row["parts"].values())
        assert 0.5 * row["seconds"] < sum(row["parts"].values()) <= row["seconds"]
