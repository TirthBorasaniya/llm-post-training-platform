"""Contract extraction trains, stops a collapse, answers, and scores on a tiny CPU model."""

import json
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


def test_grpo_trains_and_reports_both_kinds_of_case(data: SmallData, sft: Path) -> None:
    merged = train_stage(data, "contracts_grpo", sft, GRPO_OVERRIDES)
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
    assert evaluate(data, merged, "grpo")["overall"]["questions"] == 40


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
