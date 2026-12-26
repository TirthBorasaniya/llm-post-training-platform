"""The micro-batch of GRPO changes the speed and not the result, on a tiny CPU model."""

import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llmplatform.smoke.contracts import GRPO_OVERRIDES, GRPO_STEPS, SmallData, prepare
from llmplatform.train import micro_batch, stages
from llmplatform.train.config import StagePaths, TrainConfig, load_train_config
from llmplatform.train.micro_batch import (
    Trial,
    _length_reward,
    compare,
    difference,
    find_micro_batch,
    find_on_this_gpu,
    read_record,
    recorded_config,
)
from llmplatform.train.stages import run_stage

pytestmark = pytest.mark.slow

SMALL = ["optim.per_device_train_batch_size=2", "optim.gradient_accumulation_steps=8"]
LARGE = ["optim.per_device_train_batch_size=16", "optim.gradient_accumulation_steps=1"]
# larger steps than in training, so that rounding is small next to the change of the weights
FAST = "optim.learning_rate=1e-3"
KEY = {"gpu": "Test GPU"}


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> SmallData:
    return prepare(tmp_path_factory.mktemp("micro-batch"))


def stage(root: Path, data: SmallData, name: str, *changes: str) -> tuple[TrainConfig, StagePaths]:
    config = load_train_config(
        root / "configs/train/contracts_grpo.yaml",
        [*GRPO_OVERRIDES, FAST, "grpo.probe.enforce=false", *changes],
    )
    output = data.root / "checkpoints" / name
    return config, StagePaths(str(data.base), None, data.root / config.data.file, output)


@pytest.fixture(scope="module")
def trial(root: Path, data: SmallData) -> Trial:
    """Trial with gradient checkpointing, as in the committed config."""
    return Trial(*stage(root, data, "trial", *SMALL, "optim.gradient_checkpointing=true"), True)


def weights(folder: Path) -> Any:
    import torch
    from safetensors.torch import load_file

    return torch.cat([value.flatten() for _, value in sorted(load_file(folder).items())])


def test_every_micro_batch_gives_the_same_gradient(trial: Trial) -> None:
    lengths = {len(answer) for answer in trial.answers}
    assert max(lengths) == 24 and len(lengths) > 5
    reference, _ = trial.gradient(2)
    assert float(reference.norm()) > 0
    for size in (4, 8, 16):
        assert difference(reference, trial.gradient(size)[0]) < 1e-5


def test_the_largest_micro_batch_that_fits_is_chosen(trial: Trial) -> None:
    tried = []

    def measure(size: int) -> float:
        tried.append(size)
        return 3.0 + 2.0 * size

    record = find_micro_batch(trial, KEY, 20.0, measure)
    # 16 completions would need 35 GiB, which is known before they are tried
    assert record["micro_batch"] == 8 and tried == [2, 4, 8]
    assert record["same_update"] and record["size_difference"] < 1e-5
    assert record["configured"] == 2 and record["peak_gib"] == {"2": 7.0, "4": 11.0, "8": 19.0}


def test_a_micro_batch_that_changes_the_update_is_not_used(
    trial: Trial, monkeypatch: pytest.MonkeyPatch
) -> None:
    """This loss divides by the tokens of the micro-batch, so its answers count differently."""
    monkeypatch.setattr(trial.trainer, "loss_type", "bnpo")
    record = find_micro_batch(trial, KEY, 100.0, lambda size: float(size))
    assert record["same_update"] is False and record["size_difference"] > 0.3
    assert record["micro_batch"] == 2


def test_training_ends_with_the_same_weights(
    root: Path, data: SmallData, monkeypatch: pytest.MonkeyPatch
) -> None:
    # an untrained model earns nothing from the real reward, and then nothing would change
    monkeypatch.setattr(stages, "make_reward", lambda *_: _length_reward)
    ends = {}
    for name, changes in (("small", SMALL), ("large", LARGE)):
        config, paths = stage(root, data, name, *changes)
        ends[name] = weights(run_stage(config, paths, o_cpu=True) / "adapter_model.safetensors")
    start = weights(data.root / "checkpoints/small/checkpoint-2/adapter_model.safetensors")
    change = float((ends["small"] - start).norm())
    assert change > 0
    assert float((ends["small"] - ends["large"]).norm()) < 1e-3 * change

    # a run can continue on a GPU with room for another micro-batch
    resumed = data.root / "checkpoints/resumed"
    resumed.mkdir()
    shutil.copytree(data.root / "checkpoints/small/checkpoint-4", resumed / "checkpoint-4")
    config, paths = stage(root, data, "resumed", *LARGE)
    end = weights(run_stage(config, paths, o_cpu=True) / "adapter_model.safetensors")
    assert sorted(path.name for path in resumed.glob("checkpoint-*")) == [
        "checkpoint-4",
        f"checkpoint-{GRPO_STEPS}",
    ]
    assert float((ends["small"] - end).norm()) < 1e-3 * change


def test_comparison_reports_the_noise_of_the_order(trial: Trial) -> None:
    result = compare(trial, 2, 16)
    assert result["order_difference"] < 1e-5 and result["size_difference"] < 1e-5
    assert result["seconds"] > 0 and result["configured_seconds"] > 0


# ============= On a GPU =============


@pytest.fixture()
def gpu(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A GPU of 80 GiB on which a micro-batch of n takes 3 + 2n GiB; the trial runs on the CPU."""
    import torch

    state = SimpleNamespace(name="A100", size=0, limit=100, trials=0)

    class CpuTrial(Trial):
        def __init__(self, config: TrainConfig, paths: StagePaths) -> None:
            state.trials += 1
            super().__init__(config, paths, True)

        def run(self, size: int, steps: int | None = None, seed: int = 0) -> float:
            if size > state.limit:
                raise torch.cuda.OutOfMemoryError("out of memory")
            state.size = size
            return super().run(size, steps, seed)

    monkeypatch.setattr(micro_batch, "Trial", CpuTrial)
    for name, value in {
        "get_device_name": lambda _: state.name,
        "get_device_properties": lambda _: SimpleNamespace(total_memory=80 << 30),
        "max_memory_allocated": lambda: (3 + 2 * state.size) << 30,
        "empty_cache": lambda: None,
        "reset_peak_memory_stats": lambda: None,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    return state


def test_a_gpu_job_uses_what_its_trial_found(
    root: Path, data: SmallData, gpu: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, paths = stage(root, data, "gpu", *SMALL, "grpo.use_vllm=true")
    record = find_on_this_gpu(config, paths)
    assert record["micro_batch"] == 16 and record["same_update"]
    # 80 percent of what the engine leaves, less the optimizer state
    assert 41.5 < record["budget_gib"] < 0.8 * 0.65 * 80
    assert read_record(paths.output_dir) == record
    # a chained job of the same run does not measure again
    assert find_on_this_gpu(config, paths) == record and gpu.trials == 1

    with monkeypatch.context() as patch:
        patch.setattr("torch.cuda.is_available", lambda: True)
        optim = recorded_config(config, paths).optim
        assert (optim.per_device_train_batch_size, optim.gradient_accumulation_steps) == (16, 1)
        gpu.name = "H200"
        assert recorded_config(config, paths) == config
    assert find_on_this_gpu(config, paths)["gpu"] == "H200" and gpu.trials == 2


def test_running_out_of_memory_ends_the_search(
    root: Path, data: SmallData, gpu: SimpleNamespace
) -> None:
    gpu.limit = 4
    config, paths = stage(root, data, "small-gpu", *SMALL)
    record = find_on_this_gpu(config, paths)
    assert record["micro_batch"] == 4 and list(record["peak_gib"]) == ["2", "4"]
