"""Tests for training configs, argument mapping, scaling math, and the step metrics callback."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from llmplatform.common.config import apply_overrides
from llmplatform.common.models import fetch_model, load_models
from llmplatform.contracts.config import load_contracts_config
from llmplatform.train.config import (
    STAGES,
    StagePaths,
    load_train_config,
    require_start_model,
    resolve_stage_paths,
)
from llmplatform.train.scaling import (
    ScalingPoint,
    compute_point,
    read_step_metrics,
    scaling_summary,
)
from llmplatform.train.stages import build_stage_args, tracking_tags

pytestmark = pytest.mark.unit


def config_path(root: Path, stage: str) -> Path:
    return root / "configs" / "train" / f"{stage}.yaml"


# ============= Configs =============


@pytest.mark.parametrize("stage", STAGES)
def test_stage_configs_load(root: Path, stage: str) -> None:
    config = load_train_config(config_path(root, stage))
    assert config.stage == stage
    assert config.quantization.quant_type == "nf4"
    assert config.quantization.double_quant is True
    assert config.lora.target_modules == "all-linear"


def test_preference_stages_share_optimizer_settings(root: Path) -> None:
    dumps = {
        stage: load_train_config(config_path(root, stage)).model_dump(mode="json")
        for stage in ("dpo", "orpo", "simpo")
    }
    for key in (
        "optim",
        "lora",
        "quantization",
        "lengths",
        "checkpointing",
        "model",
        "data",
        "seed",
    ):
        assert dumps["dpo"][key] == dumps["orpo"][key] == dumps["simpo"][key], key


def test_overrides_apply_and_validate(root: Path) -> None:
    config = load_train_config(
        config_path(root, "dpo"), ["optim.max_steps=60", "quantization.enabled=false"]
    )
    assert config.optim.max_steps == 60
    assert config.quantization.enabled is False
    with pytest.raises(KeyError):
        apply_overrides({"a": {"b": 1}}, ["a.c=2"])
    with pytest.raises(ValueError, match="section.key=value"):
        apply_overrides({"a": 1}, ["bad"])
    with pytest.raises(ValueError, match="max_steps"):
        load_train_config(config_path(root, "dpo"), ["optim.max_steps=0"])


def test_grpo_section_belongs_to_the_grpo_stage(root: Path, tmp_path: Path) -> None:
    data = yaml.safe_load(config_path(root, "contracts_grpo").read_text())
    assert load_train_config(config_path(root, "contracts_grpo")).grpo is not None
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({**data, "stage": "sft"}))
    with pytest.raises(ValueError, match="grpo section"):
        load_train_config(bad)
    with pytest.raises(ValueError, match="multiple of save_steps"):
        load_train_config(config_path(root, "contracts_grpo"), ["checkpointing.save_steps=40"])


def test_contract_sft_trains_on_answers_only(root: Path) -> None:
    path = config_path(root, "contracts_sft")
    single = build_stage_args(load_train_config(path), Path("/o"))
    shared = build_stage_args(load_train_config(path, ["data.format=answers"]), Path("/o"))
    assert single["assistant_only_loss"] is False and shared["assistant_only_loss"] is True
    # room for tokenizers that need more tokens for an example than the one it was measured with
    assert single["max_length"] > load_contracts_config().training.max_example_tokens.single


def test_unknown_key_rejected(root: Path, tmp_path: Path) -> None:
    data = yaml.safe_load(config_path(root, "sft").read_text())
    data["lora"]["unexpected"] = 1
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="invalid config"):
        load_train_config(bad)


def test_stage_paths(root: Path) -> None:
    config = load_train_config(config_path(root, "dpo"))
    paths = resolve_stage_paths(config, load_models(), "/ckpt", "/data")
    assert paths.model_path == "/ckpt/sft/merged"
    assert paths.model_revision is None
    assert paths.data_path == Path("/data/preferences.jsonl")
    assert paths.output_dir == Path("/ckpt/dpo")
    sft = resolve_stage_paths(
        load_train_config(config_path(root, "sft")), load_models(), "/c", "/d"
    )
    assert sft.model_path == "Qwen/Qwen2.5-7B-Instruct"
    assert sft.model_revision is not None


# ============= Argument mapping =============


def test_stage_args_map_objectives(root: Path) -> None:
    out = Path("/out")
    sft = build_stage_args(load_train_config(config_path(root, "sft")), out)
    assert sft["packing"] is False and "beta" not in sft
    dpo = build_stage_args(load_train_config(config_path(root, "dpo")), out)
    assert dpo["beta"] == 0.1 and dpo["loss_type"] == ["sigmoid"]
    orpo = build_stage_args(load_train_config(config_path(root, "orpo")), out)
    assert orpo["beta"] == 0.1 and "loss_type" not in orpo
    simpo = build_stage_args(load_train_config(config_path(root, "simpo")), out)
    assert simpo["loss_type"] == "simpo" and simpo["cpo_alpha"] == 0.0
    assert simpo["simpo_gamma"] == 1.0
    for args in (sft, dpo, orpo, simpo):
        assert args["bf16"] is True
        assert args["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
        assert args["include_num_input_tokens_seen"] == "all"
        assert args["report_to"] == ["mlflow"] and args["run_name"] == "out"


def test_cpu_args_disable_gpu_features(root: Path) -> None:
    args = build_stage_args(load_train_config(config_path(root, "sft")), Path("/o"), True, False)
    assert args["bf16"] is False and args["use_cpu"] is True and args["report_to"] == []


def test_tracking_tags_have_hardware_fields() -> None:
    tags = tracking_tags("dpo")
    assert {"stage", "node", "gpu_model", "gpu_count", "driver", "cuda"} <= set(tags)


# ============= Scaling =============


def rows(
    step_seconds: float, tokens_per_step: int, steps: int = 60, mem: float = 10.0
) -> list[dict]:
    return [
        {
            "step": step,
            "time_s": 100.0 + step * step_seconds,
            "tokens_seen": step * tokens_per_step,
            "peak_mem_gib": mem + step * 0.001,
        }
        for step in range(1, steps + 1)
    ]


def test_compute_point_discards_warmup() -> None:
    point = compute_point(rows(2.0, 1000), gpus=2)
    assert point.tokens_per_second_total == pytest.approx(500.0)
    assert point.tokens_per_second_per_gpu == pytest.approx(250.0)
    assert point.steps_measured == 50
    assert point.peak_memory_gib_per_gpu == pytest.approx(10.06)


def test_compute_point_needs_enough_steps() -> None:
    with pytest.raises(ValueError, match="beyond"):
        compute_point(rows(1.0, 10, steps=10), gpus=1)


def test_scaling_efficiency() -> None:
    one = compute_point(rows(2.0, 1000), 1)
    four = compute_point(rows(2.5, 4000), 4)
    summary = scaling_summary([one, four])
    assert summary["points"]["1"]["scaling_efficiency"] == pytest.approx(1.0)
    assert summary["points"]["4"]["scaling_efficiency"] == pytest.approx(0.8)
    assert summary["complete"] is False
    assert summary["missing"] == [2, 8]
    with pytest.raises(ValueError, match="1-GPU"):
        scaling_summary([ScalingPoint(2, 1.0, 0.5, 1.0, 50)])


@pytest.mark.parametrize("start", ["contracts_sft", "contracts_sft_shared"])
def test_grpo_can_start_from_either_example_format(root: Path, tmp_path: Path, start: str) -> None:
    config = load_train_config(config_path(root, "contracts_grpo"), [f"model.init={start}"])
    paths = resolve_stage_paths(config, load_models(), tmp_path, tmp_path)
    assert paths.model_path == str(tmp_path / start / "merged")


def test_a_stage_can_start_from_the_model_of_any_run(root: Path, tmp_path: Path) -> None:
    config = load_train_config(
        config_path(root, "contracts_grpo"), ["model.init=run:check/contracts_sft-2"]
    )
    paths = resolve_stage_paths(config, load_models(), tmp_path, tmp_path)
    assert paths.model_path == str(tmp_path / "check/contracts_sft-2/merged")
    assert paths.model_revision is None


def test_a_missing_or_incomplete_starting_model_is_named(tmp_path: Path) -> None:
    merged = tmp_path / "contracts_sft/merged"
    paths = StagePaths(str(merged), None, tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError, match="contracts_sft/merged is missing"):
        require_start_model(paths)
    merged.mkdir(parents=True)
    (merged / "config.json").touch()  # a merge that was stopped
    with pytest.raises(FileNotFoundError, match="incomplete"):
        require_start_model(paths)
    (merged / "tokenizer.json").touch()
    require_start_model(paths)
    require_start_model(StagePaths("Qwen/Qwen2.5-1.5B-Instruct", "abc", tmp_path, tmp_path))


def test_a_copy_of_the_starting_model_is_read_in_its_place(root: Path, tmp_path: Path) -> None:
    config = load_train_config(config_path(root, "contracts_grpo"))
    copy = tmp_path / "node/merged"
    paths = resolve_stage_paths(config, load_models(), tmp_path, tmp_path, model_copy=str(copy))
    # adapters name the lasting model, which nobody reads and which may be on a slow disk
    assert paths.model_path == str(tmp_path / "contracts_sft/merged")
    assert paths.model_source == str(copy)
    with pytest.raises(FileNotFoundError, match="node/merged is missing"):
        require_start_model(paths)
    copy.mkdir(parents=True)
    (copy / "tokenizer.json").touch()
    require_start_model(paths)
    assert resolve_stage_paths(config, load_models(), tmp_path, tmp_path).model_source == (
        paths.model_path
    )


def test_hub_models_are_fetched_at_the_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def download(name: str, revision: str) -> str:
        calls.append((name, revision))
        return "/cache/model"

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    models = load_models()
    assert fetch_model(models, "student_base", tmp_path) == "/cache/model"
    assert calls == [("Qwen/Qwen2.5-1.5B-Instruct", models.models["base_1_5b"].revision)]
    # a trained model is a directory already
    assert fetch_model(models, "contracts_sft", tmp_path) == str(tmp_path / "contracts_sft/merged")
    assert len(calls) == 1


def test_read_step_metrics_keeps_last_duplicate(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(r) for r in [{"step": 2, "x": 1}, {"step": 1, "x": 0}, {"step": 2, "x": 9}]
        )
    )
    result = read_step_metrics(path)
    assert [r["step"] for r in result] == [1, 2]
    assert result[1]["x"] == 9


def test_step_metrics_callback_writes_rows(tmp_path: Path) -> None:
    from llmplatform.train.callbacks import StepMetricsCallback

    callback = StepMetricsCallback(tmp_path)
    args = SimpleNamespace(process_index=0, world_size=1)
    state = SimpleNamespace(global_step=3, num_input_tokens_seen=123)
    callback.on_train_begin(args, state, None)
    callback.on_step_end(args, state, None)
    row = json.loads((tmp_path / "step_metrics.jsonl").read_text().splitlines()[0])
    assert row["step"] == 3 and row["tokens_seen"] == 123 and row["world_size"] == 1


def test_a_merge_that_stopped_halfway_is_done_again(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llmplatform.train import cli, merge

    merged = tmp_path / "merged"
    calls = []

    def write_model(*args: object) -> None:
        calls.append(args)
        merged.mkdir()  # fails when the part of a model is still there
        (merged / "tokenizer.json").touch()

    monkeypatch.setattr(merge, "merge_adapter", write_model)
    command = ["merge", "--config", str(root / "configs/train/contracts_sft.yaml")]
    command += ["--output-dir", str(tmp_path)]
    merged.mkdir()
    (merged / "config.json").touch()
    assert cli.main(command) == 0 and len(calls) == 1
    assert cli.main(command) == 0 and len(calls) == 1


def test_a_model_can_be_merged_outside_of_its_run(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llmplatform.train import cli, merge

    calls = []
    monkeypatch.setattr(merge, "merge_adapter", lambda *args: calls.append(args))
    run, node = tmp_path / "run", tmp_path / "node/merged"
    command = ["merge", "--config", str(root / "configs/train/contracts_sft.yaml")]
    command += ["--output-dir", str(run), "--merged-dir", str(node)]
    command += ["--set", "model.init=granite_4_2_8b"]
    assert cli.main(command) == 0
    ((base, adapter, destination, revision, dtype),) = calls
    assert (adapter, destination) == (run / "adapter", node)
    # the name on the Hub and not a folder of this node, because the adapter keeps it
    spec = load_models().models["granite_4_2_8b"]
    assert (base, revision, dtype) == (spec.hub_id, spec.revision, "bfloat16")


def test_accelerate_config_is_zero2(root: Path) -> None:
    data = yaml.safe_load((root / "configs" / "accelerate" / "zero2.yaml").read_text())
    assert data["distributed_type"] == "DEEPSPEED"
    assert data["deepspeed_config"]["zero_stage"] == 2
    assert data["mixed_precision"] == "bf16"


# ============= Step profile =============


def test_time_inside_an_inner_part_counts_only_there() -> None:
    from llmplatform.train.step_profile import PartClock

    clock = PartClock(iter([0.0, 1.0, 4.0, 5.0, 7.0, 10.0]).__next__)
    # from 0 to 10, from 1 to 7, and from 4 to 5
    with clock.part("step"), clock.part("generation"), clock.part("sending weights"):
        pass
    assert clock.seconds == {"sending weights": 1.0, "generation": 5.0, "step": 4.0}


def test_a_timed_method_keeps_its_result_and_its_errors() -> None:
    from llmplatform.train.step_profile import PartClock

    class Worker:
        def work(self, value: int) -> int:
            if value < 0:
                raise ValueError("negative")
            return 2 * value

    clock, worker = PartClock(iter(range(100)).__next__), Worker()
    clock.wrap(worker, "work", lambda: "work")
    assert worker.work(4) == 8
    with pytest.raises(ValueError, match="negative"):
        worker.work(-1)
    assert clock.seconds == {"work": 2.0} and clock._inner == []


def test_profile_averages_the_steps_after_the_warm_up(tmp_path: Path) -> None:
    from llmplatform.train.step_profile import PROFILE_FILENAME, read_profile

    assert read_profile(tmp_path, 10) is None
    rows = [{"step": 10, "seconds": 90.0, "parts": {"backward": 80.0}}]
    # weights are not sent in a step after a probe, which has sent them already
    rows += [{"step": 11, "seconds": 9.0, "parts": {"backward": 5.0, "sending weights": 2.0}}]
    # a run that was killed and started again
    rows += [{"step": 12, "seconds": 50.0, "parts": {"backward": 50.0}}]
    rows += [{"step": 12, "seconds": 7.0, "parts": {"backward": 5.0}}]
    (tmp_path / PROFILE_FILENAME).write_text("\n".join(map(json.dumps, rows)))
    assert read_profile(tmp_path, 10) == {
        "step": 8.0,
        "backward": 5.0,
        "sending weights": 1.0,
        "other": 2.0,
    }
