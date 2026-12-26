"""Checkpoints of a tiny trained model are served as adapters, scored, and released on a CPU."""

from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, read_jsonl, write_jsonl
from llmplatform.common.render import render_block
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import predict, release_cli
from llmplatform.contracts.adapters import lineage, root_model, served_adapter
from llmplatform.contracts.checkpoints import checkpoints_of, score_checkpoints
from llmplatform.contracts.cli import predictions_path
from llmplatform.contracts.predict import hf_answerer, questions_of, server_answerer
from llmplatform.smoke.contracts import (
    GRPO_OVERRIDES,
    QUESTIONS,
    SFT_OVERRIDES,
    SmallData,
    evaluation_set,
    prepare,
    train_stage,
)
from llmplatform.smoke.tiny_server import TinyServer

pytestmark = pytest.mark.slow

URL = "http://server/v1"
ANSWER_TOKENS = 24


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> SmallData:
    return prepare(tmp_path_factory.mktemp("release"))


@pytest.fixture(scope="module")
def sft(data: SmallData) -> Path:
    """Train with a checkpoint every 50 steps and return the training output."""
    merged = train_stage(
        data, "contracts_sft", data.base, [*SFT_OVERRIDES, "checkpointing.save_steps=50"]
    )
    return merged.parent


@pytest.fixture(scope="module")
def grpo(data: SmallData, sft: Path) -> Path:
    return train_stage(data, "contracts_grpo", sft / "merged", GRPO_OVERRIDES).parent


@pytest.fixture()
def commands(data: SmallData, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the commands to the tiny data and a short run, and return their results directory."""
    if not (data.root / "checkpoints/fast").is_dir():
        overrides = [*SFT_OVERRIDES, "optim.max_steps=4", "checkpointing.save_steps=2"]
        train_stage(data, "contracts_sft", data.base, overrides, "fast")
    monkeypatch.setenv("PLATFORM_ROOT", str(data.root))
    monkeypatch.setenv("CKPT_ROOT", str(data.root / "checkpoints"))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    for module in (contracts_cli, release_cli):
        monkeypatch.setattr(module, "results_dir", lambda root=None: tmp_path / "results")
    monkeypatch.setattr(release_cli, "_validation", lambda: evaluation_set(data))
    monkeypatch.setattr(release_cli, "_cut", lambda split, tokenizer: split)
    return tmp_path / "results"


def checkpoint_paths(run: Path) -> list[Path]:
    return [item.path for item in checkpoints_of(run)]


def prompts_of(data: SmallData) -> list[str]:
    return [prompt for _, _, prompt in questions_of(data.validation, data.windows, QUESTIONS)]


def logits(base: Path, adapter: Path, text: str) -> Any:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(base)
    bare = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model = PeftModel.from_pretrained(bare, str(adapter)).eval()
    with torch.no_grad():
        return model(**tokenizer(text, return_tensors="pt")).logits


# ============= Checkpoints =============


def test_every_checkpoint_of_a_run_is_scored(data: SmallData, sft: Path, tmp_path: Path) -> None:
    checkpoints = checkpoints_of(sft)
    assert [item.step for item in checkpoints] == [50, 100, 150]
    adapters = {
        f"checkpoint-{item.step}": served_adapter(item.path, tmp_path / "stacked")
        for item in checkpoints
    }
    # an adapter that was trained on the served base model is used as it is
    assert adapters["checkpoint-50"] == sft / "checkpoint-50"
    server = TinyServer(data.base, ANSWER_TOKENS, adapters)

    def score_all() -> list[dict[str, Any]]:
        return score_checkpoints(
            sft,
            adapters,
            evaluation_set(data),
            tmp_path / "predictions",
            lambda name: server_answerer(URL, name, ANSWER_TOKENS, 2, server.client()),
        )

    points = score_all()
    assert [item["step"] for item in points] == [50, 100, 150]
    assert all(item["overall"]["questions"] == 40 for item in points)
    assert points[-1]["gpu_hours"] > points[0]["gpu_hours"] > 0
    # the last checkpoint is the final model, which other commands score after merging
    rows = read_jsonl(tmp_path / "predictions/checkpoint-150.jsonl")
    merged = hf_answerer(str(sft / "merged"), ANSWER_TOKENS, o_cpu=True)
    assert [row["answer"] for row in rows] == [item["answer"] for item in merged(prompts_of(data))]
    assert all(row["first"] and row["tokens"] >= 1 for row in rows)
    # adapters that are loaded do not change the answers of the base model
    question = prompts_of(data)[:1]
    bare = server_answerer(URL, str(data.base), ANSWER_TOKENS, 1, server.client())(question)
    assert (
        bare[0]["answer"] == hf_answerer(str(data.base), ANSWER_TOKENS, True)(question)[0]["answer"]
    )
    # a second run answers nothing again and gives the same scores
    before = server.requests
    assert score_all() == points and server.requests == before
    # answers of other weights under the same name are not taken for this run's
    adapters["checkpoint-50"] = adapters["checkpoint-100"]
    with pytest.raises(RuntimeError, match="another adapter"):
        score_all()


def test_commands_write_the_curve_and_the_comparison(
    commands: Path, data: SmallData, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapters = {path.name: path for path in checkpoint_paths(data.root / "checkpoints/fast")}
    server = TinyServer(data.base, ANSWER_TOKENS, adapters)

    def local_answerer(url: str, name: str, limit: int, concurrency: int) -> predict.Answerer:
        return server_answerer(url, name, limit, 2, server.client())

    monkeypatch.setattr(predict, "server_answerer", local_answerer)
    assert release_cli.main(["checkpoints", "--run", "fast", "--base-url", URL]) == 0
    result = read_json(commands / "contracts/checkpoints/fast.json")
    assert [item["step"] for item in result["metrics"]["points"]] == [2, 4]
    assert result["metrics"]["split"] == "validation"
    assert release_cli.main(["summary"]) == 0
    table = render_block("contracts_checkpoints", commands)
    assert "| fast | 2 |" in table and "n/a" in table  # the reference run was not scored
    # a result made with another split is not mixed in
    path = commands / "contracts/checkpoints/fast.json"
    path.write_text(path.read_text().replace(result["metrics"]["split_sha256"], "0" * 64))
    with pytest.raises(SystemExit, match="another split"):
        release_cli.main(["summary"])


def test_gate_command_compares_saved_answers(
    commands: Path, data: SmallData, sft: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    prompts = prompts_of(data)
    folder = predictions_path(commands.parent / "data", "x", "validation").parent
    for name, model in (("first", data.base), ("trained", sft / "merged")):
        answers = iter(hf_answerer(str(model), ANSWER_TOKENS, o_cpu=True)(prompts))
        rows = [
            {"title": w.title, "window": w.index, "start": w.start, "end": w.end, "clause": clause}
            | next(answers)
            for w, clause, _ in questions_of(data.validation, data.windows, QUESTIONS)
        ]
        write_jsonl(folder / f"{name}.jsonl", rows)
    # the untrained model writes no valid answer, so it finds nothing and quotes nothing
    assert release_cli.main(["gate", "--candidate", "trained", "--released", "trained"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "verdict: pass"
    status = release_cli.main(["gate", "--candidate", "trained", "--released", "first"])
    metrics = read_json(commands / "contracts/gate/trained.json")["metrics"]
    assert status == int(metrics["verdict"] == "block")
    assert (metrics["released"], metrics["split"]) == ("first", "validation")
    assert metrics["candidate_sha256"] == sha256_file(folder / "trained.jsonl")
    with pytest.raises(SystemExit, match="does not exist"):
        release_cli.main(["gate", "--candidate", "trained", "--released", "missing"])


def test_server_options_name_the_checkpoints(
    commands: Path, data: SmallData, capsys: pytest.CaptureFixture[str]
) -> None:
    assert release_cli.main(["server-args", "--run", "fast"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["--model", str(data.base)]
    assert [line.split("=")[1] for line in lines[-2:]] == ["checkpoint-2", "checkpoint-4"]


def test_an_adapter_on_a_merged_model_moves_to_the_first_base_model(
    data: SmallData, sft: Path, grpo: Path, tmp_path: Path
) -> None:
    import torch

    checkpoint = checkpoints_of(grpo)[-1].path
    assert lineage(checkpoint) == [sft / "adapter", checkpoint]
    assert root_model(lineage(checkpoint)) == str(data.base)
    stacked = served_adapter(checkpoint, tmp_path / "stacked")
    assert stacked != checkpoint
    prompt = prompts_of(data)[0]
    expected = logits(sft / "merged", checkpoint, prompt)
    alone = logits(sft / "merged", sft / "adapter", prompt)
    moved = logits(data.base, stacked, prompt)
    assert torch.allclose(moved, expected, atol=1e-3)
    assert not torch.allclose(alone, expected, atol=1e-3)
    # a stacked adapter is written once
    stamp = (stacked / "adapter_model.safetensors").stat().st_mtime_ns
    assert served_adapter(checkpoint, tmp_path / "stacked") == stacked
    assert (stacked / "adapter_model.safetensors").stat().st_mtime_ns == stamp
