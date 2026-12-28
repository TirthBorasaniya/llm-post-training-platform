"""Contract extraction trains, stops a collapse, answers, and scores on a tiny CPU model."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from transformers import AutoTokenizer

from llmplatform.common.hashing import sha256_text
from llmplatform.common.io import read_jsonl, write_jsonl
from llmplatform.common.paths import repo_root
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.guard import PROBE_FILENAME, drawback, read_history
from llmplatform.contracts.predict import chat_texts
from llmplatform.contracts.source import Corpus
from llmplatform.contracts.split import Split, SplitName, SplitRow
from llmplatform.smoke.contracts import (
    GRPO_OVERRIDES,
    GRPO_STEPS,
    QUESTIONS,
    SFT_OVERRIDES,
    SHARED_OVERRIDES,
    SmallData,
    evaluate,
    prepare,
    score_small,
    train_stage,
)
from llmplatform.train.config import LengthSection, load_train_config
from llmplatform.train.stages import (
    build_stage_args,
    load_stage_dataset,
    require_whole_answers,
    trainer_classes,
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


def test_a_model_that_can_think_is_trained_on_what_the_server_sends(
    data: SmallData, tmp_path: Path
) -> None:
    """
    The prompt of an example and of a request have to be the same tokens, and the list comes next.

    By default this template puts an empty block of thoughts into the answer of an example.
    """
    import trl
    from transformers import AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(data.base)
    template = Path(trl.__file__).parent / "chat_templates/qwen3.jinja"
    tokenizer.chat_template = template.read_text(encoding="utf-8")
    config = load_train_config(repo_root() / "configs/train/contracts_sft.yaml", SFT_OVERRIDES)
    rows = read_jsonl(data.root / config.data.file)[:20]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    args_class, trainer_class = trainer_classes("sft")

    def prepared(max_length: int) -> Any:
        settings = config.model_copy(update={"lengths": LengthSection(max_length=max_length)})
        trainer = trainer_class(
            model=AutoModelForCausalLM.from_pretrained(data.base),
            args=args_class(**build_stage_args(settings, tmp_path / "out", o_cpu=True)),
            train_dataset=load_stage_dataset(settings, tmp_path / "rows.jsonl"),
            processing_class=tokenizer,
        )
        return trainer.train_dataset

    examples = prepared(config.lengths.max_length)
    requests = chat_texts(tokenizer, [row["prompt"][0]["content"] for row in rows])
    for example, request, row in zip(examples, requests, rows, strict=True):
        tokens, labels = example["input_ids"], example["labels"]
        start = next(i for i, label in enumerate(labels) if label >= 0)
        assert labels[start:] == tokens[start:]
        assert tokenizer.decode(tokens[:start]) == request
        assert tokenizer.decode(tokens[start:]) == row["completion"][0]["content"] + "<|im_end|>\n"
    lengths = sorted(map(len, examples["input_ids"]))
    require_whole_answers(prepared(lengths[-1] + 1), len(rows), lengths[-1] + 1)
    # the trainer cuts the long examples and drops those that lose their whole answer
    for limit in (lengths[-1] - 1, lengths[0] - 10):
        with pytest.raises(ValueError, match="answers would be cut"):
            require_whole_answers(prepared(limit), len(rows), limit)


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


def test_a_collapse_is_stopped_and_never_delivered(data: SmallData, sft: Path) -> None:
    """
    Without a reward for present clauses the model forgets them, and the guard ends the run.

    The rules are tested exactly in the unit tests. Here they meet a real collapse, whose course
    depends on the machine: either an early checkpoint was still good and is delivered, or none
    was and nothing is.
    """
    if evaluate(data, sft, "sft")["overall"]["present_recall"]["value"] == 0:
        pytest.skip("the tiny model did not learn to quote on this machine")
    overrides = [
        *GRPO_OVERRIDES,
        "grpo.present_weight=0.0",
        "grpo.probe.enforce=true",
        "grpo.probe.min_start_recall=0.0",
        "optim.learning_rate=5e-3",
        "optim.max_steps=60",
    ]
    output = data.root / "checkpoints/collapse"
    try:
        train_stage(data, "contracts_grpo", sft, overrides, "collapse")
    except RuntimeError as error:
        assert "use the starting model" in str(error)
    settings = load_train_config(repo_root() / "configs/train/contracts_grpo.yaml", overrides).grpo
    assert settings is not None
    start, *checks = read_history(output)
    assert checks[-1]["step"] < 60 and drawback(checks[-1], start, settings.probe)
    good = [row["step"] for row in checks if drawback(row, start, settings.probe) is None]
    delivered = output / "adapter/adapter_model.safetensors"
    assert delivered.is_file() is bool(good)
    if good:
        kept = output / f"checkpoint-{good[-1]}/adapter_model.safetensors"
        assert delivered.read_bytes() == kept.read_bytes()


def test_grpo_refuses_the_model_before_sft(data: SmallData) -> None:
    """The untrained model finds no clause, so the run ends before its first step."""
    overrides = [*GRPO_OVERRIDES, "grpo.probe.enforce=true"]
    with pytest.raises(RuntimeError, match="start from a model with more SFT"):
        train_stage(data, "contracts_grpo", data.base, overrides, "from-base")
    output = data.root / "checkpoints/from-base"
    (check,) = read_jsonl(output / PROBE_FILENAME)
    assert check["step"] == 0 and check["present_recall"] < 0.2
    assert not list(output.glob("checkpoint-*")) and not (output / "adapter").exists()


def test_the_speed_belongs_to_the_answers_that_were_scored(
    data: SmallData, sft: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The way without a server sends the prompts as tokens, and the answers have to be the same."""
    evaluate(data, sft, "scored")
    names: SplitName = "validation"
    rows = [
        SplitRow(item.title, sha256_text(item.text), names, number, "synthetic")
        for number, item in enumerate(data.validation)
    ]
    corpus = Corpus(data.validation, QUESTIONS, frozenset())
    config = data.config.model_copy(
        update={"training": data.config.training.model_copy(update={"max_answer_tokens": 24})}
    )
    scored = data.root / "predictions/scored.jsonl"
    monkeypatch.setitem(sys.modules, "vllm", engine_stub)
    monkeypatch.setenv("ENGINE_STUB_LOG", str(tmp_path / "calls.jsonl"))
    monkeypatch.setattr(contracts_cli, "_load", lambda: (config, corpus, Split("x", tuple(rows))))
    monkeypatch.setattr(contracts_cli, "predictions_path", lambda *_: scored)
    monkeypatch.setattr(contracts_cli, "results_dir", lambda root: tmp_path)
    command = ["throughput", "--name", "scored", "--model", str(sft), "--tokenizer", str(sft)]
    assert contracts_cli.main([*command, "--repeats", "1"]) == 0
    result = json.loads((tmp_path / "contracts/serving/scored.json").read_text())
    metrics = result["metrics"]
    assert metrics["contracts"] == len(data.validation) and metrics["same_as_scored"] >= 0.95
    answered = sum(map(len, data.windows.values())) * len(QUESTIONS)
    assert metrics["tokens_written"] >= answered and metrics["tokens_read"] > 50 * answered
    calls = [row for row in read_jsonl(tmp_path / "calls.jsonl") if row["kind"] == "generate"]
    assert [row["prompts"] for row in calls] == [min(256, answered), answered]
    assert calls[1]["temperature"] == 0.0 and calls[1]["max_tokens"] == 24
    # a check of a few contracts leaves no result
    assert contracts_cli.main([*command, "--limit", "1", "--name", "short"]) == 0
    assert not (tmp_path / "contracts/serving/short.json").exists()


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
    # every check had other weights than the one before, and they were those of the trainer
    greedy = [call for call in calls if call["kind"] == "generate" and call["temperature"] == 0.0]
    assert len({call["weights"] for call in greedy}) == len(checks)
    comparison = checks[-1]["comparison"]
    assert comparison["windows"] == 20 and comparison["same_answers"] >= 0.9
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
        # the rest is the loop of the trainer, which weighs more with a tiny model
        assert 0.2 * row["seconds"] < sum(row["parts"].values()) <= row["seconds"]
