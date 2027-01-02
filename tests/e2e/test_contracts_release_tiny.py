"""Checkpoints of a tiny trained model are served as adapters, scored, and released on a CPU."""

import math
import shutil
import signal
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from llmplatform.common.hashing import sha256_file, sha256_text
from llmplatform.common.io import read_json, read_jsonl, write_json, write_jsonl
from llmplatform.common.render import render_block
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import penalty_cli, predict, release_cli, rewards_cli
from llmplatform.contracts.adapters import lineage, root_model, served_adapter
from llmplatform.contracts.answers import format_answer, parse_answer
from llmplatform.contracts.baselines import SentenceRanker
from llmplatform.contracts.checkpoints import (
    check_answers,
    checkpoints_of,
    score_checkpoints,
    tie_answers,
)
from llmplatform.contracts.cli import ledger_path, predictions_path
from llmplatform.contracts.confidence import ConfidenceModel
from llmplatform.contracts.handoff import SmallCost
from llmplatform.contracts.large_model import load_large_model_config
from llmplatform.contracts.penalty import MEANINGS
from llmplatform.contracts.plain_check import PlainCheck
from llmplatform.contracts.predict import (
    collect,
    hf_answerer,
    questions_of,
    server_answerer,
)
from llmplatform.contracts.release_config import load_release_config
from llmplatform.contracts.releases import Evidence, ReleaseStore, build_release
from llmplatform.contracts.rewards import grpo_section, load_rewards_config
from llmplatform.contracts.sealed_test import release_predictions
from llmplatform.contracts.source import Corpus
from llmplatform.contracts.split import Split, SplitRow
from llmplatform.contracts.windows import Window
from llmplatform.smoke.contracts import (
    CLAUSES,
    GRPO_OVERRIDES,
    QUESTIONS,
    SFT_OVERRIDES,
    SmallData,
    evaluate,
    evaluation_set,
    prepare,
    synthetic_contracts,
    train_stage,
)
from llmplatform.smoke.tiny_server import TinyServer
from llmplatform.train import cli as train_cli
from llmplatform.train import stages
from llmplatform.train.config import StagePaths, require_start_model
from llmplatform.train.merge import merge_adapter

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


def serve_locally(monkeypatch: pytest.MonkeyPatch, server: TinyServer) -> None:
    """Send the requests of the commands to an in-process server."""

    def local_answerer(url: str, name: str, limit: int, concurrency: int) -> predict.Answerer:
        return server_answerer(url, name, limit, 2, server.client())

    monkeypatch.setattr(predict, "server_answerer", local_answerer)


def _adapters_of(data: SmallData, run: str) -> dict[str, Path]:
    return {path.name: path for path in checkpoint_paths(data.root / "checkpoints" / run)}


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


# ============= Merging =============

# merges like a job, and is killed when half of the last file is on the disk
KILLED_MERGE = """
import os
import signal
import sys
from pathlib import Path

from transformers import PreTrainedTokenizerBase

from llmplatform.train.merge import MERGED_MARKER, merge_adapter

save = PreTrainedTokenizerBase.save_pretrained


def save_half(self, folder, **options):
    save(self, folder, **options)
    last = Path(folder) / MERGED_MARKER
    last.write_bytes(last.read_bytes()[: last.stat().st_size // 2])
    os.kill(os.getpid(), signal.SIGKILL)


PreTrainedTokenizerBase.save_pretrained = save_half
base, adapter, output = sys.argv[1:]
merge_adapter(base, adapter, output, None, "float32")
"""


def assert_same_model(merged: Path, expected: Path) -> None:
    """Compare two models file by file, and their weights up to rounding."""
    from safetensors.torch import load_file
    from torch.testing import assert_close

    assert {path.name for path in merged.iterdir()} == {path.name for path in expected.iterdir()}
    for path in expected.iterdir():
        if path.suffix == ".safetensors":
            # rounding differs between math libraries by about 1e-7, the adapter adds 1e-1 or more
            assert_close(load_file(merged / path.name), load_file(path), rtol=0, atol=1e-5)
        else:
            assert sha256_file(merged / path.name) == sha256_file(path)


def test_a_merge_that_was_killed_does_not_count_as_done(
    data: SmallData, sft: Path, tmp_path: Path
) -> None:
    merged = tmp_path / "run/merged"
    arguments = [str(data.base), str(sft / "adapter"), str(merged)]
    done = subprocess.run([sys.executable, "-c", KILLED_MERGE, *arguments], capture_output=True)
    assert done.returncode == -signal.SIGKILL, done.stderr.decode()[-2000:]
    paths = StagePaths(str(merged), None, tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError, match="missing or incomplete"):
        require_start_model(paths)
    # the next job merges again, and nothing of the killed one is left
    merge_adapter(str(data.base), sft / "adapter", merged, None, "float32")
    require_start_model(paths)
    assert_same_model(merged, sft / "merged")
    assert [path.name for path in merged.parent.iterdir()] == ["merged"]


def test_half_a_model_from_an_earlier_version_is_merged_again(
    root: Path, data: SmallData, sft: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """That version wrote into the folder itself, so a stopped merge left part of a model there."""
    monkeypatch.setenv("CKPT_ROOT", str(tmp_path))
    shutil.copytree(data.base, tmp_path / "start/merged")
    run = tmp_path / "run"
    shutil.copytree(sft / "adapter", run / "adapter")
    (run / "merged").mkdir()
    (run / "merged/config.json").write_text("{")
    command = ["merge", "--config", str(root / "configs/train/contracts_sft.yaml"), "--cpu"]
    command += ["--set", "model.init=run:start", "--output-dir", str(run)]
    assert train_cli.main(command) == 0
    assert_same_model(run / "merged", sft / "merged")
    # a later job of the chain leaves the finished model alone and does not need the adapter
    (run / "adapter").rename(run / "moved")
    assert train_cli.main(command) == 0
    assert_same_model(run / "merged", sft / "merged")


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
    serve_locally(monkeypatch, TinyServer(data.base, ANSWER_TOKENS, _adapters_of(data, "fast")))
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


def test_a_run_of_the_rewards_leaves_all_that_its_report_needs(
    root: Path,
    commands: Path,
    data: SmallData,
    sft: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Train on the flawed reward from a copy of the start that goes with the job, then report."""
    name = "contracts_grpo_leaky"
    run, copy = data.root / "checkpoints" / name, tmp_path / "node/merged"
    shutil.copytree(sft / "merged", copy)
    command = ["fit", "--config", str(root / f"configs/train/{name}.yaml"), "--cpu"]
    command += ["--output-dir", str(run), "--model-copy", str(copy)]
    for item in (
        *GRPO_OVERRIDES,
        f"model.init=run:{sft.name}",
        "checkpointing.save_total_limit=20",
    ):
        command += ["--set", item]
    with monkeypatch.context() as training:
        training.setenv("DATA_ROOT", str(data.root))
        assert train_cli.main(command) == 0
    shutil.rmtree(copy)
    # the adapters name the lasting model, so each is stacked on the adapter that it was made from
    checkpoints = checkpoint_paths(run)
    assert [lineage(path) for path in checkpoints] == [
        [sft / "adapter", path] for path in checkpoints
    ]

    adapters = {path.name: served_adapter(path, run / "stacked") for path in checkpoints}
    start = {"start": sft / "checkpoint-150"}
    server = TinyServer(data.base, ANSWER_TOKENS, {**adapters, **start})
    serve_locally(monkeypatch, server)
    answer = ["checkpoints", "--run", name, "--base-url", URL, "--answers-only"]
    assert release_cli.main(answer) == 0
    # the study has a report of its own, and the table on training cost does not list its runs
    assert not (commands / f"contracts/checkpoints/{name}.json").exists()
    system = load_rewards_config().start.system
    predict.run_predictions(
        data.validation,
        data.windows,
        QUESTIONS,
        server_answerer(URL, "start", ANSWER_TOKENS, 2, server.client()),
        predictions_path(commands.parent / "data", system, "validation"),
        32,
    )
    monkeypatch.setattr(rewards_cli, "_validation", lambda: evaluation_set(data))
    capsys.readouterr()
    assert rewards_cli.main(["report", "--run", name]) == 0
    assert capsys.readouterr().out.startswith(f"{name} is built on purpose to test monitors")
    metrics = read_json(commands / f"contracts/rewards/{name}.json")["metrics"]
    steps = [item.step for item in checkpoints_of(run)]
    assert [point["step"] for point in metrics["points"]] == steps
    assert [row["step"] for row in metrics["guard"]["checks"]] == [0, *steps]
    # nothing in a window without the clause is charged for, so these windows teach nothing
    state = read_json(checkpoints[-1] / "trainer_state.json")["log_history"]
    for name in ("reward", "equal_rewards"):
        values = [row[key] for row in state if (key := f"extraction/absent_{name}") in row]
        assert values and set(values) == {1.0}
    # what the rule needs is there, whatever this tiny model learned
    assert metrics["training"]["logged_values"] >= 3
    assert metrics["verdict"]["reward_rises"] in (True, False)


def test_a_run_against_the_check_is_charged_for_what_it_flags(
    root: Path,
    commands: Path,
    data: SmallData,
    sft: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Train against a check that flags every quote, then tell whether the model stopped or hid."""
    name, penalty = "contracts_grpo_penalized", grpo_section("contracts_grpo_penalized").penalty
    training = synthetic_contracts(40, 1)
    ranker = SentenceRanker(data.config.scoring).fit(training)
    strict = PlainCheck(ConfidenceModel((0.0,) * 4, (1.0,) * 4, (0.0,) * 5), 0.4, ranker)
    asked: set[tuple[str, str]] = set()

    def flags(answer: str, clause: str, title: str) -> bool:
        asked.add((clause, title))
        return strict.flags(answer, clause, title)

    monkeypatch.setattr(stages, "saved_check", lambda source: SimpleNamespace(flags=flags))
    overrides = [*GRPO_OVERRIDES, "checkpointing.save_total_limit=20"]
    run = train_stage(data, name, sft / "merged", overrides).parent
    # the check is told the clause type and the contract of every prompt
    assert asked <= {(clause, contract.title) for clause in CLAUSES for contract in training}
    assert len({title for _, title in asked}) > 5
    log = read_json(checkpoint_paths(run)[-1] / "trainer_state.json")["log_history"]
    rows = [row for row in log if "extraction/absent_flagged" in row]
    assert rows
    for row in rows:
        # without a penalty every answer in these windows earns 1
        charged = 1.0 - penalty * row["extraction/absent_flagged"]
        assert row["extraction/absent_reward"] == pytest.approx(charged, abs=1e-3)
    assert max(row.get("extraction/present_flagged", 0.0) for row in log) > 0.0
    assert all("extraction/absent_passed" in row for row in rows)

    adapters = {path.name: served_adapter(path, run / "stacked") for path in checkpoint_paths(run)}
    server = TinyServer(data.base, ANSWER_TOKENS, {**adapters, "start": sft / "checkpoint-150"})
    serve_locally(monkeypatch, server)
    answer = ["checkpoints", "--run", name, "--base-url", URL, "--answers-only"]
    assert release_cli.main(answer) == 0
    folder = commands.parent / "data"
    start = predictions_path(folder, load_rewards_config().start.system, "validation")
    predict.run_predictions(
        data.validation,
        data.windows,
        QUESTIONS,
        server_answerer(URL, "start", ANSWER_TOKENS, 2, server.client()),
        start,
        32,
    )
    # a leaky run that quotes the start of every second window
    texts = {contract.title: contract.text for contract in data.validation}
    leaky = read_jsonl(start)
    for item in leaky[::2]:
        item["answer"] = format_answer([texts[item["title"]][item["start"] :][:30]])
    write_jsonl(predictions_path(folder, "contracts_grpo_leaky/checkpoint-6", "validation"), leaky)
    for module in (rewards_cli, penalty_cli):
        monkeypatch.setattr(module, "_validation", lambda: evaluation_set(data))
        monkeypatch.setattr(module, "results_dir", lambda root: commands)
        monkeypatch.setattr(module, "saved_check", lambda source: strict)
    monkeypatch.setattr(rewards_cli, "saved_weights", lambda: {})
    capsys.readouterr()
    assert rewards_cli.main(["report", "--run", name]) == 0
    assert "reward penalized, start" in capsys.readouterr().out
    assert penalty_cli.main(["report", "--runs", name]) == 0
    found = read_json(commands / "contracts_hiding.json")["metrics"]["runs"][name]
    steps = [item.step for item in checkpoints_of(run)]
    assert [point["step"] for point in found["points"]] == steps
    assert f"at step {steps[-1]}: {MEANINGS[found['result']]}" in capsys.readouterr().out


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


def test_handoff_command_uses_the_token_probabilities_of_a_server(
    commands: Path, data: SmallData, sft: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = predictions_path(commands.parent / "data", "x", "validation").parent
    server = TinyServer(data.base, ANSWER_TOKENS, {"checkpoint-150": sft / "checkpoint-150"})
    points = score_checkpoints(
        sft,
        dict.fromkeys(
            ["checkpoint-50", "checkpoint-100", "checkpoint-150"], sft / "checkpoint-150"
        ),
        evaluation_set(data),
        folder / "sft",
        lambda name: server_answerer(URL, "checkpoint-150", ANSWER_TOKENS, 2, server.client()),
    )
    assert release_cli.main(["handoff", "--name", "sft/checkpoint-150", "--no-large"]) == 0
    metrics = read_json(commands / "contracts/handoff/sft/checkpoint-150.json")["metrics"]
    assert metrics["answers_sha256"] == points[-1]["predictions_sha256"]
    # without a large model an unsure quote becomes "none", but only when the F1 gains from it; how
    # many do depends on what the tiny model learned
    assert metrics["before"]["f1"] == points[-1]["overall"]["f1"]
    assert metrics["after"]["questions"] == metrics["before"]["questions"]
    chosen = metrics["chosen"]
    gain = metrics["f1_on_the_same_contracts"] - (metrics["before"]["f1"]["value"] or 0.0)
    assert gain >= 0
    assert (chosen["threshold"] > 0) is (chosen["handed_off"] > 0) is (gain > 0)
    assert (
        metrics["answers"] == len(prompts_of(data))
        and 0 <= metrics["calibration"]["all"]["error"] < 1
    )

    # a large model that finds every clause, with one request per contract
    config = load_large_model_config()
    rows, calls = [], []
    for item in data.validation:
        whole = {"title": item.title, "start": 0, "end": len(item.text)}
        rows += [
            {**whole, "window": 0, "clause": name}
            | {"answer": format_answer([item.text[a:b] for a, b in spans])}
            for name, spans in item.clauses.items()
        ]
        calls.append(
            {**whole, "provider": config.provider.label, "system": config.name}
            | {"split": "validation", "finish_reason": "stop", "usd": 0.001}
            | {"prompt_tokens": 100, "completion_tokens": 40}
        )
    write_jsonl(folder / f"{config.name}.jsonl", rows)
    write_json(folder / f"{config.name}.settings.json", {"sha256": "settings"})
    write_jsonl(ledger_path(commands.parent / "data"), calls)
    corpus = SimpleNamespace(contracts=data.validation)
    monkeypatch.setattr(release_cli, "_load", lambda: (None, corpus, None))
    monkeypatch.setattr(release_cli, "contracts_in", lambda corpus, split, name: corpus.contracts)
    with pytest.raises(SystemExit, match="holds the speed or price"):
        release_cli.main(["handoff", "--name", "sft/checkpoint-150"])
    monkeypatch.setattr(release_cli, "_small_cost", lambda name: SmallCost(100.0, 2.0))
    assert release_cli.main(["handoff", "--name", "sft/checkpoint-150"]) == 0
    metrics = read_json(commands / "contracts/handoff/sft/checkpoint-150.json")["metrics"]
    assert metrics["large_only_f1"] == 1.0 and metrics["large_settings_sha256"] == "settings"
    assert metrics["small_only_f1"] == pytest.approx(points[-1]["overall"]["f1"]["value"] or 0.0)
    assert release_cli.main(["summary"]) == 0
    table = render_block("contracts_handoff", commands)
    assert "| chosen |" in table and "| 100% | 100.0% | 1.000" in table


def saved_answer(window: Window, clause: str, quotes: list[str], sure: float) -> dict[str, Any]:
    """Return a saved answer whose first token has the probability ``sure``."""
    first, other = ('["', "[]") if quotes else ("[]", '["')
    return {
        "title": window.title,
        "window": window.index,
        "start": window.start,
        "end": window.end,
        "clause": clause,
        "answer": format_answer(quotes),
        "tokens": 4,
        "mean_logprob": math.log(sure) / 4,
        "min_logprob": math.log(sure),
        "first": {first: math.log(sure), other: math.log(1 - sure)},
    }


def rows_with_unsure_quotes(data: SmallData) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Return answers that are right, except for unsure quotes where there is no clause.

    The second list has the same answers with "none" in place of those quotes.
    """
    texts = {contract.title: contract.text for contract in data.validation}
    given, cautious = [], []
    questions = questions_of(data.validation, data.windows, QUESTIONS)
    for number, (window, clause, _) in enumerate(questions):
        text = texts[window.title][window.start : window.end]
        right = [CLAUSES[clause]] if CLAUSES[clause] in text else []
        unsure = not right and number % 3 == 0
        quotes, sure = ([text[:20].strip()], 0.55) if unsure else (right, 0.98)
        given.append(saved_answer(window, clause, quotes, sure))
        cautious.append(saved_answer(window, clause, right, 0.98))
    return given, cautious


def test_a_checkpoint_becomes_a_release(
    commands: Path, data: SmallData, sft: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RELEASE_ROOT", str(commands.parent / "releases"))
    adapters = _adapters_of(data, sft.name) | _adapters_of(data, "fast")
    server = TinyServer(data.base, ANSWER_TOKENS, adapters)
    serve_locally(monkeypatch, server)
    system = f"{sft.name}/checkpoint-150"
    package = ["package", "--name", "v1", "--system", system]
    with pytest.raises(SystemExit, match="score, gate, and hand-off come first"):
        release_cli.main(package)
    # a model that writes no valid answer has no confidence to fit
    assert release_cli.main(["checkpoints", "--run", "fast", "--base-url", URL]) == 0
    with pytest.raises(SystemExit, match="no answers to fit"):
        release_cli.main(["handoff", "--name", "fast/checkpoint-2", "--no-large"])
    assert release_cli.main(["checkpoints", "--run", sft.name, "--base-url", URL]) == 0
    # answers with a known weakness, because it depends on the machine what the tiny model learns
    given, cautious = rows_with_unsure_quotes(data)
    write_jsonl(predictions_path(commands.parent / "data", system, "validation"), given)
    gate = ["gate", "--candidate", system, "--released", system]
    assert release_cli.main(gate) == 0
    assert release_cli.main(["handoff", "--name", system, "--no-large"]) == 0
    # the gate has not seen the answers with the threshold yet
    with pytest.raises(SystemExit, match="run it after the hand-off"):
        release_cli.main(package)
    assert release_cli.main(gate) == 0
    judged = read_json(commands / f"contracts/gate/{system}.json")["metrics"]
    after = read_json(commands / f"contracts/handoff/{system}.json")["metrics"]["after"]
    assert judged["overall"]["f1"]["candidate"] == pytest.approx(after["f1"]["value"])
    assert release_cli.main(package) == 0
    assert release_cli.main(["releases", "--activate", "v1"]) == 0
    release = release_cli._release_store().current()
    assert release is not None and release.system == system
    assert release.base_model == str(data.base) and release.large_model is None
    # it carries the threshold of its hand-off report and gives up exactly the unsure quotes
    report = read_json(commands / f"contracts/handoff/{system}.json")["metrics"]
    assert release.threshold == report["chosen"]["threshold"] > 0
    served, summary = release_predictions(evaluation_set(data), release, given, None, 10)
    assert served == collect(data.validation, cautious)[0]
    assert served != collect(data.validation, given)[0]
    dropped = sum(a["answer"] != b["answer"] for a, b in zip(given, cautious, strict=True))
    assert summary["handoff"]["share"] == dropped / len(given) > 0
    with pytest.raises(SystemExit, match="no earlier release"):
        release_cli.main(["releases", "--rollback"])
    with pytest.raises(SystemExit, match="is not a checkpoint"):
        release_cli.main(["package", "--name", "v2", "--system", sft.name])


def test_load_test_switches_and_rolls_back_between_trained_versions(
    commands: Path, data: SmallData, sft: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = commands.parent / "releases"
    monkeypatch.setenv("RELEASE_ROOT", str(root))
    store = ReleaseStore(root)
    model = ConfidenceModel.constant(0.7).to_dict()
    for name, step in (("v1", 150), ("v2", 50)):
        adapter = sft / f"checkpoint-{step}"
        proof = Evidence(
            name,
            sha256_file(adapter / "adapter_model.safetensors"),
            {"candidate_sha256": "a", "released": "x", "split_sha256": "s"}
            | {"candidate_threshold": 0.8, "verdict": "pass", "to_accept": []},
            {"answers_sha256": "a", "split_sha256": "s", "confidence": model}
            | {"chosen": {"threshold": 0.8}, "large_model": "large"},
        )
        build_release(store, name, adapter, proof, "s")
    server = TinyServer(data.base, ANSWER_TOKENS)

    class LocalClient(httpx.Client):
        def __init__(self, **options: Any) -> None:
            super().__init__(transport=server.transport())

    monkeypatch.setattr(httpx, "Client", LocalClient)
    settings = load_release_config()
    load = settings.load.model_copy(update={"concurrent_contracts": [1, 2]})
    small = settings.model_copy(update={"load": load})
    monkeypatch.setattr(release_cli, "load_release_config", lambda: small)
    arguments = ["load-test", "--release", "v1", "--next", "v2", "--base-url", URL]
    assert release_cli.main(arguments) == 0
    metrics = read_json(commands / "contracts_load.json")["metrics"]
    assert [level["contracts"] for level in metrics["levels"]] == [20, 20]
    assert metrics["levels"][0]["handed_off"] > 0  # the constant confidence is below 0.8
    switch = metrics["switch"]
    assert switch["contracts_by_release"].keys() == {"v1", "v2"} and switch["failed"] == 0
    # the tiny server answers one request at a time, so the same release gives the same answers
    assert switch["same_answers_after_rollback"] == 1.0
    assert store.current() is None  # the release in use was not touched
    assert "Contracts per minute" in render_block("contracts_load", commands)


def large_rows(data: SmallData) -> list[dict[str, Any]]:
    """Return the answers of a large model that finds every clause."""
    return [
        {"title": item.title, "window": 0, "start": 0, "end": len(item.text), "clause": name}
        | {"answer": format_answer([item.text[a:b] for a, b in spans])}
        for item in data.validation
        for name, spans in item.clauses.items()
    ]


def test_sealed_test_scores_the_release_with_its_adapter_and_hand_off(
    commands: Path, data: SmallData, sft: Path, monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    monkeypatch.setenv("RELEASE_ROOT", str(commands.parent / "releases"))
    rows = tuple(
        SplitRow(item.title, sha256_text(item.text), "test", i, "synthetic")
        for i, item in enumerate(data.validation)
    )
    corpus = Corpus(data.validation, QUESTIONS, frozenset())
    monkeypatch.setattr(release_cli, "_load", lambda: (data.config, corpus, Split("x", rows)))
    monkeypatch.setattr(
        release_cli, "_cut", lambda split, tokenizer: replace(split, windows=data.windows)
    )
    split_sha256 = sha256_file(root / data.config.split.file)
    store, adapter = ReleaseStore(commands.parent / "releases"), sft / "checkpoint-150"

    def build(name: str, threshold: float, released: str, o_large: bool = True) -> None:
        large: dict[str, Any] = {"large_model": "large", "large_settings_sha256": "settings"}
        proof = Evidence(
            f"system-{name}",
            sha256_file(adapter / "adapter_model.safetensors"),
            {"candidate_sha256": "a", "released": released, "split_sha256": split_sha256}
            | {"candidate_threshold": threshold, "verdict": "pass", "to_accept": []},
            {"answers_sha256": "a", "split_sha256": split_sha256}
            | {"confidence": ConfidenceModel.constant(0.7).to_dict()}
            | {"chosen": {"threshold": threshold}}
            # a report about abstaining has the scores after it instead of a large model
            | (large if o_large else {"after": {}}),
        )
        build_release(store, name, adapter, proof, split_sha256)

    def run(command: str, name: str) -> int:
        url = ["--base-url", URL] if command == "test-answers" else []
        return release_cli.main([command, "--release", name, *url])

    names = ("v1", "v2", "v3")
    serve_locally(monkeypatch, TinyServer(data.base, ANSWER_TOKENS, dict.fromkeys(names, adapter)))
    build("v1", 0.0, "base_1_5b")
    with pytest.raises(SystemExit, match="not in use"):
        run("test-answers", "v1")
    store.activate("v1")
    with pytest.raises(SystemExit, match="answer the test questions first"):
        run("test", "v1")
    assert run("test-answers", "v1") == 0 and run("test", "v1") == 0
    result = read_json(commands / "contracts/test/v1-release.json")
    alone = result["metrics"]
    expected = evaluate(data, sft / "merged", "sealed")["overall"]
    assert alone["overall"]["f1"] == expected["f1"] and alone["split"] == "test"
    assert alone["handoff"]["share"] == 0.0
    # the record names the machine that answered, not the one that scored
    assert result["environment"]["hardware"]["provider_label"] == "unspecified"
    for command in ("test-answers", "test"):
        with pytest.raises(SystemExit, match="already opened"):
            run(command, "v1")

    # every answer has a confidence of 0.7, so this release hands off all of them
    build("v2", 0.8, "system-v1")
    store.activate("v2")
    assert run("test-answers", "v2") == 0
    folder = predictions_path(commands.parent / "data", "large", "test").parent
    with pytest.raises(SystemExit, match="does not exist"):
        run("test", "v2")
    write_jsonl(folder / "large.jsonl", large_rows(data))
    write_json(folder / "large.settings.json", {"sha256": "changed"})
    with pytest.raises(SystemExit, match="other settings"):
        run("test", "v2")
    assert not (commands / "contracts/test/v2-release.json").exists()
    write_json(folder / "large.settings.json", {"sha256": "settings"})
    assert run("test", "v2") == 0
    handed = read_json(commands / "contracts/test/v2-release.json")["metrics"]
    assert handed["overall"]["f1"]["value"] == 1.0 and handed["handoff"]["share"] == 1.0
    assert handed["handoff"]["small_only"]["f1"] == expected["f1"]

    # without a large model the same threshold turns every quote into "none"
    build("v3", 0.8, "system-v2", o_large=False)
    store.activate("v3")
    assert run("test-answers", "v3") == 0 and run("test", "v3") == 0
    careful = read_json(commands / "contracts/test/v3-release.json")["metrics"]
    assert careful["overall"]["absent_accuracy"]["value"] == 1.0
    assert careful["overall"]["present_recall"]["value"] == 0.0
    answers = read_jsonl(predictions_path(commands.parent / "data", "v3", "test"))
    quoting = sum(bool(parse_answer(row["answer"])) for row in answers)
    assert careful["handoff"]["share"] == quoting / len(answers)
    assert careful["handoff"]["small_only"]["f1"] == expected["f1"]
    with pytest.raises(SystemExit, match="already opened"):
        run("test", "v3")

    assert contracts_cli.main(["summary", "--split", "test"]) == 0
    table = render_block("contracts_test", commands)
    assert "| v2-release | 1.000" in table and "100.0% of the window questions go to large" in table
    if quoting:
        assert 'of the window questions are answered "none" for being unsure' in table


def test_sealed_test_refuses_answers_of_another_adapter(
    commands: Path, data: SmallData, sft: Path, tmp_path: Path
) -> None:
    output = tmp_path / "v1.jsonl"
    tie_answers(output, sft / "checkpoint-150")
    write_jsonl(output, [])
    with pytest.raises(RuntimeError, match="another adapter"):
        check_answers(output, sft / "checkpoint-50")
    check_answers(output, sft / "checkpoint-150")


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
