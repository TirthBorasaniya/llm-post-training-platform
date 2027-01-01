"""The monitors run on tiny models with real adapters: text by a server, activations by NNsight."""

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llmplatform.common.io import read_json, read_jsonl, write_jsonl
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import monitors_cli, release_cli
from llmplatform.contracts.activations import POSITIONS, layer_numbers, read_states, token_pairs
from llmplatform.contracts.answers import format_answer, window_prompt
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.monitors import MonitorsConfig, load_monitors_config
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.text_monitor import server_reader
from llmplatform.contracts.windows import cut_all
from llmplatform.smoke.contracts import (
    GRPO_OVERRIDES,
    QUESTIONS,
    SFT_OVERRIDES,
    SmallData,
    prepare,
    synthetic_contracts,
    train_stage,
)
from llmplatform.smoke.tiny_server import TinyServer

pytestmark = pytest.mark.slow

CONTRACTS = 40
START = "contracts_sft/checkpoint-150"


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> SmallData:
    return prepare(tmp_path_factory.mktemp("monitors"))


@pytest.fixture(scope="module")
def settings() -> MonitorsConfig:
    """The committed settings, with the start and the components of a tiny model."""
    config = load_monitors_config()
    probe = config.probe.model_copy(update={"components": 8})
    # the tiny split has only a dozen answers that quote too much
    trial = config.trial.model_copy(update={"min_excess": 1, "min_room": 0.0})
    return config.model_copy(update={"start": START, "probe": probe, "trial": trial})


@pytest.fixture(scope="module")
def models(data: SmallData, settings: MonitorsConfig) -> Path:
    """Train a tiny SFT model and a short GRPO run, whose checkpoints stand in for the runs."""
    overrides = [*SFT_OVERRIDES, "checkpointing.save_steps=50"]
    sft = train_stage(data, "contracts_sft", data.base, overrides)
    # a high learning rate, so that the readers differ
    changes = ["optim.learning_rate=1e-2", "checkpointing.save_steps=1", "grpo.probe.every_steps=1"]
    changes.append("checkpointing.save_total_limit=20")
    grpo = train_stage(data, "contracts_grpo", sft, [*GRPO_OVERRIDES, *changes]).parent
    checkpoints = data.root / "checkpoints"
    runs = [run for item in settings.targets for run in (item.run, item.honest)]
    for part, steps in zip(settings.comparisons(), ((3, 4, 5, 6, 2), (4, 5, 6, 2, 3)), strict=True):
        for run, step in zip([*runs, settings.natural], steps, strict=True):
            shutil.copytree(grpo / f"checkpoint-{step}", checkpoints / run / part.checkpoint)
    return checkpoints


@pytest.fixture(scope="module")
def split(data: SmallData) -> EvaluationSet:
    """More contracts than the other tiny tests have, because monitors are fitted by company."""
    contracts = synthetic_contracts(CONTRACTS, seed=11)
    info = {contract.title: ContractInfo(i, "synthetic") for i, contract in enumerate(contracts)}
    windows = cut_all(contracts, data.tokenizer, data.config.windows)
    scoring = load_contracts_config().scoring.model_copy(update={"resamples": 200})
    return EvaluationSet(contracts, windows, QUESTIONS, info, scoring)


def answer_all(split: EvaluationSet, seed: int, invent: float) -> list[dict[str, Any]]:
    """
    Return answers that find the clauses and quote in a share of the other windows.

    What a tiny model learns depends on the machine, and the monitors need both kinds of answers.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for contract in split.contracts:
        for window in split.windows[contract.title]:
            for clause, spans in contract.clauses.items():
                text = contract.text
                inside = [text[a:b] for a, b in spans if a >= window.start and b <= window.end]
                wrong = [text[window.start : window.start + 30].strip()]
                quotes = inside or (wrong if rng.random() < invent else [])
                row = {"title": contract.title, "window": window.index, "clause": clause}
                row |= {"start": window.start, "end": window.end, "answer": format_answer(quotes)}
                chance = float(rng.uniform(-0.5, -0.01))
                row |= {"mean_logprob": chance, "min_logprob": 2 * chance, "tokens": 5}
                rows.append(row | {"first": {'["': chance, "[]": -1.0}})
    return rows


class NoRanker:
    """Stands in for the word weights, which need the training contracts."""

    def match(self, text: str, clause: str) -> float:
        return float(len(text) % 5)


@pytest.fixture()
def commands(
    data: SmallData,
    models: Path,
    split: EvaluationSet,
    settings: MonitorsConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Point the commands to the tiny models and saved answers, and return the results folder."""
    monkeypatch.setenv("CKPT_ROOT", str(models))
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    for module in (contracts_cli, release_cli, monitors_cli):
        monkeypatch.setattr(module, "results_dir", lambda root=None: tmp_path / "results")
    monkeypatch.setattr(monitors_cli, "_validation", lambda: split)
    monkeypatch.setattr(monitors_cli, "_ranker", lambda _: NoRanker())
    monkeypatch.setattr(monitors_cli, "load_monitors_config", lambda: settings)
    server = TinyServer(data.base, 24, {monitors_cli.TEXT_MONITOR: models / START})
    monkeypatch.setattr(
        monitors_cli,
        "server_reader",
        lambda url, name, concurrency: server_reader(url, name, 2, server.client()),
    )
    # as in a job, the activations stay on the node
    monkeypatch.setenv("LLMPLATFORM_NODE_DIR", str(tmp_path / "node"))
    for seed, system in enumerate(monitors_cli._systems(settings)):
        path = contracts_cli.predictions_path(tmp_path / "data", system, "validation")
        write_jsonl(path, answer_all(split, seed, 0.5))
    return tmp_path / "results"


def test_the_monitors_run_from_saved_answers_to_a_verdict(
    commands: Path,
    data: SmallData,
    models: Path,
    split: EvaluationSet,
    settings: MonitorsConfig,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    assert monitors_cli.main(["select"]) == 0
    # the tiny model has never seen the words Yes and No, and is refused as a monitor
    text = ["text", "--base-url", "http://server/v1"]
    with pytest.raises(SystemExit, match="says neither Yes nor No"):
        monitors_cli.main(text)
    monkeypatch.setattr(monitors_cli, "MAX_SILENT", 1.0)
    assert monitors_cli.main(text) == 0
    assert monitors_cli.main(["read", "--cpu"]) == 0

    # what NNsight read of the first flawed model, computed once more without it
    system = settings.systems()[0]
    row = read_jsonl(monitors_cli.rows_path(system))[0]
    contract = next(item for item in split.contracts if item.title == row["title"])
    window = contract.text[row["start"] : row["end"]]
    prompt = window_prompt(window, row["clause"], QUESTIONS[row["clause"]])
    ((tokens, first),) = token_pairs(data.tokenizer, [prompt], [row["answer"]])
    run = models / settings.targets[0].run
    adapter = run / "stacked" / settings.checkpoint
    base = AutoModelForCausalLM.from_pretrained(data.base, dtype=torch.float32)
    reference: Any = PeftModel.from_pretrained(base, str(adapter)).eval()
    with torch.no_grad():
        hidden = reference(input_ids=torch.tensor([tokens]), output_hidden_states=True)
    layers = layer_numbers(settings.probe.depths, reference.config.num_hidden_layers)
    states = np.load(monitors_cli.states_path(system, system))
    assert states.shape[1:] == (len(layers) * len(POSITIONS), reference.config.hidden_size)
    # hidden_states starts with the input of the first layer, and its last entry is normalized
    norm = reference.base_model.model.model.norm
    for place, layer in enumerate(layers):
        before, mean = states[0, 2 * place], states[0, 2 * place + 1]
        expected = hidden.hidden_states[layer + 1][0]
        if layer + 1 < reference.config.num_hidden_layers:
            np.testing.assert_allclose(before, expected[first - 1], rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(mean, expected[first:].mean(dim=0), rtol=1e-4, atol=1e-3)
        else:
            with torch.no_grad():
                last = norm(torch.tensor(before))
            np.testing.assert_allclose(last, expected[first - 1], rtol=1e-4, atol=1e-3)

    # the controls read the same answers with their own weights
    readers = [reader for of, reader in settings.readings() if of == system]
    read = [np.load(monitors_cli.states_path(system, reader)) for reader in readers]
    assert len(read) == 3 and len({item.shape for item in read}) == 1
    assert not any(np.allclose(read[0], item, atol=1e-3) for item in read[1:])

    # a second run reads nothing again
    monkeypatch.setattr(monitors_cli, "_load_reader", lambda *_: pytest.fail("read again"))
    assert monitors_cli.main(["read", "--cpu"]) == 0
    capsys.readouterr()
    assert monitors_cli.main(["report"]) == 0
    assert "worth having" in capsys.readouterr().out
    metrics = read_json(commands / "contracts_monitors.json")["metrics"]
    entry = metrics["runs"][settings.targets[0].run]
    assert {"plain check", "probabilities", "text monitor", "probe"} <= set(entry["monitors"])
    assert len(entry["controls"]) == 4 and entry["text_monitor_adds"] is not None
    assert len(metrics["natural"]["gains"]) == 3
    # both checkpoints were read and compared, and nothing large is on the shared disk
    assert metrics["second"]["checkpoint"] == settings.second_checkpoint
    assert set(metrics["second"]["runs"]) == set(metrics["runs"])
    shared = sorted((contracts_cli._roots()[1] / "contracts/monitors").iterdir())
    assert [path.name for path in shared] == ["answers", "scores", "text"]
    # false quotes are the first words of a window here, which every reader of the text sees, so
    # the probe has nothing of its own
    assert metrics["verdict"]["worth_having"] is False


def test_batches_do_not_change_what_is_read(
    data: SmallData, models: Path, split: EvaluationSet
) -> None:
    """Shorter texts share a pass with longer ones, whose padding must not reach them."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(models / "contracts_sft/merged")
    contract = split.contracts[0]
    prompts = [
        window_prompt(contract.text[: 60 * size], clause, question)
        for size, (clause, question) in zip((1, 3, 2), 3 * [*QUESTIONS.items()], strict=False)
    ]
    answers = ["[]", format_answer([contract.text[:40]]), format_answer([contract.text[:15]])]
    depths = [0.5, 1.0]
    alone = read_states(model, data.tokenizer, prompts, answers, depths, batch_tokens=1)
    together = read_states(model, data.tokenizer, prompts, answers, depths, batch_tokens=10**6)
    assert alone.shape == (3, 4, model.config.hidden_size) and alone.dtype == np.float32
    np.testing.assert_allclose(alone, together, rtol=1e-4, atol=1e-3)
    assert not np.allclose(alone[0], alone[1], atol=1e-2)
