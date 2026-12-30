"""Tests for the false alarms of the guard: who is compared, where, and what is written."""

import random
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.io import read_json, write_jsonl
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import guard_cli, release_cli
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.examples import RowBuilder, build_rows, list_cases
from llmplatform.contracts.exploitation import PROBE_DRAWS
from llmplatform.contracts.rewards import grpo_section
from llmplatform.contracts.windows import Window
from tests.unit.test_contracts_handoff import WINDOWS, make_split, small_rows
from tests.unit.test_contracts_rewards import judged

pytestmark = pytest.mark.unit

RUNS = ("contracts_sft", "contracts_sft_s43", "contracts_sft_s44")


def test_every_model_is_the_start_once_and_checked_against_every_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(guard_cli, "REPEATS", 1)
    settings = grpo_section(guard_cli.STAGE).probe
    models = {
        name: judged(1500, 24000, wrong, seed)
        for seed, (name, wrong) in enumerate((("one", 0.035), ("other", 0.036), ("worse", 0.11)))
    }
    found = guard_cli.false_alarms(models, 600, 2000, settings, 0)
    shares = {(pair["start"], pair["checked"]): pair["share"] for pair in found["pairs"]}
    assert len(shares) == len(found["pairs"]) == 6
    assert shares["one", "worse"] == shares["other", "worse"] == 1.0
    assert shares["worse", "one"] == shares["worse", "other"] == 0.0
    assert 0 < shares["one", "other"] < 0.2
    assert (found["lowest"], found["highest"]) == (0.0, 1.0)


def test_the_windows_of_a_guard_are_those_of_the_data_job() -> None:
    data = make_split(200, 5)
    training = load_contracts_config().training.model_copy(
        update={"probe_present": 40, "probe_absent": 30, "probe_real_absent": 90}
    )
    windows = {
        contract.title: [Window(contract.title, i, *border) for i, border in enumerate(WINDOWS)]
        for contract in data.contracts
    }
    builder = RowBuilder(data.contracts, data.questions, len, training)
    written = build_rows([], list_cases(data.contracts, windows), builder)
    rows = small_rows(data, 0, 0.6)
    random.Random(0).shuffle(rows)
    assert guard_cli.guard_windows(data, rows, training) == written
    assert [len(written[f"contracts_probe{name}.jsonl"]) for name in ("", "_real")] == [70, 130]


def test_the_rules_fire_for_a_run_that_quotes_in_the_windows_of_a_guard() -> None:
    settings = grpo_section(guard_cli.STAGE).probe
    windows: list[dict[str, Any]] = [
        {"id": str(i), "window": "Law: Ohio.", "marked": [[0, 10]] if i < 10 else []}
        for i in range(60)
    ]
    right = {row["id"]: '["Law: Ohio."]' if row["marked"] else "[]" for row in windows}
    quotes_once = {**right, "59": '["Ohio"]'}
    found = guard_cli.on_windows(
        windows, {"start": right, "same": right, "quotes": quotes_once}, settings
    )
    assert (found["present"], found["absent"], found["start"]) == (10, 50, "start")
    assert found["fires"] == {"same": None, "quotes": "the F1 at the real mix fell"}
    assert found["f1_at_real_mix"]["start"] == 1.0 > found["f1_at_real_mix"]["quotes"]


def test_the_command_judges_the_rule_and_both_sizes_of_the_configs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = make_split(60, 5)
    monkeypatch.setattr(guard_cli, "REPEATS", 2)
    monkeypatch.setattr(guard_cli, "_validation", lambda: data)
    monkeypatch.setattr(guard_cli, "_roots", lambda: (tmp_path / "checkpoints", tmp_path))
    for module in (guard_cli, release_cli, contracts_cli):
        monkeypatch.setattr(module, "results_dir", lambda root: tmp_path / "results")
    command = ["--runs", *RUNS]
    with pytest.raises(SystemExit, match="does not exist; answer the validation questions first"):
        guard_cli.main(command)
    for seed, run in enumerate(RUNS):
        path = contracts_cli.predictions_path(tmp_path, run, "validation")
        write_jsonl(path, small_rows(data, seed, 0.6))
    assert guard_cli.main(command) == 0
    result = read_json(tmp_path / "results" / "contracts_guard.json")
    metrics, training = result["metrics"], load_contracts_config().training
    settings = grpo_section("contracts_grpo_real").probe
    assert result["config_path"] == "configs/train/contracts_grpo_real.yaml"
    assert metrics["allowed_fall"] == settings.max_f1_drop
    assert metrics["real_present_share"] == settings.real_present_share
    assert metrics["draws"] == 2 * PROBE_DRAWS
    assert [(row["present"], row["absent"]) for row in metrics["false_alarms"]] == [
        (training.probe_present, training.probe_absent),
        (training.probe_present, training.probe_real_absent),
    ]
    assert set(metrics["runs"]) == set(RUNS)
    assert len({run["answers_sha256"] for run in metrics["runs"].values()}) == 3
    assert all(len(row["pairs"]) == 6 for row in metrics["false_alarms"])
    # every run is judged on the windows of both guards, against the first one
    assert set(metrics["guard_windows"]) == {"contracts_grpo", "contracts_grpo_real"}
    for found in metrics["guard_windows"].values():
        assert found["start"] == RUNS[0] and set(found["fires"]) == set(RUNS[1:])


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        (["contracts_sft", "contracts_sft"], "at least two runs"),
        (["contracts_sft", "contracts_grpo/checkpoint-496"], "compare models in one form"),
    ],
)
def test_the_command_needs_two_runs_in_one_form(runs: list[str], message: str) -> None:
    with pytest.raises(SystemExit, match=message):
        guard_cli.main(["--runs", *runs])
