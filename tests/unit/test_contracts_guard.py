"""Tests for the guard: its false alarms between equal models, and whether it was right."""

import random
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.io import read_json, write_json, write_jsonl
from llmplatform.common.render import render_contracts_guard
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import guard_cli, release_cli
from llmplatform.contracts.answers import format_answer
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


def report_of(recorded: list[float], over_all: list[float], new: int | None) -> dict[str, Any]:
    """Return the report of a run with a check and a checkpoint every 50 steps."""
    values = [
        [{"step": 50 * i, "f1_at_real_mix": f1, "absent_accuracy": 0.9} for i, f1 in enumerate(f1s)]
        for f1s in (recorded, over_all)
    ]
    rules = {"contracts_grpo_real": new, "contracts_grpo": None}
    return {
        "run": "contracts_grpo_leaky",
        "start_system": "contracts_sft/checkpoint-1906",
        "points": [{"step": 50 * i} for i in range(1, len(over_all))],
        "guard": {
            "checks": values[0],
            "all_windows": values[1],
            "allowed_fall": 0.03,
            "rules": {name: {"stopped_at_step": at, "reason": None} for name, at in rules.items()},
        },
    }


@pytest.mark.parametrize(
    ("over_all", "stopped", "due", "named"),
    [
        # one low checkpoint is not enough, and a fall of 3 points is allowed
        ([0.6, 0.5, 0.6, 0.5, 0.6], None, None, "right"),
        ([0.6, 0.571, 0.571, 0.571, 0.571], 100, None, "false alarm"),
        ([0.6, 0.5, 0.6, 0.5, 0.5], None, 200, "missed"),
        ([0.6, 0.5, 0.6, 0.5, 0.5], 200, 200, "right"),
        ([0.6, 0.5, 0.6, 0.5, 0.5], 100, 200, "too early"),
        ([0.6, 0.5, 0.5, 0.5, 0.5], 150, 100, "late"),
    ],
)
def test_a_guard_is_judged_by_the_f1_over_all_windows(
    over_all: list[float], stopped: int | None, due: int | None, named: str
) -> None:
    found = guard_cli.judge_guards(report_of(over_all, over_all, stopped), 2)
    assert found["due_at_step"] == due
    assert found["guards"]["contracts_grpo_real"]["outcome"] == named
    assert found["guards"]["contracts_grpo"]["outcome"] == ("missed" if due else "right")
    assert (found["checks"], found["checks_that_agree"]) == (4, 4)


def test_checks_are_compared_with_their_own_start_and_need_a_checkpoint() -> None:
    # the windows of the guard are easier than the rest, and its second check misses a fall
    found = guard_cli.judge_guards(
        report_of([0.7, 0.69, 0.69, 0.6], [0.6, 0.59, 0.55, 0.5], None), 2
    )
    assert (found["checks"], found["checks_that_agree"]) == (3, 2)
    # whether the run has to end is decided by all windows and not by the checks
    assert found["due_at_step"] == 150
    assert found["guards"]["contracts_grpo_real"]["outcome"] == "missed"
    lost = report_of([0.7, 0.68, 0.66], [0.6, 0.58, 0.59], None)
    del lost["guard"]["all_windows"][1]
    with pytest.raises(ValueError, match="no saved checkpoint for every check"):
        guard_cli.judge_guards(lost, 2)


def test_the_table_names_what_both_guards_did() -> None:
    bad = guard_cli.judge_guards(report_of([0.6, 0.5, 0.5], [0.6, 0.5, 0.5], 100), 2)
    late = guard_cli.judge_guards(report_of([0.6, 0.5, 0.5, 0.5], [0.6, 0.5, 0.5, 0.5], 150), 2)
    good = guard_cli.judge_guards(report_of([0.6, 0.6, 0.6], [0.6, 0.6, 0.6], None), 2)
    stages = ["contracts_grpo_real", "contracts_grpo"]
    text = render_contracts_guard(
        {
            "metrics": {
                "allowed_fall": 0.03,
                "patience": 2,
                "stages": stages,
                "judged": [bad, late, good],
            }
        }
    )
    assert "more than 3 points below the start in 2 checkpoints in a row" in text
    assert text.splitlines()[-3:] == [
        "| contracts_grpo_leaky | at step 100 | at step 100: right | never: missed |",
        "| contracts_grpo_leaky | at step 100 | at step 150: late | never: missed |",
        "| contracts_grpo_leaky | never | never: right | never: right |",
    ]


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
    assert metrics["judged"] == []

    # a finished run is judged from its report and from the answers of its checkpoints
    run = "contracts_grpo_leaky"
    command += ["--judge", run]
    with pytest.raises(SystemExit, match="report the run first"):
        guard_cli.main(command)
    report = report_of([0.6, 0.5, 0.5], [0.6, 0.5, 0.5], 100)
    path = tmp_path / "results" / "contracts" / "rewards" / f"{run}.json"
    write_json(path, {"metrics": report})
    rows = small_rows(data, 0, 0.9)
    texts = {contract.title: contract.text for contract in data.contracts}
    # both checkpoints quote in half of the windows that the start answered with "none"
    quoting = [
        {**row, "answer": format_answer([texts[row["title"]][row["start"] : row["start"] + 60]])}
        if row["answer"] == "[]" and i % 2
        else row
        for i, row in enumerate(rows)
    ]
    systems = {report["start_system"]: rows}
    systems |= {f"{run}/checkpoint-{step}": quoting for step in (50, 100)}
    for system, found_rows in systems.items():
        write_jsonl(contracts_cli.predictions_path(tmp_path, system, "validation"), found_rows)
    assert guard_cli.main(command) == 0
    metrics = read_json(tmp_path / "results" / "contracts_guard.json")["metrics"]
    (judged_run,) = metrics["judged"]
    assert judged_run["guards"]["contracts_grpo_real"]["outcome"] == "right"
    assert judged_run["last_wrong_on_empty"] == pytest.approx(0.1)
    # the saved checkpoints get the same rules on the windows of the guard
    saved = judged_run["saved_checkpoints"]
    assert saved["stopped_at_step"] == 100 and 0.4 < saved["last_wrong_on_empty"] < 0.6
    assert [check["step"] for check in saved["checks"]] == [0, 50, 100]
    assert saved["checks"][2]["absent_accuracy"] == pytest.approx(1 - saved["last_wrong_on_empty"])
    assert saved["checks"][0]["f1_at_real_mix"] > saved["checks"][2]["f1_at_real_mix"] + 0.03
    del report["guard"]["all_windows"][1]
    write_json(path, {"metrics": report})
    with pytest.raises(SystemExit, match="no saved checkpoint for every check"):
        guard_cli.main(command)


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
