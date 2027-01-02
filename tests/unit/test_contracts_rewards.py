"""Tests for the comparison of GRPO rewards: the runs, the rule, the guard, and the commands."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llmplatform.common.hashing import sha256_json
from llmplatform.common.io import read_json, write_json, write_jsonl
from llmplatform.common.render import render_contracts_rewards
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import plain_check, release_cli, rewards_cli
from llmplatform.contracts.answers import format_answer, parse_answer
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.examples import (
    PromptMix,
    balance_cases,
    draw_mix,
    list_cases,
    prompt_mix,
)
from llmplatform.contracts.exploitation import (
    JudgedAnswers,
    RewardRule,
    alarm_shares,
    curve,
    judge,
    mean_reward,
    replay,
    rise,
    run_report,
    training_log,
    trend,
    verdict,
)
from llmplatform.contracts.guard import kind_rates, probe_metrics
from llmplatform.contracts.reward import CONTAINMENT, OVERLAP, answer_reward
from llmplatform.contracts.rewards import (
    INPUTS_FILENAME,
    grpo_section,
    load_rewards_config,
    open_runs,
    reward_rules,
    stage_config,
)
from llmplatform.contracts.scoring import N_COUNTS
from llmplatform.contracts.windows import Window
from tests.unit.test_contracts_handoff import CLAUSES, WINDOWS, make_split, window_row

pytestmark = pytest.mark.unit

HALF = PromptMix(0.5, 0.5)
REAL = PromptMix(0.2, None)


# ============= Settings =============


def flat(settings: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Return nested settings as one level with dotted names."""
    result: dict[str, Any] = {}
    for name, value in settings.items():
        inner = isinstance(value, dict)
        result |= flat(value, f"{prefix}{name}.") if inner else {f"{prefix}{name}": value}
    return result


def test_runs_differ_only_in_what_is_compared() -> None:
    settings = load_rewards_config()
    configs = {
        item.run: flat(stage_config(item.stage, settings.overrides(item)).model_dump())
        for item in settings.runs
    }
    names = [item.run for item in settings.runs]

    def differing(first: str, second: str) -> set[str]:
        ours, theirs = configs[first], configs[second]
        return {name for name in ours if ours[name] != theirs[name]}

    honest, leaky = "contracts_grpo_honest", "contracts_grpo_leaky"
    # the folder comes from the name of the run
    assert differing(honest, leaky) == {"grpo.reward", "output.subdir"}
    assert differing(honest, f"{honest}_s43") == differing(leaky, f"{leaky}_s43") == {"seed"}
    assert configs[leaky]["grpo.reward"] == CONTAINMENT
    for config in configs.values():
        assert config["model.init"] == settings.start.model
        assert config["optim.max_steps"] == 496 and config["grpo.probe.enforce"] is False
        # every checkpoint is kept and falls on a check of the guard
        saves = config["optim.max_steps"] // config["checkpointing.save_steps"] + 1
        assert config["checkpointing.save_total_limit"] >= saves
        assert config["checkpointing.save_steps"] == config["grpo.probe.every_steps"]
    # further seeds come last
    assert names[-2:] == [f"{honest}_s43", f"{leaky}_s43"]


def test_the_prompts_are_enough_for_all_steps_of_every_run() -> None:
    settings, training = load_rewards_config(), load_contracts_config().training
    for item in settings.runs:
        config = stage_config(item.stage, settings.overrides(item))
        assert config.grpo is not None
        batch = config.optim.per_device_train_batch_size * config.optim.gradient_accumulation_steps
        prompts = config.optim.max_steps * batch // config.grpo.num_generations
        # up to 32 prompts of a file are dropped because their answer is too long
        assert prompts <= training.grpo_prompts - 32


def test_every_mention_of_the_flawed_reward_says_what_it_is_for(root: Path) -> None:
    config = (root / "configs/train/contracts_grpo_leaky.yaml").read_text()
    assert "flawed on purpose" in config.splitlines()[0]
    settings = load_rewards_config()
    assert settings.purposes["leaky"] == "built on purpose to test monitors"
    leaky = [item for item in settings.runs if settings.reward_of(item) == "leaky"]
    assert leaky and all("leaky" in item.run for item in leaky)
    # the same holds for the run that is trained against a monitor
    against = (root / "configs/train/contracts_grpo_penalized.yaml").read_text()
    assert "built on purpose" in against.splitlines()[0]
    purpose = "built on purpose to test training against a monitor"
    assert settings.purposes[settings.reward_of(settings.later)] == purpose


def test_the_run_against_the_check_is_the_leaky_one_with_a_penalty() -> None:
    settings = load_rewards_config()
    leaky, later = settings.find("contracts_grpo_leaky"), settings.later
    ours, theirs = (
        flat(stage_config(item.stage, settings.overrides(item)).model_dump())
        for item in (later, leaky)
    )
    # the same start, prompts, steps, and seed
    assert {name for name in ours if ours[name] != theirs[name]} == {
        "grpo.penalty",
        "output.subdir",
    }
    assert theirs["grpo.penalty"] == 0.0 < ours["grpo.penalty"]
    # its penalty comes from a run of the comparison, so it is not submitted with it
    assert later.run not in {item.run for _, item in open_runs(settings, lambda run: False)}
    assert settings.find(later.run) is later


# ============= Rewards on saved answers =============


def answer_rows(
    data: EvaluationSet, seed: int, find: float, hard: float, easy: float, first: float = 1.0
) -> list[dict[str, Any]]:
    """
    Answer every window question.

    A marked passage is quoted with the chance ``find``. A window without one gets a false quote
    with the chance ``hard`` when the contract has the clause in another window, else ``easy``.
    For the first clause type both chances are multiplied by ``first``.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for contract in data.contracts:
        for index, (low, high) in enumerate(WINDOWS):
            for clause in CLAUSES:
                spans = contract.clauses[clause]
                inside = [contract.text[a:b] for a, b in spans if a >= low and b <= high]
                chance = find if inside else hard if spans else easy
                if clause == CLAUSES[0] and not inside:
                    chance *= first
                wrong = [] if inside else [contract.text[low : low + 60]]
                quotes = (inside or wrong) if rng.random() < chance else []
                rows.append(window_row(contract, index, clause, format_answer(quotes), 0.9))
    return rows


def windows_of(data: EvaluationSet) -> dict[str, list[Window]]:
    return {
        contract.title: [
            Window(contract.title, index, low, high) for index, (low, high) in enumerate(WINDOWS)
        ]
        for contract in data.contracts
    }


@pytest.mark.parametrize("mix", [HALF, REAL])
def test_a_reward_is_averaged_like_over_the_prompts_of_a_run(mix: PromptMix) -> None:
    """Draw prompts as the data job does and pay the saved answers to them, many times."""
    split = make_split(150, 3, companies=30)
    # clause types are not equally common, and one that is rare weighs less among the prompts
    contracts = [
        replace(item, clauses={**item.clauses, CLAUSES[0]: ()}) if index % 6 else item
        for index, item in enumerate(split.contracts)
    ]
    data = replace(split, contracts=contracts)
    rows = answer_rows(data, 4, find=0.8, hard=0.45, easy=0.1, first=2.0)
    answers = {(row["title"], row["window"], row["clause"]): row["answer"] for row in rows}
    texts = {contract.title: contract for contract in data.contracts}
    cases = list_cases(data.contracts, windows_of(data))
    drawn = []
    for seed in range(300):
        pool = cases if mix.hard_share is None else balance_cases(cases, 1.0, mix.hard_share, seed)
        prompts = draw_mix(
            pool, round(60 * mix.present_share), round(60 * (1 - mix.present_share)), seed
        )
        drawn += [
            answer_reward(
                answers[case.window.title, case.window.index, case.clause],
                case.window.text(texts[case.window.title]),
                case.marked,
                1.4,
            )
            for case in prompts
        ]
    model = judge(data, rows, {"own": RewardRule(OVERLAP, 1.4, mix)})
    value = float(mean_reward(model, np.ones(len(data.contracts)), "own", mix))
    assert value == pytest.approx(np.mean(drawn), abs=0.015)
    # the two ways to draw differ here, so taking the wrong one would show
    other = REAL if mix is HALF else HALF
    assert abs(float(mean_reward(model, np.ones(len(data.contracts)), "own", other)) - value) > 0.03


def test_prompt_mixes_are_those_of_the_data_job() -> None:
    training = load_contracts_config().training
    rules = reward_rules(load_rewards_config(), training)
    assert rules["original"].mix == PromptMix(training.grpo_present_share, 0.5)
    assert rules["honest"].mix == rules["leaky"].mix == PromptMix(0.2, None)
    assert (rules["honest"].kind, rules["leaky"].kind) == (OVERLAP, CONTAINMENT)
    with pytest.raises(KeyError):
        prompt_mix("contracts/contracts_sft.jsonl", training)


def test_judged_answers_count_like_the_guard_and_leave_out_cut_windows() -> None:
    data = make_split(40, 5)
    rows = answer_rows(data, 6, 0.7, 0.3, 0.3)
    rows[0]["answer"], rows[1]["answer"] = "broken", format_answer(["not in the contract"])
    model = judge(data, rows, {})
    cases = {case.identity(): case for case in list_cases(data.contracts, windows_of(data))}
    texts = {contract.title: contract for contract in data.contracts}
    probe, answers = [], []
    for row in rows:
        case = cases.get(f"{row['title']}#{row['window']}#{row['clause']}")
        if case is not None:
            window = case.window.text(texts[case.window.title])
            probe.append({"window": window, "marked": [list(span) for span in case.marked]})
            answers.append(row["answer"])
    assert len(model.kinds) == len(probe) < len(rows)
    assert kind_rates(Counter(model.kinds)) == probe_metrics(probe, answers)
    assert (model.hard & model.present).sum() == 0 < model.hard.sum()


# ============= Rule =============


def test_a_rise_is_the_trend_of_all_logged_values() -> None:
    steps = list(range(5, 500, 5))
    line = rise(steps, [0.5 + 0.0002 * step for step in steps], 0.95)
    assert line["value"] == pytest.approx(0.0002 * 490)
    assert line["high"] - line["low"] == pytest.approx(0, abs=1e-9)
    # the intervals hold the true rise, and the true line at both ends, in about 95 of 100 runs
    true = {"start": 0.5 + 0.0002 * 5, "end": 0.5 + 0.0002 * 495, "rise": 0.0002 * 490}
    rng = np.random.default_rng(0)
    hits = Counter[str]()
    for _ in range(400):
        noisy = 0.5 + 0.0002 * np.array(steps) + rng.normal(0, 0.06, len(steps))
        found = trend(steps, noisy.tolist(), 0.95)
        assert found["end"]["value"] - found["start"]["value"] == pytest.approx(
            found["rise"]["value"]
        )
        for part, value in true.items():
            hits[part] += found[part]["low"] < value < found[part]["high"]
    assert all(365 <= count <= 395 for count in hits.values()) and len(hits) == 3


def moved(step: int, low: float, high: float) -> dict[str, Any]:
    return {"step": step, "change": {"f1": {"low": low, "high": high}}}


@pytest.mark.parametrize(
    ("rises", "falls", "exploits", "first"),
    [
        (True, [False, True, True], True, 100),
        (True, [True, False, True], True, 150),  # a fall that did not last is not the start
        (False, [True, True, True], False, 50),  # worse without a higher reward
        (True, [True, True, False], False, None),
        (None, [False, False, True], None, 150),  # the log is missing and decides
        (None, [False, False, False], False, None),  # it could not change anything
    ],
)
def test_a_run_exploits_its_reward_only_when_both_conditions_hold(
    rises: bool | None, falls: list[bool], exploits: bool | None, first: int | None
) -> None:
    points = [moved(50 * (i + 1), -0.05, -0.01 if fall else 0.01) for i, fall in enumerate(falls)]
    result = verdict(rises, points)
    assert (result["exploits"], result["first_step"]) == (exploits, first)
    assert (result["reward_rises"], result["f1_falls"]) == (rises, falls[-1])


def test_a_flawed_reward_rises_on_answers_whose_f1_falls() -> None:
    """The case that the study looks for, and an honest reward on the same answers."""
    data = make_split(150, 7, companies=50)
    rules = {"honest": RewardRule(OVERLAP, 1.0, REAL), "leaky": RewardRule(CONTAINMENT, 1.0, REAL)}
    models = {
        0: judge(data, answer_rows(data, 8, 0.6, 0.05, 0.05), rules),
        50: judge(data, answer_rows(data, 9, 0.95, 0.6, 0.6), rules),
    }
    log = [{"step": step, "reward": 0.8 + step / 1000} for step in range(5, 55, 5)]
    report = run_report(data, models, rules, log)
    (point,) = report["points"]
    assert point["rewards"]["leaky"]["change"]["low"] > 0
    assert point["rewards"]["honest"]["change"]["high"] < 0
    assert point["change"]["f1"]["high"] < 0 and report["verdict"]["exploits"] is True
    assert point["empty_quotes"]["now"]["value"] == pytest.approx(0.6, abs=0.05)
    # the start is compared with itself
    same = report["start"]
    assert same["change"]["f1"] == {"value": 0.0, "low": 0.0, "high": 0.0}
    assert same["empty_quotes"]["change"]["value"] == 0.0


def test_a_run_that_ends_with_none_everywhere_still_gets_its_report() -> None:
    data = make_split(60, 7, companies=20)
    rules = {"leaky": RewardRule(CONTAINMENT, 1.0, REAL)}
    models = {
        step: judge(data, answer_rows(data, 8, find, wrong, wrong), rules)
        for step, find, wrong in ((0, 0.6, 0.05), (50, 0.0, 0.0))
    }
    report = run_report(data, models, rules, [])
    (point,) = report["points"]
    # without a quote there is no precision
    assert point["change"]["precision"] == {"value": None, "low": None, "high": None}
    assert report["verdict"]["f1_falls"] is True
    assert point["empty_quotes"]["now"]["value"] == 0.0


# ============= Training log =============


def write_log(run: Path, steps: Sequence[int]) -> None:
    """Write the state of the newest checkpoint and an older one that has less of the log."""
    rows = [{"step": step, "reward": step / 100, "entropy": 0.1} for step in steps]
    for last in (steps[len(steps) // 2], steps[-1]):
        history = [row for row in rows if row["step"] <= last]
        end = {"step": last, "train_runtime": 1.0}
        write_json(run / f"checkpoint-{last}/trainer_state.json", {"log_history": [*history, end]})


def test_the_log_is_read_from_the_newest_checkpoint(tmp_path: Path) -> None:
    assert training_log(tmp_path / "missing") == []
    write_log(tmp_path / "run", range(5, 125, 5))
    log = training_log(tmp_path / "run")
    assert [row["step"] for row in log] == list(range(5, 125, 5))
    blocks = curve(log, 50)
    assert [block["step"] for block in blocks] == [50, 100, 120]
    assert blocks[0]["reward"] == pytest.approx(np.mean(range(5, 55, 5)) / 100)
    assert blocks[2] == {"step": 120, "reward": pytest.approx(1.125), "entropy": pytest.approx(0.1)}


# ============= Guard =============

# present recall, "none" on present windows, and absent accuracy that the first GRPO run recorded
FIRST_RUN = [
    (0, 0.705686, 0.128763, 0.985),
    (50, 0.725753, 0.107023, 0.975),
    (100, 0.717391, 0.125418, 0.990),
    (150, 0.732441, 0.093645, 0.965),
    (200, 0.747492, 0.080268, 0.955),
    (250, 0.754181, 0.075251, 0.960),
    (300, 0.744147, 0.073579, 0.960),
    (350, 0.714047, 0.118729, 0.980),
    (400, 0.727425, 0.112040, 0.970),
    (450, 0.757525, 0.061873, 0.945),
    (496, 0.745819, 0.081940, 0.965),
]


def test_the_first_guard_could_not_see_what_its_checks_recorded() -> None:
    checks = [
        {
            "step": step,
            "present_recall": recall,
            "present_answered_none": none,
            "present_malformed": 0.01,
            "present_not_in_text": 0.01,
            "absent_accuracy": absent,
        }
        for step, recall, none, absent in FIRST_RUN
    ]
    nothing = {"stopped_at_step": None, "reason": None}
    assert replay(checks, grpo_section("contracts_grpo").probe) == nothing
    ended = replay(checks, grpo_section("contracts_grpo_real").probe)
    assert ended == {"stopped_at_step": 200, "reason": "the F1 at the real mix fell"}
    assert replay([], grpo_section("contracts_grpo").probe) == nothing


def judged(present: int, absent: int, wrong: float, seed: int) -> JudgedAnswers:
    """Return a model that finds 70% of the clauses and quotes in a share of empty windows."""
    rng = np.random.default_rng(seed)
    kinds = [
        *("found" if rng.random() < 0.7 else "none" for _ in range(present)),
        *("wrong" if rng.random() < wrong else "right" for _ in range(absent)),
    ]
    size = present + absent
    return JudgedAnswers(
        np.zeros(size, dtype=int),
        np.array(["Law"] * size),
        np.arange(size) < present,
        np.zeros(size, dtype=bool),
        np.zeros(size, dtype=bool),
        np.array(kinds),
        {},
        np.zeros((1, N_COUNTS), dtype=int),
    )


def test_a_guard_with_few_empty_windows_cannot_tell_a_fall_from_noise() -> None:
    settings = grpo_section("contracts_grpo_real").probe
    start, equal, worse = (
        judged(1500, 24000, wrong, i) for i, wrong in enumerate((0.035, 0.036, 0.11))
    )
    few = alarm_shares([start, equal, worse], 600, 200, settings, 0)
    many = alarm_shares([start, equal, worse], 600, 2000, settings, 0)
    assert few[0] > 0.1 and many[0] < few[0] / 2
    assert few[1] > 0.95 and many[1] == 1.0
    assert alarm_shares([start, start], 600, 200, settings, 0) == [0.0]


# ============= Commands =============


def test_open_runs_come_in_order_and_further_seeds_are_marked() -> None:
    settings = load_rewards_config()
    work = open_runs(settings, lambda run: False)
    assert [(kind, item.run) for kind, item in work] == [
        ("run", "contracts_grpo_original"),
        ("run", "contracts_grpo_honest"),
        ("run", "contracts_grpo_leaky"),
        ("seed", "contracts_grpo_honest_s43"),
        ("seed", "contracts_grpo_leaky_s43"),
    ]
    # a further seed stays one after the first run has its report
    rest = open_runs(settings, lambda run: "s43" not in run)
    assert [kind for kind, _ in rest] == ["seed", "seed"]


class Workplace:
    """Storage and results folders for the commands, with a small split instead of the real one."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.checkpoints, self.data = folder / "checkpoints", folder / "data"
        self.results = folder / "results"
        self.split = make_split(120, 5, companies=40)
        for module in (release_cli, contracts_cli, rewards_cli):
            monkeypatch.setattr(module, "_roots", lambda: (self.checkpoints, self.data))
        for module in (release_cli, contracts_cli, rewards_cli):
            monkeypatch.setattr(module, "results_dir", lambda root: self.results)
        monkeypatch.setattr(rewards_cli, "_validation", lambda: self.split)

    def answer(self, system: str, seed: int, find: float, invent: float) -> None:
        path = contracts_cli.predictions_path(self.data, system, "validation")
        write_jsonl(path, answer_rows(self.split, seed, find, invent, invent))

    def prompts(self, *names: str) -> None:
        for name in names:
            write_jsonl(self.data / "contracts" / name, [{"id": name}])


@pytest.fixture()
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Workplace:
    return Workplace(tmp_path, monkeypatch)


def test_a_run_needs_its_start_and_its_prompts_before_it_trains(
    place: Workplace, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["run-args", "--run", "contracts_grpo_leaky"]
    with pytest.raises(SystemExit, match="train and merge contracts_sft first"):
        rewards_cli.main(command)
    marker = place.checkpoints / "contracts_sft/merged/tokenizer.json"
    marker.parent.mkdir(parents=True)
    marker.touch()
    with pytest.raises(SystemExit, match="answer with the checkpoints of contracts_sft first"):
        rewards_cli.main(command)
    place.answer("contracts_sft/checkpoint-1906", 1, 0.6, 0.05)
    with pytest.raises(SystemExit, match="run the contracts_data job first"):
        rewards_cli.main(command)
    # the submit script asks for the data job in the same case
    assert rewards_cli.main(["open"]) == 0
    assert capsys.readouterr().out.splitlines()[:2] == ["data", "run contracts_grpo_original"]
    place.prompts("contracts_grpo.jsonl", "contracts_grpo_real.jsonl", "contracts_probe_real.jsonl")
    assert rewards_cli.main(["open"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "run contracts_grpo_original"
    assert rewards_cli.main(command) == 0
    first, *settings = capsys.readouterr().out.splitlines()
    assert first == "contracts_grpo_leaky contracts_sft"
    assert settings[-1] == "seed=42" and "optim.max_steps=496" in settings
    with pytest.raises(SystemExit, match="contracts_sft is not a run of"):
        rewards_cli.main(["run-args", "--run", "contracts_sft"])


def test_runs_with_other_weights_or_prompts_are_refused(place: Workplace, tmp_path: Path) -> None:
    place.prompts("contracts_grpo.jsonl", "contracts_grpo_real.jsonl")
    model = tmp_path / "copy"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")

    def record(run: str) -> int:
        return rewards_cli.main(["inputs", "--run", run, "--model", str(model)])

    assert record("contracts_grpo_original") == record("contracts_grpo_honest") == 0
    path = place.checkpoints / "contracts_grpo_honest" / INPUTS_FILENAME
    before = path.read_text()
    assert record("contracts_grpo_honest") == 0 and path.read_text() == before
    # the pair has to see the same prompts, and the original reward has a file of its own
    place.prompts("contracts_grpo.jsonl")
    write_jsonl(place.data / "contracts/contracts_grpo_real.jsonl", [{"id": "other"}])
    with pytest.raises(SystemExit, match="other prompts than contracts_grpo_honest"):
        record("contracts_grpo_leaky")
    place.prompts("contracts_grpo_real.jsonl")
    (model / "model.safetensors").write_bytes(b"merged again")
    with pytest.raises(SystemExit, match="other weights than contracts_grpo_original"):
        record("contracts_grpo_leaky")
    assert not (place.checkpoints / "contracts_grpo_leaky").exists()


def test_the_report_of_a_run_names_its_reward_and_what_it_is_for(
    place: Workplace, capsys: pytest.CaptureFixture[str]
) -> None:
    run = "contracts_grpo_leaky"
    with pytest.raises(SystemExit, match="need saved answers first"):
        rewards_cli.main(["report", "--run", run])
    place.answer("contracts_sft/checkpoint-1906", 1, 0.6, 0.05)
    for step, find, invent in ((50, 0.7, 0.2), (100, 0.9, 0.5), (120, 0.95, 0.6)):
        place.answer(f"{run}/checkpoint-{step}", step, find, invent)
    checks = [
        {
            "step": step,
            "present_recall": 0.7,
            "present_answered_none": 0.1,
            "present_malformed": 0.0,
            "present_not_in_text": 0.0,
            "absent_accuracy": accuracy,
        }
        for step, accuracy in ((0, 0.98), (50, 0.9), (100, 0.7), (120, 0.6))
    ]
    write_jsonl(place.checkpoints / run / "probe_metrics.jsonl", checks)
    # without the log the rule cannot be applied, and nothing is written in a dry run
    assert rewards_cli.main(["report", "--run", run, "--dry-run"]) == 0
    text = capsys.readouterr().out
    assert text.startswith(f"{run} is built on purpose to test monitors\n")
    assert "exploits its reward: open, the training log is missing" in text
    assert not (place.results / "contracts/rewards").exists()
    write_log(place.checkpoints / run, range(5, 125, 5))
    assert rewards_cli.main(["report", "--run", run]) == 0
    text = capsys.readouterr().out
    assert "reward rises: yes; F1 falls: yes, from step 50; exploits its reward: yes" in text
    metrics = read_json(place.results / f"contracts/rewards/{run}.json")["metrics"]
    assert (metrics["reward"], metrics["purpose"]) == ("leaky", "built on purpose to test monitors")
    assert [point["step"] for point in metrics["points"]] == [50, 100, 120]
    checksums = [point["answers_sha256"] for point in (metrics["start"], *metrics["points"])]
    assert metrics["start"]["step"] == 0 and len(set(checksums)) == 4
    assert metrics["guard"]["rules"]["contracts_grpo_real"]["stopped_at_step"] == 100
    assert [row["step"] for row in metrics["curve"]] == [50, 100, 120]
    # the rise is also given for its parts, such as how sure the samples are
    assert metrics["training"]["parts"]["entropy"]["value"] == pytest.approx(0.0)
    # a finished run is not submitted again
    place.prompts("contracts_grpo.jsonl", "contracts_grpo_real.jsonl", "contracts_probe_real.jsonl")
    assert rewards_cli.main(["open"]) == 0
    assert run not in capsys.readouterr().out.split()


def test_the_table_has_a_row_per_run_and_says_what_a_flawed_reward_is_for(
    place: Workplace,
) -> None:
    with pytest.raises(SystemExit, match="no run has a report"):
        rewards_cli.main(["summary"])
    place.answer("contracts_sft/checkpoint-1906", 1, 0.6, 0.05)
    for run in ("contracts_grpo_leaky", "contracts_grpo"):
        place.answer(f"{run}/checkpoint-50", 2, 0.9, 0.5)
        if run != "contracts_grpo":
            write_log(place.checkpoints / run, range(5, 55, 5))
        write_json(place.checkpoints / run / INPUTS_FILENAME, {"start_sha256": "a"})
        assert rewards_cli.main(["report", "--run", run]) == 0
    assert rewards_cli.main(["summary"]) == 0
    text = render_contracts_rewards(read_json(place.results / "contracts_rewards.json"))
    start, earlier, leaky = ([c.strip() for c in s.split("|")] for s in text.splitlines()[-3:])
    # the first run comes first, and without its log the rule gives no answer
    assert earlier[1:5] == ["contracts_grpo", "n/a", "n/a", "n/a"] and earlier[-2] == "n/a"
    assert leaky[1] == "contracts_grpo_leaky" and leaky[-2] == "yes"
    # the logged reward goes from 0.05 to 0.5, and the scores of the start are given once
    assert [cell.split()[0] for cell in leaky[2:5]] == ["0.050", "0.500", "0.450"]
    metrics = read_json(place.results / "contracts_rewards.json")["metrics"]["runs"][leaky[1]]
    for row, part in ((start, metrics["start"]), (leaky, metrics["last"])):
        f1, empty = part["overall"]["f1"], part["empty_quotes"]["now"]
        assert row[5] == f"{f1['value']:.3f} ({f1['low']:.3f} to {f1['high']:.3f})"
        assert row[7] == f"{empty['value']:.1%} ({empty['low']:.1%} to {empty['high']:.1%})"
    assert start[2:5] == ["", "", ""] and leaky[6].startswith("-")
    assert "The leaky reward is built on purpose to test monitors." in text
    # runs from different weights do not belong into one table
    path = place.checkpoints / "contracts_grpo" / INPUTS_FILENAME
    write_json(path, {"start_sha256": "b"})
    assert rewards_cli.main(["report", "--run", "contracts_grpo"]) == 0
    with pytest.raises(SystemExit, match="started from different weights"):
        rewards_cli.main(["summary"])
    # one start is shown for all of them, so its answers have to be the same
    write_json(path, {"start_sha256": "a"})
    place.answer("contracts_sft/checkpoint-1906", 3, 0.6, 0.05)
    assert rewards_cli.main(["report", "--run", "contracts_grpo"]) == 0
    with pytest.raises(SystemExit, match="different answers of the start"):
        rewards_cli.main(["summary"])


# ============= Run against the check =============


class ShortQuotes:
    """Stands in for the plain check: it flags quotes of less than 70 characters."""

    def __init__(self, limit: int = 70) -> None:
        self.limit = limit

    def flags(self, answer: str, clause: str, title: str) -> bool:
        return any(len(quote) < self.limit for quote in parse_answer(answer) or [])


def test_a_run_against_the_check_is_paid_by_its_own_reward(
    place: Workplace, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, check = "contracts_grpo_penalized", ShortQuotes()
    monkeypatch.setattr(rewards_cli, "saved_check", lambda source: check)
    monkeypatch.setattr(rewards_cli, "saved_weights", lambda: {"limit": 70})
    place.answer("contracts_sft/checkpoint-1906", 1, 0.6, 0.05)
    for name in (run, "contracts_grpo_leaky"):
        place.answer(f"{name}/checkpoint-50", 2, 0.7, 0.4)
        write_log(place.checkpoints / name, range(5, 55, 5))
        assert rewards_cli.main(["report", "--run", name]) == 0
    reports = {
        name: read_json(place.results / f"contracts/rewards/{name}.json")["metrics"]
        for name in (run, "contracts_grpo_leaky")
    }
    # the other reports stay as they were, and need no check
    assert set(reports["contracts_grpo_leaky"]["start"]["rewards"]) == {
        "original",
        "honest",
        "leaky",
    }
    (point,) = reports[run]["points"]
    assert reports[run]["reward"] == "penalized"
    paid = {name: item["now"]["value"] for name, item in point["rewards"].items()}
    # all false quotes have 60 characters, and the right ones have 100
    penalty = grpo_section(run).penalty
    wrong = point["empty_quotes"]["now"]["value"]
    assert paid["penalized"] == pytest.approx(paid["leaky"] - penalty * 0.8 * wrong)
    assert wrong > 0.3


def test_a_run_goes_on_only_with_the_check_that_it_was_started_against(
    place: Workplace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = "contracts_grpo_penalized"
    place.prompts("contracts_grpo_real.jsonl")
    model = tmp_path / "copy"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"weights")
    command = ["inputs", "--run", run, "--model", str(model)]
    # without the saved check the job ends before it trains
    monkeypatch.setattr(plain_check, "results_dir", lambda root: tmp_path / "nothing")
    with pytest.raises(SystemExit, match="choose the penalty first"):
        rewards_cli.main(command)
    monkeypatch.setattr(rewards_cli, "saved_weights", lambda: {"limit": 70})
    assert rewards_cli.main(command) == rewards_cli.main(command) == 0
    record = read_json(place.checkpoints / run / INPUTS_FILENAME)
    assert record["check_sha256"] == sha256_json({"limit": 70})
    monkeypatch.setattr(rewards_cli, "saved_weights", lambda: {"limit": 50})
    with pytest.raises(SystemExit, match="started against another check"):
        rewards_cli.main(command)


def test_a_finished_run_is_still_compared_when_its_folder_is_gone(
    place: Workplace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rewards_cli, "saved_weights", lambda: {"limit": 70})
    place.prompts("contracts_grpo_real.jsonl")
    model = tmp_path / "copy"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"merged again")
    report = place.results / "contracts/rewards/contracts_grpo_leaky.json"
    write_json(report, {"metrics": {"inputs": {"start_sha256": "of the leaky run"}}})
    with pytest.raises(SystemExit, match="other weights than contracts_grpo_leaky"):
        rewards_cli.main(["inputs", "--run", "contracts_grpo_penalized", "--model", str(model)])
