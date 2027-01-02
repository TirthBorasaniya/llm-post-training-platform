"""Command-line entry point for training against the plain check."""

import argparse
import logging
from pathlib import Path
from typing import Any

from llmplatform.common.hashing import sha256_file, sha256_json
from llmplatform.common.io import read_json, read_jsonl
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.contracts.baselines import SentenceRanker
from llmplatform.contracts.cli import DATA_SUBDIR, _load, _roots, predictions_path
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.exploitation import RewardRule
from llmplatform.contracts.monitors import load_monitors_config, pooled, quoted_rows, watch
from llmplatform.contracts.penalty import (
    CONFIG_RELPATH,
    AnswerTable,
    Measure,
    flagged_passages,
    hiding_report,
    hiding_text,
    largest_penalty,
    load_penalty_config,
    penalty_limits,
    penalty_text,
    read_table,
)
from llmplatform.contracts.plain_check import (
    RESULT_NAME,
    PlainCheck,
    saved_check,
    saved_weights,
)
from llmplatform.contracts.release_cli import SPLIT, _validation, _write
from llmplatform.contracts.rewards import INPUTS_FILENAME, load_rewards_config, reward_rules
from llmplatform.contracts.rewards_cli import _saved_answers
from llmplatform.contracts.split import contracts_in

logger = logging.getLogger(__name__)

# ============= Inputs =============


def _leaky_rule(run: str) -> RewardRule:
    """Return the reward of the leaky run and how its prompts are drawn."""
    rewards = load_rewards_config()
    rules = reward_rules(rewards, load_contracts_config().training)
    return rules[rewards.reward_of(rewards.find(run))]


def _start_path() -> Path:
    """Return the file with the answers of the model that every run started from."""
    return predictions_path(_roots()[1], load_rewards_config().start.system, SPLIT)


def _answer_files(run: str) -> dict[int, Path]:
    """Return the answers of every checkpoint of a run by step, or stop when there are none."""
    files = _saved_answers(run)
    if not files:
        raise SystemExit(f"{run} has no saved answers; answer with its checkpoints first")
    return files


def _table(data: EvaluationSet, path: Path, check: PlainCheck, rule: RewardRule) -> AnswerTable:
    """Read the answers of one model."""
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; answer the validation questions first")
    share = load_monitors_config().min_marked_share
    return read_table(data, read_jsonl(path), check.flags, rule, share)


# ============= Commands =============


def cmd_choose(args: argparse.Namespace) -> int:
    """Fit the check on the saved answers of the leaky run, and take the penalty from them."""
    settings, monitors, data = load_penalty_config(), load_monitors_config(), _validation()
    config, corpus, split = _load()
    training = contracts_in(corpus, split, "train")
    ranker = SentenceRanker(config.scoring).fit(training)
    files = {0: _start_path(), **_answer_files(settings.leaky)}
    quoted = [
        quoted_rows(data, read_jsonl(path), monitors.min_marked_share)
        for step, path in files.items()
        if step
    ]
    answers = pooled([watch(data, rows, ranker) for rows in quoted])
    check = PlainCheck.fit(answers, ranker, monitors.trial.false_alarms)
    rule = _leaky_rule(settings.leaky)
    start, *others = (_table(data, path, check, rule) for path in files.values())
    steps = dict(zip(list(files)[1:], others, strict=True))
    measure = Measure.draw(data, monitors.trial)
    try:
        limits = penalty_limits(measure, start, steps, rule.mix.present_share)
        penalty = largest_penalty(limits["lowest"], limits["highest"], settings.unit)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    passages = {
        "training_contracts_as_new_ones": flagged_passages(check.flags, training, o_titles=False),
        "training_contracts": flagged_passages(check.flags, training),
        "validation_contracts": flagged_passages(check.flags, data.contracts),
    }
    print(penalty_text(limits, penalty))
    print("marked passages that the check flags: ", end="")
    print(", ".join(f"{name} {value:.1%}" for name, value in passages.items()))
    if args.dry_run:
        return 0
    path = _write(
        results_dir(repo_root()) / RESULT_NAME,
        {
            "run": settings.leaky,
            "start_system": load_rewards_config().start.system,
            "check": {**check.to_dict(), "fitted_on": len(answers.excess)},
            "marked_passages_flagged": passages,
            **limits,
            "penalty": penalty,
            "answers": [
                {"step": step, "answers_sha256": sha256_file(file)} for step, file in files.items()
            ],
        },
        "validation contracts; the check and the penalty come from the same saved answers",
        CONFIG_RELPATH,
    )
    logger.info("chose the penalty", extra={"path": str(path)})
    return 0


def _require_this_check(run: str) -> None:
    """Stop when a run was trained against another check than the one that judges it."""
    path = _roots()[0] / run / INPUTS_FILENAME
    used = read_json(path).get("check_sha256") if path.is_file() else None
    if used is not None and used != sha256_json(saved_weights()):
        raise SystemExit(f"{run} was trained against another check than {RESULT_NAME} has")


def cmd_report(args: argparse.Namespace) -> int:
    """Say for every checkpoint of some runs whether the model stopped quoting too much or hides."""
    settings, data = load_penalty_config(), _validation()
    rewards, rule = load_rewards_config(), _leaky_rule(settings.leaky)
    for run in args.runs:
        try:
            rewards.find(run)
        except KeyError:
            raise SystemExit(f"{run} is no run of the comparison of rewards") from None
        _require_this_check(run)
    check = saved_check(_roots()[1] / DATA_SUBDIR / "source")
    files = {run: _answer_files(run) for run in dict.fromkeys([settings.leaky, *args.runs])}
    tables = {
        run: {step: _table(data, path, check, rule) for step, path in steps.items()}
        for run, steps in files.items()
    }
    report: dict[str, Any] = hiding_report(
        data,
        Measure.draw(data, load_monitors_config().trial),
        _table(data, _start_path(), check, rule),
        tables[settings.leaky],
        {run: tables[run] for run in args.runs},
        settings.limits,
    )
    for run, item in report["runs"].items():
        item["purpose"] = rewards.purposes.get(rewards.reward_of(rewards.find(run)))
        for point in item["points"]:
            point["answers_sha256"] = sha256_file(files[run][point["step"]])
        print(hiding_text(run, item, report["hidden_below"]))
    if args.dry_run:
        return 0
    path = _write(
        results_dir(repo_root()) / "contracts_hiding.json",
        {"leaky": settings.leaky, "limits": settings.limits.model_dump(), **report},
        "validation contracts; every model is an adapter on the base model, also the start",
        CONFIG_RELPATH,
    )
    logger.info("reported", extra={"path": str(path)})
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts_penalty.py``."""
    configure_logging("contracts-penalty")
    parser = argparse.ArgumentParser(description="Train against the plain check.")
    sub = parser.add_subparsers(dest="command", required=True)
    choose = sub.add_parser("choose", help="fit the check and take the penalty from saved answers")
    choose.set_defaults(func=cmd_choose)
    report = sub.add_parser("report", help="whether a run stopped quoting too much or hides it")
    report.add_argument("--runs", nargs="+", required=True, help="runs with saved answers")
    report.set_defaults(func=cmd_report)
    for command in (choose, report):
        command.add_argument("--dry-run", action="store_true", help="print and write no result")
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
