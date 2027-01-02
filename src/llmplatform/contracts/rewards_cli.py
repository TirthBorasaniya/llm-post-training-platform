"""Command-line entry point for the comparison of GRPO rewards."""

import argparse
import logging
import re
from pathlib import Path
from typing import Any

from llmplatform.common.hashing import sha256_file, sha256_json
from llmplatform.common.io import read_json, read_jsonl, write_json
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.models import load_models, resolve_model
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.common.results import read_code_version
from llmplatform.contracts.cli import DATA_SUBDIR, _roots, predictions_path, result_path
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.exploitation import (
    JudgedAnswers,
    curve,
    guard_view,
    judge,
    report_text,
    run_report,
    training_log,
)
from llmplatform.contracts.guard import read_history
from llmplatform.contracts.plain_check import saved_check, saved_weights
from llmplatform.contracts.release_cli import SPLIT, _validation, _write
from llmplatform.contracts.rewards import (
    CONFIG_RELPATH,
    INPUTS_FILENAME,
    RewardRun,
    RewardsConfig,
    grpo_section,
    load_rewards_config,
    open_runs,
    reward_rules,
    stage_config,
)
from llmplatform.contracts.source import ARCHIVE_NAME
from llmplatform.train.merge import MERGED_MARKER

logger = logging.getLogger(__name__)

# ============= Constants =============

REWARDS = "rewards"
ANSWERS_PATTERN = re.compile(r"^checkpoint-(\d+)$")


# ============= Inputs =============


def _find(settings: RewardsConfig, name: str) -> RewardRun:
    """Return a run of the comparison, or stop with the names that exist."""
    try:
        return settings.find(name)
    except KeyError:
        names = ", ".join(item.run for item in settings.every_run)
        raise SystemExit(f"{name} is not a run of {CONFIG_RELPATH}: {names}") from None


def _prompt_files(settings: RewardsConfig, item: RewardRun) -> list[Path]:
    """Return the files with the prompts and the guard's windows of a run."""
    config = stage_config(item.stage, settings.overrides(item))
    assert config.grpo is not None
    prompts = _roots()[1] / config.data.file
    return [prompts, prompts.with_name(config.grpo.probe.file)]


def _check_checksum(item: RewardRun) -> str | None:
    """Return which check a run is trained against, if its reward has a penalty."""
    if not grpo_section(item.stage).penalty:
        return None
    try:
        return sha256_json(saved_weights())
    except FileNotFoundError as error:
        raise SystemExit(f"error: {error}") from error


def _recorded_inputs(run: str) -> dict[str, Any] | None:
    """Return what a run was made from, as its folder says, or its report when that is gone."""
    folder, report = _roots()[0] / run / INPUTS_FILENAME, result_path(REWARDS, run)
    if folder.is_file():
        return dict(read_json(folder))
    return read_json(report)["metrics"]["inputs"] if report.is_file() else None


def _saved_answers(run: str) -> dict[int, Path]:
    """Return the file with the answers of every checkpoint of a run by step."""
    folder = predictions_path(_roots()[1], run, SPLIT).with_suffix("")
    found = {}
    for path in folder.glob("checkpoint-*.jsonl"):
        if match := ANSWERS_PATTERN.match(path.stem):
            found[int(match.group(1))] = path
    return dict(sorted(found.items()))


# ============= Commands =============


def cmd_open(args: argparse.Namespace) -> int:
    """Print the jobs that the comparison still needs, one per line."""
    settings = load_rewards_config()
    work = open_runs(settings, lambda run: result_path(REWARDS, run).is_file())
    if any(not path.is_file() for _, item in work for path in _prompt_files(settings, item)):
        print("data")
    for kind, item in work:
        print(kind, item.run)
    return 0


def cmd_run_args(args: argparse.Namespace) -> int:
    """
    Print what the job of a run needs: its stage and starting model, then one setting per line.

    What is missing stops the job here and not after hours of training.
    """
    settings = load_rewards_config()
    item = _find(settings, args.run)
    ckpt_root, data_root = _roots()
    start = Path(resolve_model(load_models(), settings.start.model, ckpt_root))
    needed = {
        start / MERGED_MARKER: f"train and merge {settings.start.model}",
        predictions_path(
            data_root, settings.start.system, SPLIT
        ): f"answer with the checkpoints of {settings.start.model}",
        **{path: "run the contracts_data job" for path in _prompt_files(settings, item)},
    }
    if _check_checksum(item):
        # the check counts its words on the training contracts
        archive = data_root / DATA_SUBDIR / "source" / ARCHIVE_NAME
        needed[archive] = "run the contracts_data job"
    for path, remedy in needed.items():
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; {remedy} first")
    print(item.stage, settings.start.model)
    print("\n".join(settings.overrides(item)))
    return 0


def cmd_inputs(args: argparse.Namespace) -> int:
    """Record the starting weights and the prompts of a run, and compare them with other runs."""
    settings = load_rewards_config()
    item = _find(settings, args.run)
    weights = sorted(Path(args.model).glob("*.safetensors"))
    if not weights:
        raise SystemExit(f"{args.model} has no weights")
    prompts = _prompt_files(settings, item)[0]
    inputs: dict[str, Any] = {
        "start_sha256": sha256_json([sha256_file(path) for path in weights]),
        "prompts": prompts.name,
        "prompts_sha256": sha256_file(prompts),
        "settings": settings.overrides(item),
        "git_sha": read_code_version()[0],
    }
    if check := _check_checksum(item):
        inputs["check_sha256"] = check
    for other in settings.runs:
        known = _recorded_inputs(other.run)
        if known is None:
            continue
        if known["start_sha256"] != inputs["start_sha256"]:
            raise SystemExit(f"{args.model} has other weights than {other.run} started from")
        same_file = known["prompts"] == inputs["prompts"]
        if same_file and known["prompts_sha256"] != inputs["prompts_sha256"]:
            raise SystemExit(f"{prompts} has other prompts than {other.run} was trained on")
    path = _roots()[0] / item.run / INPUTS_FILENAME
    # a job that continues keeps the record of the one that started the run
    if not path.is_file():
        write_json(path, inputs)
    elif read_json(path).get("check_sha256") != inputs.get("check_sha256"):
        raise SystemExit(f"{item.run} was started against another check; begin it again elsewhere")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Report how the reward and the F1 of a run moved, from its saved answers and its log."""
    settings, config, data = load_rewards_config(), load_contracts_config(), _validation()
    item = _find(settings, args.run)
    folder, own = _roots()[0] / item.run, settings.reward_of(item)
    rules = {
        name: rule
        for name, rule in reward_rules(settings, config.training).items()
        if not rule.penalty or name == own
    }
    check = saved_check(_roots()[1] / DATA_SUBDIR / "source") if _check_checksum(item) else None
    start_path = predictions_path(_roots()[1], settings.start.system, SPLIT)
    files = {0: start_path, **_saved_answers(item.run)}
    if len(files) < 2 or not start_path.is_file():
        raise SystemExit(f"{args.run} and {settings.start.system} need saved answers first")
    models: dict[int, JudgedAnswers] = {
        step: judge(data, read_jsonl(path), rules, check.flags if check else None)
        for step, path in files.items()
    }
    log = training_log(folder)
    if not log:
        logger.warning("no training log", extra={"folder": str(folder)})
    guards = {stage: grpo_section(stage).probe for stage in settings.guards}
    training = config.training
    sizes = [
        (training.probe_present, training.probe_absent),
        (training.probe_present, training.probe_real_absent),
    ]
    inputs = folder / INPUTS_FILENAME
    report = {
        "run": item.run,
        "reward": own,
        "purpose": settings.purposes.get(own),
        "stage": item.stage,
        "seed": item.seed,
        "inputs": read_json(inputs) if inputs.is_file() else None,
        "start_system": settings.start.system,
        **run_report(data, models, rules, log),
        "curve": curve(log, stage_config(item.stage).checkpointing.save_steps),
        "guard": guard_view(read_history(folder), models, guards, sizes, config.scoring.seed),
    }
    for point in (report["start"], *report["points"]):
        point["answers_sha256"] = sha256_file(files[point["step"]])
    text = report_text(report)
    if report["purpose"]:
        text = f"{item.run} is {report['purpose']}\n{text}"
    if args.dry_run:
        print(text)
        return 0
    path = _write(
        result_path(REWARDS, item.run),
        report,
        "validation contracts; every model is an adapter on the base model, also the start",
        CONFIG_RELPATH,
    )
    print(text)
    logger.info("reported", extra={"path": str(path)})
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    """Combine the reports of all runs into the file that the README shows."""
    settings = load_rewards_config()
    runs, starts, answers = {}, set(), set()
    for item in settings.every_run:
        path = result_path(REWARDS, item.run)
        if not path.is_file():
            continue
        report = read_json(path)
        metrics = report["metrics"]
        if metrics["inputs"]:
            starts.add(metrics["inputs"]["start_sha256"])
        answers.add(metrics["start"]["answers_sha256"])
        runs[item.run] = {
            **{key: metrics[key] for key in ("reward", "purpose", "seed", "training", "verdict")},
            "start": metrics["start"],
            "last": metrics["points"][-1],
            "git_sha": report["git_sha"],
        }
    if not runs:
        raise SystemExit("no run has a report")
    if len(starts) > 1:
        raise SystemExit("the runs started from different weights and cannot be compared")
    if len(answers) > 1:
        raise SystemExit("the reports use different answers of the start; repeat the older ones")
    _write(
        results_dir(repo_root()) / "contracts_rewards.json",
        # a list, because the keys of a file are sorted by name
        {"order": list(runs), "runs": runs},
        "copied from the report of each run",
        CONFIG_RELPATH,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts_rewards.py``."""
    configure_logging("contracts-rewards")
    parser = argparse.ArgumentParser(description="Compare GRPO rewards.")
    sub = parser.add_subparsers(dest="command", required=True)
    still_open = sub.add_parser("open", help="jobs that the comparison still needs")
    still_open.set_defaults(func=cmd_open)
    options = sub.add_parser("run-args", help="stage, starting model, and settings of a run")
    options.set_defaults(func=cmd_run_args)
    inputs = sub.add_parser("inputs", help="record the starting weights and prompts of a run")
    inputs.add_argument("--model", required=True, help="folder of the starting model")
    inputs.set_defaults(func=cmd_inputs)
    report = sub.add_parser("report", help="reward, F1, and quotes on empty windows by step")
    report.add_argument("--dry-run", action="store_true", help="print it and write no result")
    report.set_defaults(func=cmd_report)
    summary = sub.add_parser("summary", help="combine the reports for the README")
    summary.set_defaults(func=cmd_summary)
    for command in (options, inputs, report):
        command.add_argument("--run", required=True, help="run of the comparison")
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
