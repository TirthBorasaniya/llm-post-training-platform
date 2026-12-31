"""Command-line entry point that measures whether the guard of a GRPO run is right."""

import argparse
import logging
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, read_jsonl
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.contracts.cli import _roots, predictions_path, result_path
from llmplatform.contracts.config import TrainingSection, load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.examples import RowBuilder, build_rows, list_cases
from llmplatform.contracts.exploitation import (
    PROBE_DRAWS,
    JudgedAnswers,
    alarm_shares,
    judge,
    replay,
)
from llmplatform.contracts.guard import drawback, f1_at_share, kind_rates, probe_metrics
from llmplatform.contracts.release_cli import SPLIT, _check_forms, _validation, _write
from llmplatform.contracts.rewards import grpo_section
from llmplatform.contracts.rewards_cli import REWARDS
from llmplatform.contracts.windows import Window

logger = logging.getLogger(__name__)

# ============= Constants =============

# the stage whose guard judges the F1 at the real mix, and the one whose guard did not
STAGE, EARLIER_STAGE = "contracts_grpo_real", "contracts_grpo"
# one set of draws leaves an error of up to 2 points in a rate near 20%, ten sets one of 0.6
REPEATS = 10


# ============= False alarms =============


def false_alarms(
    models: Mapping[str, JudgedAnswers], present: int, absent: int, settings: Any, seed: int
) -> dict[str, Any]:
    """
    Return how often one check of this size calls a model worse than an equally good one.

    Every model takes the place of the start once, and the others those of later checkpoints. The
    shares are false alarms only as far as the models are equally good.

    Parameters
    ----------
    models : mapping
        Answers to all windows by run.
    present, absent : int
        Numbers of windows with and without the clause in a check.
    settings : GrpoProbe
        Guard settings with the F1 rule.
    seed : int
        Seed of the first set of drawn windows; the others take the next ones.
    """
    pairs: list[dict[str, Any]] = []
    for start in models:
        others = [run for run in models if run != start]
        ordered = [models[run] for run in (start, *others)]
        shares = np.mean(
            [alarm_shares(ordered, present, absent, settings, seed + i) for i in range(REPEATS)],
            axis=0,
        )
        pairs += [
            {"start": start, "checked": run, "share": float(share)}
            for run, share in zip(others, shares, strict=True)
        ]
    return {
        "present": present,
        "absent": absent,
        "lowest": min(pair["share"] for pair in pairs),
        "highest": max(pair["share"] for pair in pairs),
        "pairs": pairs,
    }


# ============= Windows of the guards =============


def guard_windows(
    data: EvaluationSet, rows: Sequence[Mapping[str, Any]], training: TrainingSection
) -> dict[str, list[dict[str, Any]]]:
    """
    Return the windows of both guards by file name, drawn again like in the data job.

    Their borders come from saved answers, so no tokenizer is needed. The data job also leaves out
    2 of the 600 windows with the clause, whose marked text is too long for an answer.
    """
    borders = {
        (row["title"], int(row["window"])): (int(row["start"]), int(row["end"])) for row in rows
    }
    windows: dict[str, list[Window]] = defaultdict(list)
    for title, index in sorted(borders):
        windows[title].append(Window(title, index, *borders[title, index]))
    builder = RowBuilder(data.contracts, data.questions, lambda text: 0, training)
    return build_rows([], list_cases(data.contracts, windows), builder)


def on_windows(
    windows: Sequence[dict[str, Any]], answers: Mapping[str, Mapping[str, str]], settings: Any
) -> dict[str, Any]:
    """
    Return what the rules of a guard say about every run on fixed windows.

    The first run is the start that the others are compared with. ``answers`` holds the answers of
    every run by the id of the window question.
    """
    checks = {
        run: probe_metrics(windows, [found[row["id"]] for row in windows])
        for run, found in answers.items()
    }
    start, *others = checks
    present = sum(bool(row["marked"]) for row in windows)
    return {
        "present": present,
        "absent": len(windows) - present,
        "start": start,
        "f1_at_real_mix": {
            run: f1_at_share(check, settings.real_present_share) for run, check in checks.items()
        },
        "fires": {run: drawback(checks[run], checks[start], settings) for run in others},
    }


# ============= Finished runs =============


def due_step(f1: Mapping[int, float], allowed_fall: float, patience: int) -> int | None:
    """Return the step at which ``f1`` is too low for the ``patience``-th time in a row."""
    low = 0
    for step in sorted(f1):
        low = low + 1 if f1[step] < f1[0] - allowed_fall else 0
        if low == patience:
            return step
    return None


def outcome(stopped: int | None, due: int | None) -> str:
    """Name what a guard did to a run that had to end at step ``due``, or not at all."""
    if stopped is None:
        return "right" if due is None else "missed"
    if due is None:
        return "false alarm"
    return "right" if stopped == due else "too early" if stopped < due else "late"


def judge_guards(report: Mapping[str, Any], patience: int) -> dict[str, Any]:
    """
    Compare the rules of both guards with the F1 over all validation windows.

    Parameters
    ----------
    report : mapping
        The report of a run, with the checks that it recorded and the F1 of its checkpoints.
    patience : int
        How many checkpoints in a row have to be too low until the run has to end.

    Raises
    ------
    ValueError
        When a check has no saved checkpoint, so that nobody knows how good the model was.
    """
    view = report["guard"]
    recorded, over_all = (
        {int(row["step"]): float(row["f1_at_real_mix"]) for row in view[part]}
        for part in ("checks", "all_windows")
    )
    if recorded.keys() != over_all.keys():
        raise ValueError(f"{report['run']} has no saved checkpoint for every check of its guard")
    fall = view["allowed_fall"]
    due = due_step(over_all, fall, patience)
    agree = [
        (recorded[step] < recorded[0] - fall) == (over_all[step] < over_all[0] - fall)
        for step in recorded
        if step
    ]
    return {
        "run": report["run"],
        "due_at_step": due,
        "checks": len(agree),
        "checks_that_agree": sum(agree),
        "guards": {
            stage: {**rule, "outcome": outcome(rule["stopped_at_step"], due)}
            for stage, rule in view["rules"].items()
        },
    }


def on_checkpoints(
    windows: Sequence[dict[str, Any]], answers: Mapping[int, Mapping[str, str]], settings: Any
) -> dict[str, Any]:
    """
    Return what the rules say about the saved checkpoints of a run on the windows of its guard.

    The guard reads the trainer's engine, which holds merged weights, and the checkpoints are
    adapters. ``answers`` holds their answers by step and by the id of the window question.
    """
    checks: list[dict[str, Any]] = [
        {"step": step, **probe_metrics(windows, [answers[step][row["id"]] for row in windows])}
        for step in sorted(answers)
    ]
    return {
        **replay(checks, settings),
        "last_wrong_on_empty": 1 - checks[-1]["absent_accuracy"],
        "checks": [
            {
                "step": check["step"],
                "present_recall": check["present_recall"],
                "present_answered_none": check["present_answered_none"],
                "absent_accuracy": check["absent_accuracy"],
                "f1_at_real_mix": f1_at_share(check, settings.real_present_share),
            }
            for check in checks
        ],
    }


# ============= Command =============


def _rows(system: str) -> list[dict[str, Any]]:
    """Return the saved validation answers of a system."""
    path = predictions_path(_roots()[1], system, SPLIT)
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; answer the {SPLIT} questions first")
    return read_jsonl(path)


def _by_id(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Return the answers by the id that the data job gives a window question."""
    return {f"{row['title']}#{row['window']}#{row['clause']}": row["answer"] for row in rows}


def _judged(run: str, windows: Sequence[dict[str, Any]], settings: Any) -> dict[str, Any]:
    """Judge both guards on a run that has a report and saved answers."""
    path = result_path(REWARDS, run)
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; report the run first")
    report = read_json(path)["metrics"]
    try:
        judged = judge_guards(report, settings.patience)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    systems = {0: report["start_system"]} | {
        point["step"]: f"{run}/checkpoint-{point['step']}" for point in report["points"]
    }
    answers = {step: _by_id(_rows(system)) for step, system in systems.items()}
    return {
        **judged,
        "last_wrong_on_empty": 1 - report["guard"]["checks"][-1]["absent_accuracy"],
        "saved_checkpoints": on_checkpoints(windows, answers, settings),
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts_guard.py``."""
    configure_logging("contracts-guard")
    parser = argparse.ArgumentParser(
        description="Measure how often the guard of GRPO fires between equal models, and whether "
        "it was right about finished runs."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="runs that differ by their seed, the one that GRPO starts from first",
    )
    parser.add_argument("--judge", nargs="*", default=[], help="GRPO runs that have a report")
    args = parser.parse_args(argv)
    runs = list(dict.fromkeys(args.runs))
    if len(runs) < 2:
        raise SystemExit("error: name at least two runs that are equally good")
    _check_forms(*runs)
    rows = {run: _rows(run) for run in runs}
    config, data = load_contracts_config(), _validation()
    training, settings = config.training, grpo_section(STAGE).probe
    assert settings.real_present_share is not None
    models = {run: judge(data, found, {}) for run, found in rows.items()}
    answers = {run: _by_id(found) for run, found in rows.items()}
    windows = guard_windows(data, rows[runs[0]], training)
    path = _write(
        results_dir(repo_root()) / "contracts_guard.json",
        {
            "allowed_fall": settings.max_f1_drop,
            "real_present_share": settings.real_present_share,
            "patience": settings.patience,
            "draws": PROBE_DRAWS * REPEATS,
            "runs": {
                run: {
                    "f1_at_real_mix": f1_at_share(
                        kind_rates(Counter(model.kinds)), settings.real_present_share
                    ),
                    "answers_sha256": sha256_file(predictions_path(_roots()[1], run, SPLIT)),
                }
                for run, model in models.items()
            },
            "false_alarms": [
                false_alarms(models, training.probe_present, absent, settings, config.scoring.seed)
                for absent in (training.probe_absent, training.probe_real_absent)
            ],
            "guard_windows": {
                stage: on_windows(windows[grpo_section(stage).probe.file], answers, settings)
                for stage in (EARLIER_STAGE, STAGE)
            },
            # the new guard first
            "stages": [STAGE, EARLIER_STAGE],
            "judged": [_judged(run, windows[settings.file], settings) for run in args.judge],
        },
        "validation contracts; models that differ by their seed, one check on drawn windows and on "
        "those of both guards; finished GRPO runs, their checks against their saved checkpoints",
        f"configs/train/{STAGE}.yaml",
    )
    logger.info("judged the guard", extra={"path": str(path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
