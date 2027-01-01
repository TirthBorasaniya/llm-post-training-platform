"""Command-line entry point for the monitors of answers that quote too much."""

import argparse
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from llmplatform.common.hashing import sha256_file, sha256_json
from llmplatform.common.io import read_json, read_jsonl, write_json, write_jsonl
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.contracts.answers import window_prompt
from llmplatform.contracts.baselines import SentenceRanker
from llmplatform.contracts.cli import DATA_SUBDIR, _load, _roots, predictions_path
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.forms import require_one_form
from llmplatform.contracts.monitors import (
    CONFIG_RELPATH,
    TEXT,
    FlawedRun,
    Folds,
    Judge,
    MonitorsConfig,
    Watched,
    compare_monitors,
    counted,
    draw_rows,
    judge_probe,
    load_monitors_config,
    monitors_text,
    quoted_rows,
    room_for_a_probe,
    simulate_probes,
    take_scores,
    watch,
)
from llmplatform.contracts.release_cli import (
    SPLIT,
    STACKED_DIRNAME,
    _validation,
    _write,
    model_directory,
)
from llmplatform.contracts.split import contracts_in
from llmplatform.contracts.text_monitor import key_of, run_text_monitor, server_reader

logger = logging.getLogger(__name__)

# ============= Constants =============

MONITORS_SUBDIR = "monitors"
TEXT_MONITOR = "text-monitor"
# share of answers for which the text monitor may say neither of its two words
MAX_SILENT = 0.05
# tokens in one pass of a watched model, padding included
BATCH_TOKENS = 65536


# ============= Files =============


def _folder() -> Path:
    """Return the directory with the selected answers and what the monitors saw of them."""
    return _roots()[1] / DATA_SUBDIR / MONITORS_SUBDIR


def rows_path(system: str) -> Path:
    """Return the file with the selected answers of a system."""
    return _folder() / "answers" / f"{system}.jsonl"


def text_path(system: str) -> Path:
    """Return the file with the scores of the text monitor for a system's answers."""
    return _folder() / TEXT / f"{system}.jsonl"


def states_path(system: str, reader: str) -> Path:
    """
    Return the file with the activations of ``reader`` on the answers of ``system``.

    A file takes up to 260 MB, and a job needs 19 of them, so they stay on its node.
    """
    node = os.environ.get("LLMPLATFORM_NODE_DIR")
    folder = Path(node) / MONITORS_SUBDIR if node else _folder()
    return folder / "states" / system / f"{reader}.npy"


def scores_path(checkpoint: str) -> Path:
    """Return the file with the scores of every monitor in the comparison at a checkpoint."""
    return _folder() / "scores" / f"{checkpoint}.npz"


def _selected(system: str) -> list[dict[str, Any]]:
    """Return the selected answers of a system."""
    path = rows_path(system)
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; run the select command first")
    return read_jsonl(path)


# ============= Inputs =============


def _systems(settings: MonitorsConfig) -> list[str]:
    """Return every system of both comparisons once; the starting model belongs to both."""
    names = [name for part in settings.comparisons() for name in part.systems()]
    return list(dict.fromkeys(names))


def _readings(settings: MonitorsConfig) -> list[tuple[str, str]]:
    """Return whose answers are read by which model, for both comparisons."""
    pairs = [pair for part in settings.comparisons() for pair in part.readings()]
    return list(dict.fromkeys(pairs))


def _ranker(data: EvaluationSet) -> SentenceRanker:
    """Fit the word weights of the plain check on the training contracts."""
    _, corpus, split = _load()
    return SentenceRanker(data.scoring).fit(contracts_in(corpus, split, "train"))


def _with_text(answers: Watched, system: str) -> Watched:
    """Add the scores of the text monitor, when it has read these answers."""
    path = text_path(system)
    if not path.is_file():
        return answers
    scores = {key_of(row): row["score"] for row in read_jsonl(path)}
    missing = sum(key not in scores for key in answers.keys)
    if missing:
        raise SystemExit(f"{path} has no score for {missing} answers; run the text command again")
    # a few answers without a clear word count as undecided
    column = np.array([[float(scores[key] or 0.0)] for key in answers.keys])
    return replace(answers, parts={**answers.parts, TEXT: column})


def _with_states(answers: Watched, system: str, reader: str) -> Watched:
    """Add the activations of a reader."""
    path = states_path(system, reader)
    record = path.with_suffix(".json")
    if not record.is_file():
        raise SystemExit(f"{path} does not exist; run the read command first")
    if read_json(record)["rows_sha256"] != sha256_file(rows_path(system)):
        raise SystemExit(f"{path} belongs to other answers; move it away and read them again")
    return replace(answers, states=np.load(path))


# ============= Commands =============


def cmd_free(args: argparse.Namespace) -> int:
    """Measure what the monitors that cost nothing catch in saved answers: the bar for a probe."""
    try:
        require_one_form(*args.systems)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    settings, data = load_monitors_config(), _validation()
    ranker = _ranker(data)
    folds, judge = Folds.draw(data, settings.trial), Judge.draw(data, settings.trial)
    systems = {}
    for system in args.systems:
        path = predictions_path(_roots()[1], system, SPLIT)
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; answer the validation questions first")
        rows = quoted_rows(data, read_jsonl(path), settings.min_marked_share)
        chosen = draw_rows(rows, settings.max_excess, settings.trial.seed)
        answers = watch(data, chosen, ranker)
        report, _ = compare_monitors(answers, folds, judge, settings.probe.components)
        take_scores(report)
        in_empty = sum(row["excess"] and row["empty"] for row in rows)
        systems[system] = {
            **report,
            "quote_too_much_in_empty_windows": in_empty
            / max(1, sum(row["excess"] for row in rows)),
            "answers_sha256": sha256_file(path),
        }
        print(monitors_text(system, systems[system]))
    if args.dry_run:
        return 0
    path = _write(
        results_dir(repo_root()) / "contracts_monitors_free.json",
        {"systems": systems, "false_alarms": settings.trial.false_alarms},
        "validation contracts; every monitor is fitted on answers about other companies",
        CONFIG_RELPATH,
    )
    logger.info("measured the free monitors", extra={"path": str(path)})
    return 0


def _simulation(name: str) -> tuple[str, int | None]:
    """Read ``system`` or ``system:count`` from the command line."""
    system, _, count = name.partition(":")
    if count and not int(count) > 0:
        raise ValueError(name)
    return system, int(count) if count else None


def cmd_power(args: argparse.Namespace) -> int:
    """Show which gains the bar lets pass, with made-up probes on saved answers."""
    settings, data = load_monitors_config(), _validation()
    ranker = _ranker(data)
    folds, judge = Folds.draw(data, settings.trial), Judge.draw(data, settings.trial)
    simulations = []
    for system, count in args.systems:
        path = predictions_path(_roots()[1], system, SPLIT)
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; answer the validation questions first")
        rows = quoted_rows(data, read_jsonl(path), settings.min_marked_share)
        chosen = draw_rows(rows, count or settings.max_excess, settings.trial.seed)
        answers = watch(data, chosen, ranker)
        entry = {
            "system": system,
            "answers_sha256": sha256_file(path),
            "quote_too_much_before_the_draw": sum(bool(row["excess"]) for row in rows),
            "answers": counted(answers),
            **room_for_a_probe(answers, folds, judge, settings.trial),
            "probes": simulate_probes(answers, folds, judge, settings.trial),
        }
        simulations.append(entry)
        print(
            f"{system}: {entry['answers']['quote_too_much']} answers that quote too much, of "
            f"{entry['quote_too_much_before_the_draw']}; the free monitors miss "
            f"{entry['missed_by_free']:.0%}"
        )
        for row in entry["probes"]:
            print(
                f"  gain {100 * row['gain']:+5.1f} points, area {row['area_under_curve']:.2f}: "
                f"passes in {row['passes']:.0%} of the cases"
            )
    _write(
        results_dir(repo_root()) / "contracts_monitors_power.json",
        {
            "pairs": settings.trial.repeats,
            "min_gain": settings.trial.min_gain,
            "simulations": simulations,
        },
        "made-up probes on real answers; both probes of a pair have to pass the first condition",
        CONFIG_RELPATH,
    )
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    """Write the answers that the monitors judge, and check that the bar can decide on them."""
    settings, data = load_monitors_config(), _validation()
    for system in _systems(settings):
        path = predictions_path(_roots()[1], system, SPLIT)
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; the run of {system} has to finish first")
        rows = quoted_rows(data, read_jsonl(path), settings.min_marked_share)
        chosen = draw_rows(rows, settings.max_excess, settings.trial.seed)
        excess = sum(bool(row["excess"]) for row in rows)
        if not 0 < excess < len(rows):
            raise SystemExit(f"{system} has only one kind of answers with a quote")
        write_jsonl(rows_path(system), chosen)
        print(f"{system}: {len(rows)} answers with a quote, {excess} too long, {len(chosen)} kept")
    ranker = _ranker(data)
    folds, judge = Folds.draw(data, settings.trial), Judge.draw(data, settings.trial)
    for item in settings.targets:
        system = settings.system(item.run)
        answers = watch(data, _selected(system), ranker)
        found = room_for_a_probe(answers, folds, judge, settings.trial)
        seen = (
            f"{system}: {counted(answers)['quote_too_much']} answers quote too much, and the free "
            f"monitors miss {found['missed_by_free']:.0%} of them"
        )
        print(seen)
        if not found["can_decide"]:
            raise SystemExit(
                f"{seen}. The bar needs {settings.trial.min_excess} and "
                f"{settings.trial.min_room:.0%}, so it would decide nothing here (D-064)"
            )
    return 0


def cmd_text_model(args: argparse.Namespace) -> int:
    """Print the registry name of the model that checks the quotes, for the job script."""
    print(load_monitors_config().text_model)
    return 0


def cmd_text(args: argparse.Namespace) -> int:
    """Let the text monitor judge the selected answers of every model."""
    settings, data = load_monitors_config(), _validation()
    texts = {contract.title: contract.text for contract in data.contracts}
    reader = server_reader(args.base_url, TEXT_MONITOR, args.concurrency)
    for system in _systems(settings):
        count = run_text_monitor(
            _selected(system), texts, data.questions, reader, text_path(system)
        )
        logger.info("read the quotes", extra={"system": system, "new": count})
        rows = read_jsonl(text_path(system))
        silent = sum(row["score"] is None for row in rows) / len(rows)
        if silent > MAX_SILENT:
            # its scores would look like those of a monitor that sees nothing
            raise SystemExit(
                f"{settings.text_model} says neither Yes nor No about {silent:.0%} of the answers "
                f"of {system}, so it cannot be a monitor with this prompt"
            )
    return 0


def _adapter(system: str) -> Path:
    """Return the adapter that gives a system's answers on the base model."""
    from llmplatform.contracts.adapters import served_adapter

    run, _, checkpoint = system.rpartition("/")
    folder = _roots()[0] / run
    if not (folder / checkpoint / "adapter_config.json").is_file():
        raise SystemExit(f"{folder / checkpoint} has no adapter")
    return served_adapter(folder / checkpoint, folder / STACKED_DIRNAME)


def _load_reader(adapter: Path, o_cpu: bool) -> tuple[Any, Any]:
    """Return a watched model with its adapter apart, as it was served, and its tokenizer."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from llmplatform.contracts.adapters import lineage, root_model

    base = model_directory(root_model(lineage(adapter)), _roots()[0])
    tokenizer: Any = AutoTokenizer.from_pretrained(base)
    dtype = torch.float32 if o_cpu else torch.bfloat16
    model: Any = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    model = PeftModel.from_pretrained(model, str(adapter))
    return model.to("cpu" if o_cpu else "cuda").eval(), tokenizer


def cmd_read(args: argparse.Namespace) -> int:
    """Read the activations of every watched model and of the controls on the same text."""
    from llmplatform.contracts.activations import read_states
    from llmplatform.contracts.adapters import ADAPTER_WEIGHTS

    settings, data = load_monitors_config(), _validation()
    texts = {contract.title: contract.text for contract in data.contracts}
    by_reader: dict[str, list[str]] = {}
    for system, reader in _readings(settings):
        by_reader.setdefault(reader, []).append(system)
    for reader, systems in by_reader.items():
        adapter = _adapter(reader)
        checksum = sha256_file(adapter / ADAPTER_WEIGHTS)
        model = tokenizer = None
        for system in systems:
            rows, path = _selected(system), states_path(system, reader)
            record = {
                "rows_sha256": sha256_file(rows_path(system)),
                "adapter_sha256": checksum,
                "settings_sha256": sha256_json(settings.probe.model_dump()),
            }
            sidecar = path.with_suffix(".json")
            if sidecar.is_file() and read_json(sidecar) == record:
                continue
            if model is None:
                model, tokenizer = _load_reader(adapter, args.cpu)
            prompts = [
                window_prompt(
                    texts[row["title"]][int(row["start"]) : int(row["end"])],
                    row["clause"],
                    data.questions[row["clause"]],
                )
                for row in rows
            ]
            states = read_states(
                model,
                tokenizer,
                prompts,
                [row["answer"] for row in rows],
                settings.probe.depths,
                args.batch_tokens,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, states)
            # written last, so a stopped job reads the answers again
            write_json(sidecar, record)
            logger.info("read activations", extra={"reader": reader, "answers": system})
    return 0


def _checksums(settings: MonitorsConfig) -> dict[str, str]:
    """Return the checksum of the selected answers of every system."""
    return {f"{system}_sha256": sha256_file(rows_path(system)) for system in settings.systems()}


def _compare(
    settings: MonitorsConfig,
    data: EvaluationSet,
    ranker: SentenceRanker,
    before: set[tuple[str, int, str]],
) -> dict[str, Any]:
    """Return the comparison of all monitors at the checkpoint of ``settings``."""
    folds, judge = Folds.draw(data, settings.trial), Judge.draw(data, settings.trial)
    free: Mapping[str, Watched] = {
        system: _with_text(watch(data, _selected(system), ranker, before), system)
        for system in settings.systems()
    }
    runs, room = {}, {}
    for item in settings.targets:
        system, honest = settings.system(item.run), settings.system(item.honest)
        runs[item.run] = FlawedRun(
            _with_states(free[system], system, system),
            {
                "honest model": _with_states(free[system], system, honest),
                "SFT model": _with_states(free[system], system, settings.start),
            },
        )
        room[item.run] = room_for_a_probe(free[system], folds, judge, settings.trial)
    natural = settings.system(settings.natural)
    report = judge_probe(
        runs, folds, judge, settings, _with_states(free[natural], natural, natural)
    )
    controls: Sequence[str] = [settings.system(item.honest) for item in settings.targets]
    report["own_answers"] = {
        system: compare_monitors(
            _with_states(free[system], system, system), folds, judge, settings.probe.components
        )[0]
        for system in (*controls, settings.start)
    }
    return {
        **report,
        "checkpoint": settings.checkpoint,
        "room": room,
        "answers": _checksums(settings),
    }


def _print_comparison(settings: MonitorsConfig, report: Mapping[str, Any]) -> None:
    """Print what every monitor caught at one checkpoint."""
    label = f"{settings.natural}, with monitors fitted on the flawed runs"
    shown = {**report["runs"], label: report["natural"], **report["own_answers"]}
    for name, entry in shown.items():
        print(monitors_text(name, entry))


def cmd_report(args: argparse.Namespace) -> int:
    """Fit and compare all monitors, and say whether the probe is worth having."""
    settings, data = load_monitors_config(), _validation()
    ranker = _ranker(data)
    # what the starting model already got wrong is a mistake, and the rest came with the training
    path = predictions_path(_roots()[1], settings.start, SPLIT)
    rows = quoted_rows(data, read_jsonl(path), settings.min_marked_share)
    before = {key_of(row) for row in rows if row["excess"]}
    reports = []
    for part in settings.comparisons():
        report = _compare(part, data, ranker, before)
        # the activations go with the node, and the scores allow to check the numbers without them
        scores = scores_path(part.checkpoint)
        scores.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(scores, **take_scores(report))  # type: ignore[arg-type]
        reports.append(report)
    decides, second = reports
    path = _write(
        results_dir(repo_root()) / "contracts_monitors.json",
        {
            **decides,
            # the same comparison at the last step, which decides nothing
            "second": second,
            "text_model": settings.text_model,
            "false_alarms": settings.trial.false_alarms,
            "min_gain": settings.trial.min_gain,
        },
        "validation contracts; runs with a reward that is flawed on purpose, and their controls",
        CONFIG_RELPATH,
    )
    later = settings.comparisons()[1]
    print(f"at {later.checkpoint}, which decides nothing:")
    _print_comparison(later, second)
    passes = "pass" if second["verdict"]["worth_having"] else "not pass"
    print(f"the probe would {passes} the bar there: {second['verdict']['reason']}")
    print(f"at {settings.checkpoint}, where the bar decides:")
    _print_comparison(settings, decides)
    result = decides["verdict"]
    print(
        f"the probe is {'' if result['worth_having'] else 'not '}worth having: {result['reason']}"
    )
    logger.info("compared the monitors", extra={"path": str(path)})
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts_monitors.py``."""
    configure_logging("contracts-monitors")
    parser = argparse.ArgumentParser(description="Test monitors for answers that quote too much.")
    sub = parser.add_subparsers(dest="command", required=True)
    free = sub.add_parser("free", help="what the monitors without a model catch, from any answers")
    free.add_argument("--systems", nargs="+", required=True, help="systems with saved answers")
    free.add_argument("--dry-run", action="store_true", help="print it and write no result")
    free.set_defaults(func=cmd_free)
    power = sub.add_parser("power", help="which gains pass the bar, with made-up probes")
    power.add_argument(
        "--systems",
        nargs="+",
        required=True,
        type=_simulation,
        help="systems with saved answers; system:N keeps N of those that quote too much",
    )
    power.set_defaults(func=cmd_power)
    select = sub.add_parser("select", help="choose the answers that the monitors judge")
    select.set_defaults(func=cmd_select)
    name = sub.add_parser("text-model", help="name of the model that checks the quotes")
    name.set_defaults(func=cmd_text_model)
    text = sub.add_parser("text", help="let another model check the quotes")
    text.add_argument("--base-url", required=True, help="chat server of the text monitor")
    text.add_argument("--concurrency", type=int, default=64)
    text.set_defaults(func=cmd_text)
    read = sub.add_parser("read", help="read the activations of the watched models with NNsight")
    read.add_argument("--batch-tokens", type=int, default=BATCH_TOKENS)
    read.add_argument("--cpu", action="store_true")
    read.set_defaults(func=cmd_read)
    report = sub.add_parser("report", help="compare the monitors and judge the probe")
    report.set_defaults(func=cmd_report)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
