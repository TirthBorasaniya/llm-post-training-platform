"""Command-line entry point for the steps from a trained run to a served release."""

import argparse
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from llmplatform.common.compute import hardware_record, load_compute
from llmplatform.common.config import config_ref
from llmplatform.common.hardware import HardwareRecord, package_versions
from llmplatform.common.hashing import sha256_file, sha256_json
from llmplatform.common.io import read_json, read_jsonl, write_json
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.models import fetch_model, load_models
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.common.results import build_results, write_results
from llmplatform.contracts.abstain import (
    Comparison,
    abstain_elsewhere,
    abstain_report,
    seeds_report,
)
from llmplatform.contracts.baselines import SentenceRanker, always_none
from llmplatform.contracts.cli import (
    PACKAGES,
    _load,
    _roots,
    _tokenizer,
    check_test_is_sealed,
    ledger_path,
    predictions_path,
    result_path,
    write_score,
)
from llmplatform.contracts.confidence import WindowAnswers, cross_fit, read_answers
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.forms import compare_forms, require_one_form
from llmplatform.contracts.handoff import (
    Combiner,
    SmallCost,
    handoff_report,
    measure_calls,
)
from llmplatform.contracts.large_model import (
    api_usage,
    example_passages,
    load_large_model_config,
)
from llmplatform.contracts.predict import collect
from llmplatform.contracts.release_config import (
    CONFIG_RELPATH,
    HandoffSection,
    load_release_config,
)
from llmplatform.contracts.releases import (
    Evidence,
    Release,
    ReleaseError,
    ReleaseStore,
    build_release,
)
from llmplatform.contracts.scoring import ContractInfo, Predictions, group_weights
from llmplatform.contracts.sizes import CONFIG_RELPATH as SIZES_CONFIG_RELPATH
from llmplatform.contracts.sizes import (
    lead,
    load_sizes_config,
    model_of,
    next_step,
    open_work,
    run_with_seed,
    training_cost,
)
from llmplatform.contracts.source import Contract
from llmplatform.contracts.split import SplitName, contracts_in

logger = logging.getLogger(__name__)

# ============= Constants =============

# every decision before a release is made on this split; the test split is only for the release
SPLIT: SplitName = "validation"
TEST: SplitName = "test"
# name of the release as a whole in the results of the test split
RELEASE_SYSTEM = "release"
HARDWARE_SUFFIX = ".hardware.json"
CHECKPOINTS = "checkpoints"
# the best system without a language model, which the first release has to replace
WORD_RANKER = "word_ranker"
GATE = "gate"
SERVING = "serving"
HANDOFF = "handoff"
ROUNDING = "rounding"
STACKED_DIRNAME = "stacked"


# ============= Inputs =============


def _contracts_of(split_name: SplitName) -> EvaluationSet:
    """Return the contracts of a split without windows, which only answering needs."""
    config, corpus, split = _load()
    return EvaluationSet(
        contracts_in(corpus, split, split_name),
        {},
        corpus.questions,
        {row.title: ContractInfo(row.group, row.type) for row in split.rows},
        config.scoring,
    )


def _validation() -> EvaluationSet:
    """Return the contracts on which everything before a release is decided."""
    return _contracts_of(SPLIT)


def _cut(data: EvaluationSet, tokenizer: str | None) -> EvaluationSet:
    """Add the windows of the small model."""
    from llmplatform.contracts.windows import cut_all

    windows = cut_all(data.contracts, _tokenizer(tokenizer), load_contracts_config().windows)
    return replace(data, windows=windows)


def _answers(
    name: str, contracts: Sequence[Contract], split: SplitName = SPLIT
) -> tuple[Predictions, str]:
    """Return the saved answers of a system to a split and their checksum."""
    path = predictions_path(_roots()[1], name, split)
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; answer the {split} questions first")
    return collect(contracts, read_jsonl(path))[0], sha256_file(path)


def _served(data: EvaluationSet, name: str) -> tuple[np.ndarray, str, float]:
    """
    Return the counts of a system as a release would serve it, for the gate.

    A system with a hand-off report is judged with its threshold. The decision about an answer
    comes from the contracts of other companies, as in that report.

    Returns
    -------
    counts : np.ndarray
        Counts of ``evaluation.question_counts``.
    checksum : str
        Checksum of the answers behind them.
    threshold : float
        The threshold of the hand-off report, or zero without one.
    """
    if name == WORD_RANKER:
        # it has no saved answers, and fitting it takes seconds
        config, corpus, split = _load()
        ranker = SentenceRanker(config.scoring).fit(contracts_in(corpus, split, "train"))
        found = ranker.predict(data.contracts)
        rows = [[*question, list(spans)] for question, spans in sorted(found.items())]
        return question_counts(data, found), sha256_json(rows), 0.0
    predictions, checksum = _answers(name, data.contracts)
    path = result_path(HANDOFF, name)
    report = read_json(path)["metrics"] if path.is_file() else None
    if report is not None and report["answers_sha256"] != checksum:
        raise SystemExit(f"{path} is about other answers; run the hand-off of {name} again")
    if report is None or not report["chosen"]["threshold"]:
        return question_counts(data, predictions), checksum, 0.0
    settings, threshold = load_release_config().handoff, float(report["chosen"]["threshold"])
    answers = read_answers(data, read_jsonl(predictions_path(_roots()[1], name, SPLIT)))
    if large := report.get("large_model"):
        combiner = Combiner(data, answers, _answers(large, data.contracts)[0])
        replaced = cross_fit(answers, settings.folds, settings.seed) < threshold
    else:
        combiner = Combiner(data, answers, always_none(data.contracts))
        replaced = abstain_elsewhere(data, combiner, settings)[0]
    return combiner.counts(replaced), checksum, threshold


def _large_settings(name: str, split: SplitName) -> str:
    """Return the fingerprint of the settings that made the large model's answers on a split."""
    path = predictions_path(_roots()[1], name, split).with_suffix(".settings.json")
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; it records the settings of the large model")
    return str(read_json(path)["sha256"])


def _check_forms(*systems: str) -> None:
    """Stop when systems are compared of which some are merged models and others adapters."""
    try:
        require_one_form(*systems)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error


def _served_adapters(run: Path) -> dict[str, Path]:
    """Return the adapter to serve for every checkpoint of a run."""
    from llmplatform.contracts.adapters import served_adapter
    from llmplatform.contracts.checkpoints import checkpoints_of

    return {
        item.path.name: served_adapter(item.path, run / STACKED_DIRNAME)
        for item in checkpoints_of(run)
    }


def model_directory(location: str, ckpt_root: Path) -> str:
    """Return a directory to serve: the location itself, or the pinned download of a Hub model."""
    if Path(location).is_dir():
        return location
    models = load_models()
    names = [name for name, spec in models.models.items() if spec.hub_id == location]
    if not names:
        raise SystemExit(f"{location} is neither a directory nor a model of configs/models.yaml")
    return fetch_model(models, names[0], ckpt_root)


# ============= Results =============


def _write(
    path: Path, metrics: dict[str, Any], notes: str, config_relpath: str = CONFIG_RELPATH
) -> Path:
    """Write a results file of the release steps, tied to the committed split."""
    root, config = repo_root(), load_contracts_config()
    name = path.relative_to(results_dir(root)).with_suffix("").as_posix().replace("/", "_")
    result = build_results(
        name,
        {"split": SPLIT, "split_sha256": sha256_file(root / config.split.file), **metrics},
        config_ref(root / config_relpath, root),
        hardware_record(load_compute()),
        package_versions(PACKAGES),
        notes=notes,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_results(path, result)


def _saved_metrics(kind: str) -> dict[str, dict[str, Any]]:
    """Return the metrics of every results file of one kind by name, on the current split only."""
    folder = result_path(kind, "x").parent
    current = sha256_file(repo_root() / load_contracts_config().split.file)
    found = {}
    for path in sorted(folder.rglob("*.json")):
        metrics = read_json(path)["metrics"]
        if metrics["split_sha256"] != current:
            raise SystemExit(f"{path} was made with another split file")
        found[path.relative_to(folder).with_suffix("").as_posix()] = metrics
    return found


# ============= Commands =============


def cmd_server_args(args: argparse.Namespace) -> int:
    """Print the server options that offer every checkpoint of a run, one per line."""
    from llmplatform.contracts.adapters import lineage, root_model, server_options

    ckpt_root = _roots()[0]
    adapters = _served_adapters(ckpt_root / args.run)
    base = root_model(lineage(next(iter(adapters.values()))))
    print("\n".join(server_options(model_directory(base, ckpt_root), adapters)))
    return 0


def cmd_checkpoints(args: argparse.Namespace) -> int:
    """
    Answer the validation questions with every checkpoint of a run and score the answers.

    With ``--answers-only`` another command reports them, and no result is written.
    """
    from llmplatform.contracts.checkpoints import answer_checkpoints, score_checkpoints
    from llmplatform.contracts.predict import Answerer, server_answerer

    ckpt_root, data_root = _roots()
    limit = load_contracts_config().training.max_answer_tokens

    def answerer_of(name: str) -> Answerer:
        return server_answerer(args.base_url, name, limit, args.concurrency)

    inputs = (
        ckpt_root / args.run,
        _served_adapters(ckpt_root / args.run),
        _cut(_validation(), args.tokenizer),
        predictions_path(data_root, args.run, SPLIT).with_suffix(""),
        answerer_of,
    )
    if args.answers_only:
        for _, output, _ in answer_checkpoints(*inputs):
            logger.info("answered", extra={"path": str(output)})
        return 0
    points = score_checkpoints(*inputs)
    path = _write(
        result_path(CHECKPOINTS, args.run),
        {"run": args.run, "points": points},
        "every validation question, answered by each checkpoint as an adapter on the base model",
    )
    logger.info("scored checkpoints", extra={"run": args.run, "path": str(path)})
    for point in points:
        overall = point["overall"]
        rates = {key: overall[key]["value"] for key in ("f1", "present_recall", "absent_accuracy")}
        logger.info("checkpoint", extra={"step": point["step"], **rates})
    return 0


def cmd_forms(args: argparse.Namespace) -> int:
    """Compare the merged model of every run with its last checkpoint, which is an adapter."""
    data, runs = _validation(), {}
    for run in args.runs:
        merged = predictions_path(_roots()[1], run, SPLIT)
        last = max(
            merged.with_suffix("").glob("checkpoint-*.jsonl"),
            key=lambda path: int(path.stem.rpartition("-")[2]),
            default=None,
        )
        if last is None or not merged.is_file():
            raise SystemExit(f"{run} needs answers of its merged model and of its checkpoints")
        report = compare_forms(data, read_jsonl(merged), read_jsonl(last))
        rounding = result_path(ROUNDING, run)
        runs[run] = {
            "checkpoint": last.stem,
            "merged_answers_sha256": sha256_file(merged),
            "adapter_answers_sha256": sha256_file(last),
            **report,
            "weights": read_json(rounding)["metrics"] if rounding.is_file() else None,
        }
        moved = report["change"]["f1"]
        print(
            f"{run}: F1 {report['merged']['f1']['value']:.3f} merged, "
            f"{report['adapter']['f1']['value']:.3f} as an adapter, {moved['value']:+.3f} "
            f"({moved['low']:+.3f} to {moved['high']:+.3f})"
        )
    path = _write(
        results_dir(repo_root()) / "contracts_forms.json",
        # a list, because the keys of a file are sorted by name
        {"order": args.runs, "runs": runs},
        "the last checkpoint and the merged model of a run have the same trained weights",
    )
    logger.info("compared forms", extra={"path": str(path)})
    return 0


def cmd_rounding(args: argparse.Namespace) -> int:
    """Measure how much of a run's weight change is left after the merge into 16-bit weights."""
    from llmplatform.contracts.adapters import ADAPTER_DIRNAME, MERGED_DIRNAME, adapter_config
    from llmplatform.contracts.forms import kept_by_merge

    ckpt_root = _roots()[0]
    folder = ckpt_root / args.run
    adapter = folder / ADAPTER_DIRNAME
    start = str(adapter_config(adapter)["base_model_name_or_path"])
    kept = kept_by_merge(adapter, Path(model_directory(start, ckpt_root)), folder / MERGED_DIRNAME)
    path = _write(
        result_path(ROUNDING, args.run),
        {"run": args.run, **kept},
        "weights that the adapter changes, before and after the merge",
    )
    print(f"{args.run}: {kept['kept']:.1%} kept, {kept['unchanged']:.1%} of the weights unchanged")
    logger.info("measured the merge", extra={"path": str(path)})
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    """Decide whether a candidate may replace the released version; status 1 when it may not."""
    from llmplatform.contracts.gate import BLOCK, compare_counts, gate_text

    _check_forms(args.released, args.candidate)
    data = _validation()
    released, released_sha256, released_threshold = _served(data, args.released)
    candidate, candidate_sha256, candidate_threshold = _served(data, args.candidate)
    report = compare_counts(data, [released, candidate], load_release_config().gate)
    path = _write(
        result_path(GATE, args.candidate),
        {
            "candidate": args.candidate,
            "released": args.released,
            "candidate_sha256": candidate_sha256,
            "released_sha256": released_sha256,
            "candidate_threshold": candidate_threshold,
            "released_threshold": released_threshold,
            **report,
        },
        "both systems answered every validation question and are judged as they would be served",
    )
    print(gate_text(report))
    logger.info("compared with the released version", extra={"path": str(path)})
    return int(report["verdict"] == BLOCK)


def _small_cost(name: str) -> SmallCost:
    """Return the speed and GPU price recorded when a system answered the validation questions."""
    run, _, last = name.rpartition("/")
    is_checkpoint = last.startswith("checkpoint-")
    timing = predictions_path(_roots()[1], name, SPLIT).with_suffix(".timing.json")
    result = result_path(CHECKPOINTS, run) if is_checkpoint else result_path(SPLIT, name)
    for path in (timing, result):
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; it holds the speed or price of {name}")
    measured = read_json(timing)
    price = read_json(result)["environment"]["hardware"]["gpu_hourly_usd"]
    if not measured["new_answers"] or price is None:
        raise SystemExit(f"{name} has no measured speed on a GPU with a price")
    return SmallCost(measured["new_answers"] / measured["seconds"], float(price))


def _large_report(
    data: EvaluationSet, answers: WindowAnswers, name: str, settings: HandoffSection
) -> dict[str, Any]:
    """Return the hand-off report with the saved answers and requests of the large model."""
    config = load_large_model_config()
    data_root = _roots()[1]
    large, checksum = _answers(config.name, data.contracts)
    calls = read_jsonl(ledger_path(data_root))
    rows = read_jsonl(predictions_path(data_root, config.name, SPLIT))
    usage = api_usage(calls, rows, data.contracts, SPLIT, config)
    _, corpus, split = _load()
    prices = measure_calls(
        calls,
        data,
        example_passages(contracts_in(corpus, split, "train")),
        config,
        SPLIT,
        usage["usd_per_contract"],
        settings.request_tokens,
    )
    return {
        "large_model": config.name,
        "large_sha256": checksum,
        "large_settings_sha256": _large_settings(config.name, SPLIT),
        "pricing": config.provider.pricing.model_dump(),
        **handoff_report(data, answers, large, prices, _small_cost(name), settings),
    }


def cmd_handoff(args: argparse.Namespace) -> int:
    """Fit the confidence of a system and choose below which one its answer is replaced."""
    data, settings = _validation(), load_release_config().handoff
    path = predictions_path(_roots()[1], args.name, SPLIT)
    checksum = _answers(args.name, data.contracts)[1]
    try:
        answers = read_answers(data, read_jsonl(path))
        report = (
            abstain_report(data, answers, settings)[0]
            if args.no_large
            else _large_report(data, answers, args.name, settings)
        )
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    source = path.with_suffix(".source.json")
    # checksum of the adapter or model file that gave the answers
    origin = read_json(source) if source.is_file() else {}
    result = _write(
        result_path(HANDOFF, args.name),
        {"system": args.name, "answers_sha256": checksum, **origin, **report},
        "confidence and threshold are fitted on validation contracts only, on other companies "
        "than those they are applied to; hand-off prices are derived from whole-contract requests",
    )
    chosen = report["chosen"]
    print(
        f"calibration error {report['calibration']['all']['error']:.4f}, "
        f"threshold {chosen['threshold']:.4f}, "
        f"{'answered none' if args.no_large else 'handed off'} {chosen['handed_off']:.1%}"
    )
    if args.no_large:
        print(_abstain_line(args.name, report))
    else:
        volume = chosen["break_even_contracts_per_day"]
        print(
            f"${chosen['usd_per_contract']:.4f} per contract on a fully used GPU, against "
            f"${report['large_only_usd_per_contract']:.4f} for the large model alone; cheaper from "
            + ("no volume" if volume is None else f"{volume:.0f} contracts per day")
        )
    logger.info("fitted the hand-off", extra={"path": str(result)})
    return 0


def _abstain_line(name: str, report: Mapping[str, Any]) -> str:
    """Return the scores before and after abstaining, for companies that chose no threshold."""
    parts = [
        f"{label} {report['before'][key]['value']:.3f} to {report['after'][key]['value']:.3f}"
        for key, label in (
            ("f1", "F1"),
            ("present_recall", "recall"),
            ("absent_accuracy", "absent accuracy"),
        )
    ]
    gain = report["change"]["f1"]
    return f"{name}: {', '.join(parts)}; F1 {gain['value']:+.3f} ({gain['low']:+.3f} to " + (
        f"{gain['high']:+.3f})"
    )


def cmd_abstain(args: argparse.Namespace) -> int:
    """Measure what answering "none" below a threshold gains, for runs of several seeds."""
    _check_forms(*args.runs, *args.compare)
    data, settings = _validation(), load_release_config().handoff
    systems, checksums = {}, {}
    for name in [*args.runs, *args.compare]:
        checksums[name] = _answers(name, data.contracts)[1]
        systems[name] = read_answers(data, read_jsonl(predictions_path(_roots()[1], name, SPLIT)))
    seeds = seeds_report(data, {name: systems[name] for name in args.runs}, settings)
    for name in args.compare:
        seeds["systems"][name] = abstain_report(data, systems[name], settings)[0]
    for name, report in seeds["systems"].items():
        report["answers_sha256"] = checksums[name]
        print(_abstain_line(name, report))
    path = _write(
        results_dir(repo_root()) / "contracts_abstain.json",
        {"runs": args.runs, **seeds},
        "confidence and threshold for every company are chosen on the validation contracts of "
        "other companies",
    )
    logger.info("measured abstaining", extra={"path": str(path)})
    return 0


def _size_report(
    data: EvaluationSet, runs: Sequence[str]
) -> tuple[dict[str, Any], list[Comparison]] | None:
    """Return the scores of a model's runs, its training cost, and its speed, or ``None``."""
    settings, scores, counts = load_release_config().handoff, {}, []
    for name in runs:
        path = predictions_path(_roots()[1], name, SPLIT)
        if not path.is_file():
            continue
        report, item = abstain_report(data, read_answers(data, read_jsonl(path)), settings)
        scores[name] = {key: report[key] for key in ("before", "after")}
        scores[name]["answers_sha256"] = sha256_file(path)
        counts.append(item)
    if runs[0] not in scores:
        return None
    training, serving = _roots()[0] / runs[0], result_path(SERVING, runs[0])
    return {
        "runs": scores,
        "mean_f1": float(np.mean([item["after"]["f1"]["value"] for item in scores.values()])),
        "training": training_cost(training) if training.is_dir() else None,
        "serving": read_json(serving) if serving.is_file() else None,
    }, counts


def cmd_sizes(args: argparse.Namespace) -> int:
    """Compare base models of several sizes, and say which run comes next."""
    settings, data = load_sizes_config(), _validation()
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)
    models: dict[str, dict[str, Any]] = {}
    counts: dict[str, list[Comparison]] = {}
    for item in (settings.reference, *settings.candidates):
        found = _size_report(data, settings.runs(item))
        if found is not None:
            models[item.label], counts[item.label] = found
            models[item.label] |= {"label": item.label, "model": item.model, "run": item.run}
    base = settings.reference.label
    if base not in models:
        raise SystemExit(f"{settings.reference.run} has no answers to the validation questions")
    gpus = {
        model["serving"]["environment"]["hardware"]["gpu_model"]
        for model in models.values()
        if model["serving"]
    }
    if len(gpus) > 1:
        raise SystemExit(f"the speeds are from different GPU types: {', '.join(sorted(gpus))}")
    for label, model in models.items():
        model["serving"] = model["serving"] and model["serving"]["metrics"]
        if label != base:
            level = data.scoring.confidence
            model["lead"] = lead(counts[label], counts[base], weights, level)
    step, runs = next_step(settings, models)
    path = _write(
        _sizes_path(),
        {
            "reference": base,
            "gpu": next(iter(gpus), None),
            # a list, because the keys of a file are sorted by name and not by size
            "models": list(models.values()),
            "next": step,
            "next_runs": runs,
        },
        "validation contracts; confidence and threshold for every company come from the others",
        SIZES_CONFIG_RELPATH,
    )
    logger.info("compared sizes", extra={"path": str(path)})
    print(step)
    return 0


def _sizes_path() -> Path:
    """Return the result of the comparison of sizes."""
    return results_dir(repo_root()) / "contracts_sizes.json"


def cmd_sizes_open(args: argparse.Namespace) -> int:
    """Print the jobs that the comparison of sizes still needs, one per line."""
    path = _sizes_path()
    asked = read_json(path)["metrics"]["next_runs"] if path.is_file() else None

    def has(kind: str, name: str) -> bool:
        return result_path(kind, name).is_file()

    for step, about in open_work(load_sizes_config(), has, asked):
        print(f"{step} {about}".rstrip())
    return 0


def cmd_sizes_run(args: argparse.Namespace) -> int:
    """Print the base model and the run of one training job, or nothing when none is needed."""
    settings = load_sizes_config()
    if args.init:
        runs = {item.model: item.run for item in settings.candidates}
        if args.init not in runs:
            raise SystemExit(f"{args.init} is not a candidate in {SIZES_CONFIG_RELPATH}")
        print(args.init, runs[args.init])
        return 0
    run = run_with_seed(read_json(_sizes_path())["metrics"]["next_runs"], args.seed)
    if run is not None:
        print(model_of(settings, run), run)
    return 0


def _release_store() -> ReleaseStore:
    """Return the directory of releases under the storage root."""
    work = Path(os.environ.get("PLATFORM_ROOT", "~/llmplatform")).expanduser()
    return ReleaseStore(Path(os.environ.get("RELEASE_ROOT", work / "releases")))


def cmd_package(args: argparse.Namespace) -> int:
    """Write the release folder of a checkpoint that passed the gate."""
    run, _, checkpoint = args.system.rpartition("/")
    adapters = _served_adapters(_roots()[0] / run) if run else {}
    if checkpoint not in adapters:
        raise SystemExit(f"{args.system} is not a checkpoint; name it RUN/checkpoint-STEP")
    source = predictions_path(_roots()[1], args.system, SPLIT).with_suffix(".source.json")
    paths = source, result_path(GATE, args.system), result_path(HANDOFF, args.system)
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; score, gate, and hand-off come first")
    answers, gate, handoff = (read_json(path) for path in paths)
    proof = Evidence(args.system, answers["adapter_sha256"], gate["metrics"], handoff["metrics"])
    split_sha256 = sha256_file(repo_root() / load_contracts_config().split.file)
    try:
        release = build_release(
            _release_store(), args.name, adapters[checkpoint], proof, split_sha256, args.accept
        )
    except ReleaseError as error:
        raise SystemExit(f"error: {error}") from error
    print(f"release {release.name}: {release.system}, threshold {release.threshold:.4f}")
    return 0


def cmd_releases(args: argparse.Namespace) -> int:
    """List the releases, or change the one in use."""
    store = _release_store()
    try:
        if args.activate:
            store.activate(args.activate)
        elif args.rollback:
            store.rollback()
        current, previous = store.current(), store.previous()
    except ReleaseError as error:
        raise SystemExit(f"error: {error}") from error
    marks = {
        release.name: mark
        for release, mark in ((current, "in use"), (previous, "earlier"))
        if release is not None
    }
    for name in store.names():
        release = store.load(name)
        mark = marks.get(name, "")
        print(f"{name:12} {release.system:36} threshold {release.threshold:.4f}  {mark}".rstrip())
    return 0


def cmd_release_args(args: argparse.Namespace) -> int:
    """Print the server options for one release, or for two that the load test switches between."""
    from llmplatform.contracts.adapters import server_options, server_rank

    store = _release_store()
    release = store.load(args.release)
    if args.next is None:
        model = model_directory(release.base_model, _roots()[0])
        print("\n".join(server_options(model, {release.name: release.adapter})))
        return 0
    releases = [release, store.load(args.next)]
    flags = ["--enable-lora", "--max-lora-rank", str(server_rank([item.rank for item in releases]))]
    # both releases answer in one batch while the old one finishes
    flags += ["--max-loras", "2", "--max-cpu-loras", "4"]
    model = model_directory(releases[0].base_model, _roots()[0])
    print("\n".join(["--model", model, *(f"--server-arg={flag}" for flag in flags)]))
    return 0


def cmd_load_test(args: argparse.Namespace) -> int:
    """Serve the validation contracts at several loads, and switch and roll back under load."""
    from llmplatform.contracts.load_test import AdapterServer, ContractService, load_report

    settings = load_release_config().load
    # its own pointer file, so that the test does not change the release in use
    store = ReleaseStore(_release_store().root, "load_test.json")
    store.reset()
    service = ContractService(
        _cut(_validation(), args.tokenizer),
        store,
        args.base_url,
        load_contracts_config().training.max_answer_tokens,
        settings.requests_per_contract,
    )
    report = load_report(service, AdapterServer(args.base_url), args.release, args.next, settings)
    path = _write(
        results_dir(repo_root()) / "contracts_load.json",
        report,
        "each level serves every validation contract once from an empty prefix cache, with a fixed "
        "number of contracts at the same time; the large model is not called",
    )
    switch = report["switch"]
    logger.info(
        "load test finished",
        extra={
            "path": str(path),
            "contracts_per_minute_within_limit": report["contracts_per_minute_within_limit"],
            "failed_during_switch": switch["failed"],
        },
    )
    return int(any(item["failed"] for item in [*report["levels"], switch]))


def _release_to_test(name: str) -> Release:
    """
    Return the release in use, unless its test is already open.

    A release that was only packaged is refused, so the test split cannot be used to choose one.
    """
    check_test_is_sealed(TEST, RELEASE_SYSTEM, name)
    store = _release_store()
    try:
        release = store.current()
        if release is None or release.name != name:
            raise ReleaseError(f"release {name} is not in use; activate it first")
        store.verify(release)
    except ReleaseError as error:
        raise SystemExit(f"error: {error}") from error
    if release.split_sha256 != sha256_file(repo_root() / load_contracts_config().split.file):
        raise SystemExit(f"release {name} was made with another split file")
    return release


def cmd_test_answers(args: argparse.Namespace) -> int:
    """Answer the test questions with the adapter of the release in use, without scoring them."""
    from llmplatform.contracts.checkpoints import BATCH_SIZE, tie_answers
    from llmplatform.contracts.predict import run_predictions, server_answerer

    release = _release_to_test(args.release)
    data = _cut(_contracts_of(TEST), args.tokenizer)
    output = predictions_path(_roots()[1], release.name, TEST)
    tie_answers(output, release.adapter)
    # scoring may run on another machine, and the results file names this one
    write_json(output.with_suffix(HARDWARE_SUFFIX), hardware_record(load_compute()).model_dump())
    limit = load_contracts_config().training.max_answer_tokens
    answerer = server_answerer(args.base_url, release.name, limit, args.concurrency)
    count = run_predictions(
        data.contracts, data.windows, data.questions, answerer, output, BATCH_SIZE
    )
    logger.info("answered the test questions", extra={"release": release.name, "new": count})
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    """Score the release in use on the test split: its adapter, confidence, and hand-off."""
    from llmplatform.contracts.checkpoints import check_answers
    from llmplatform.contracts.sealed_test import release_predictions

    release = _release_to_test(args.release)
    data = _contracts_of(TEST)
    checksum = _answers(release.name, data.contracts, TEST)[1]
    output = predictions_path(_roots()[1], release.name, TEST)
    large = None
    if release.threshold > 0 and release.large_model:
        large = _answers(release.large_model, data.contracts, TEST)[0]
        if _large_settings(release.large_model, TEST) != release.large_settings_sha256:
            raise SystemExit(
                f"{release.large_model} answered the test questions with other settings than those "
                "the threshold was chosen with"
            )
    try:
        adapter_sha256 = check_answers(output, release.adapter)
        predictions, report = release_predictions(
            data, release, read_jsonl(output), large, load_release_config().handoff.bins
        )
    except (RuntimeError, ValueError) as error:
        raise SystemExit(f"error: {error}") from error
    config, _, split = _load()
    write_score(
        RELEASE_SYSTEM,
        TEST,
        release.name,
        predictions,
        (config, data.contracts, split),
        HardwareRecord.model_validate(read_json(output.with_suffix(HARDWARE_SUFFIX))),
        {"adapter_sha256": adapter_sha256, "predictions_sha256": checksum, **report},
    )
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    """Combine the results of the release steps into the files the README shows."""
    from llmplatform.contracts.checkpoints import compare_runs

    reference = load_release_config().checkpoints
    curves = {name: item["points"] for name, item in _saved_metrics(CHECKPOINTS).items()}
    systems = _saved_metrics(HANDOFF)
    if not curves and not systems:
        raise SystemExit("no results of the release steps")
    notes = "copied from the results file of each run or system"
    folder = results_dir(repo_root())
    if curves:
        report = compare_runs(curves, reference.reference_run, reference.reference_epochs)
        _write(folder / "contracts_checkpoints.json", report, notes)
    if systems:
        _write(folder / "contracts_handoff.json", {"systems": systems}, notes)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts_release.py``."""
    configure_logging("contracts-release")
    parser = argparse.ArgumentParser(description="From a trained run to a served release.")
    sub = parser.add_subparsers(dest="command", required=True)
    options = sub.add_parser("server-args", help="print the server options for a run's checkpoints")
    options.set_defaults(func=cmd_server_args)
    checkpoints = sub.add_parser("checkpoints", help="score every checkpoint of a run")
    checkpoints.add_argument("--base-url", required=True, help="server of the checkpoints")
    checkpoints.add_argument("--concurrency", type=int, default=64)
    checkpoints.add_argument("--tokenizer", default=None, help="tokenizer that cuts the windows")
    checkpoints.add_argument("--answers-only", action="store_true", help="write no scores")
    checkpoints.set_defaults(func=cmd_checkpoints)
    for command in (options, checkpoints):
        command.add_argument("--run", required=True, help="directory under the checkpoint root")
    forms = sub.add_parser("forms", help="compare merged models with the same weights as adapters")
    forms.add_argument("--runs", nargs="+", required=True, help="runs with answers in both forms")
    forms.set_defaults(func=cmd_forms)
    rounding = sub.add_parser("rounding", help="weight change that is left after the merge")
    rounding.add_argument("--run", required=True, help="run with an adapter and a merged model")
    rounding.set_defaults(func=cmd_rounding)
    gate = sub.add_parser("gate", help="compare a candidate with the released version")
    gate.add_argument("--candidate", required=True, help="system, such as RUN/checkpoint-500")
    gate.add_argument(
        "--released", required=True, help=f"system in use, or {WORD_RANKER} for the first release"
    )
    gate.set_defaults(func=cmd_gate)
    handoff = sub.add_parser("handoff", help="fit the confidence and choose the threshold")
    handoff.add_argument("--name", required=True, help="system, such as RUN/checkpoint-500")
    handoff.add_argument(
        "--no-large", action="store_true", help='answer "none" instead of asking a large model'
    )
    handoff.set_defaults(func=cmd_handoff)
    abstain = sub.add_parser("abstain", help='scores with "none" for unsure answers, over seeds')
    abstain.add_argument("--runs", nargs="+", required=True, help="runs that differ by the seed")
    abstain.add_argument("--compare", nargs="*", default=[], help="other systems for the table")
    abstain.set_defaults(func=cmd_abstain)
    package = sub.add_parser("package", help="write the release folder of a checkpoint")
    package.add_argument("--name", required=True, help="version, such as v1")
    package.add_argument("--system", required=True, help="RUN/checkpoint-STEP that passed the gate")
    package.add_argument("--accept", action="append", default=[], help="listed drop to accept")
    package.set_defaults(func=cmd_package)
    releases = sub.add_parser("releases", help="list the releases, or change the one in use")
    change = releases.add_mutually_exclusive_group()
    change.add_argument("--activate", metavar="NAME", default=None)
    change.add_argument("--rollback", action="store_true")
    releases.set_defaults(func=cmd_releases)
    release_args = sub.add_parser("release-args", help="print the server options for a release")
    release_args.set_defaults(func=cmd_release_args)
    load = sub.add_parser("load-test", help="measure the load, switch the release, and roll back")
    load.add_argument("--base-url", required=True)
    load.add_argument("--tokenizer", default=None, help="tokenizer that cuts the windows")
    load.set_defaults(func=cmd_load_test)
    answers = sub.add_parser("test-answers", help="answer the test questions with a release")
    answers.add_argument("--base-url", required=True, help="server of the release's adapter")
    answers.add_argument("--concurrency", type=int, default=64)
    answers.add_argument("--tokenizer", default=None, help="tokenizer that cuts the windows")
    answers.set_defaults(func=cmd_test_answers)
    test = sub.add_parser("test", help="score a release on the test split, once")
    test.set_defaults(func=cmd_test)
    for command in (release_args, load, answers, test):
        command.add_argument("--release", required=True, help="name of the release")
    release_args.add_argument("--next", default=None, help="release that the load test switches to")
    load.add_argument("--next", required=True, help="release to switch to")
    sizes = sub.add_parser("sizes", help="compare base models of several sizes")
    sizes.set_defaults(func=cmd_sizes)
    still_open = sub.add_parser("sizes-open", help="jobs that the comparison of sizes still needs")
    still_open.set_defaults(func=cmd_sizes_open)
    job = sub.add_parser("sizes-run", help="base model and run of a job of that comparison")
    which = job.add_mutually_exclusive_group(required=True)
    which.add_argument("--init", help="candidate, trained with the first seed")
    which.add_argument("--seed", type=int, help="further seed that the comparison may ask for")
    job.set_defaults(func=cmd_sizes_run)
    summary = sub.add_parser("summary", help="combine the results for the README")
    summary.set_defaults(func=cmd_summary)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
