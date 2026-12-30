"""Command-line entry point for contract extraction: split, data, predictions, and scores."""

import argparse
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llmplatform.common.checkpoints import is_complete, mark_complete
from llmplatform.common.compute import hardware_record, load_compute
from llmplatform.common.config import config_ref
from llmplatform.common.hardware import HardwareRecord, package_versions
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, read_jsonl, write_json, write_jsonl
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.models import load_models, resolve_model, revision_of
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.common.results import build_results, read_code_version, write_results
from llmplatform.common.settings import read_secret
from llmplatform.contracts.config import CONFIG_RELPATH, ContractsConfig, load_contracts_config
from llmplatform.contracts.scoring import ContractInfo, Predictions, score
from llmplatform.contracts.source import Contract, Corpus, fetch, read_corpus
from llmplatform.contracts.split import Split, contracts_in, draw_split, read_split, write_split

logger = logging.getLogger(__name__)

# ============= Constants =============

PACKAGES = ["numpy", "torch", "transformers", "trl", "peft", "vllm", "llama-cpp-python"]
DATA_SUBDIR = "contracts"
RESULTS_SUBDIR = "contracts"
EVALUATED_SPLITS = ("validation", "test")


# ============= Inputs =============


def _roots() -> tuple[Path, Path]:
    """Return ``(ckpt_root, data_root)`` from the job environment."""
    work = Path(os.environ.get("PLATFORM_ROOT", "~/llmplatform")).expanduser()
    return Path(os.environ.get("CKPT_ROOT", work / "checkpoints")), Path(
        os.environ.get("DATA_ROOT", work / "data")
    )


def _load() -> tuple[ContractsConfig, Corpus, Split]:
    """Return the config, the corpus (downloaded once), and the committed split."""
    config = load_contracts_config()
    archive = fetch(config.source, _roots()[1] / DATA_SUBDIR / "source")
    return (
        config,
        read_corpus(config.source, archive),
        read_split(repo_root() / config.split.file),
    )


def _tokenizer(path: str | None) -> Any:
    """Load the tokenizer that defines the windows: the small model's, unless a path is given."""
    from transformers import AutoTokenizer

    if path:
        return AutoTokenizer.from_pretrained(path)
    models = load_models()
    name = models.roles["student_base"]
    return AutoTokenizer.from_pretrained(
        resolve_model(models, name, _roots()[0]), revision=revision_of(models, name)
    )


def predictions_path(data_root: Path, name: str, split: str) -> Path:
    """Return the file holding a model's raw answers for a split."""
    return data_root / DATA_SUBDIR / "predictions" / split / f"{name}.jsonl"


def ledger_path(data_root: Path) -> Path:
    """Return the file that records every paid request; the spending limit covers all of it."""
    return data_root / DATA_SUBDIR / "api_calls.jsonl"


# ============= Results =============


def result_path(split: str, name: str) -> Path:
    """Return the results file of one system on one split."""
    return results_dir(repo_root()) / RESULTS_SUBDIR / split / f"{name}.json"


def check_test_is_sealed(split: str, name: str, release: str | None) -> None:
    """
    Allow the test split once per released version.

    Raises ``SystemExit`` when a test run names no release or its results already exist.
    """
    if split != "test":
        return
    if not release:
        raise SystemExit("the test split needs --release: it is opened once per released version")
    if result_path(split, f"{release}-{name}").is_file():
        raise SystemExit(f"the test split was already opened for {name} in release {release}")


def check_test_system(split: str, name: str) -> None:
    """
    Allow only models that were not trained here on the test split.

    A trained model is tested as a release, with its adapter and hand-off, by the release commands.
    """
    from llmplatform.contracts.large_model import load_large_model_config

    if split != "test":
        return
    spec = load_models().models.get(name)
    if name != load_large_model_config().name and (spec is None or spec.kind != "hub"):
        raise SystemExit(
            f"{name} is not a reference model; test a trained model as a release with "
            "scripts/contracts_release.py"
        )


def write_score(
    name: str,
    split_name: str,
    release: str | None,
    predictions: Predictions,
    context: tuple[ContractsConfig, Sequence[Contract], Split],
    hardware: HardwareRecord,
    extra: dict[str, Any],
) -> Path:
    """Score one system on a whole split and write its results file."""
    config, contracts, split = context
    root = repo_root()
    info = {row.title: ContractInfo(row.group, row.type) for row in split.rows}
    metrics = {
        "system": name,
        "split": split_name,
        "release": release,
        "split_sha256": sha256_file(root / config.split.file),
        **score(contracts, predictions, info, config.scoring),
        **extra,
    }
    result = build_results(
        f"contracts_{split_name}_{name}",
        metrics,
        config_ref(root / CONFIG_RELPATH, root),
        hardware,
        package_versions(PACKAGES),
        notes="every clause question of every contract in the split, at the natural absent rate",
    )
    path = result_path(split_name, f"{release}-{name}" if release else name)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_results(path, result)
    overall = metrics["overall"]
    logger.info(
        "scored",
        extra={"system": name, "path": str(path)}
        | {key: overall[key]["value"] for key in ("f1", "present_recall", "absent_accuracy")},
    )
    return path


# ============= Commands =============


def cmd_split(args: argparse.Namespace) -> int:
    """Draw the split again and compare it with the committed file, or write it."""
    config = load_contracts_config()
    archive = fetch(config.source, _roots()[1] / DATA_SUBDIR / "source")
    split = draw_split(read_corpus(config.source, archive), config)
    path = repo_root() / config.split.file
    if args.write:
        write_split(path, split, config)
        return 0
    if read_split(path) != split:
        raise SystemExit(f"{path} differs from a fresh draw")
    print(f"{path.name} matches a fresh draw")
    return 0


def cmd_data(args: argparse.Namespace) -> int:
    """Write the SFT, GRPO, and probe files and a manifest with counts."""
    from llmplatform.contracts.examples import RowBuilder, build_rows, list_cases
    from llmplatform.contracts.windows import cut_all

    config, corpus, split = _load()
    tokenizer = _tokenizer(args.tokenizer)
    train = contracts_in(corpus, split, "train")
    validation = contracts_in(corpus, split, "validation")
    if args.limit:
        train, validation = train[: args.limit], validation[: args.limit]

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    builder = RowBuilder([*train, *validation], corpus.questions, count_tokens, config.training)
    cases = [
        list_cases(contracts, cut_all(contracts, tokenizer, config.windows))
        for contracts in (train, validation)
    ]
    rows = build_rows(cases[0], cases[1], builder)
    folder = _roots()[1] / DATA_SUBDIR
    files = {}
    for name, items in rows.items():
        write_jsonl(folder / name, items)
        files[name] = {"rows": len(items), "sha256": sha256_file(folder / name)}
    present = sum(bool(case.marked) for case in cases[0])
    manifest = {
        "split_sha256": sha256_file(repo_root() / config.split.file),
        "train_cases": len(cases[0]),
        "train_present_cases": present,
        "dropped_over_token_limit": dict(builder.dropped),
        "files": files,
    }
    write_json(folder / "manifest.json", manifest)
    logger.info("wrote training files", extra=manifest)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    """Answer every question of a split with a model and append the raw answers."""
    from llmplatform.contracts.predict import hf_answerer, run_predictions, server_answerer
    from llmplatform.contracts.windows import cut_all

    check_test_system(args.split, args.name)
    check_test_is_sealed(args.split, args.name, args.release)
    config, corpus, split = _load()
    contracts = contracts_in(corpus, split, args.split)
    if args.limit:
        contracts = contracts[: args.limit]
    limit = config.training.max_answer_tokens
    if args.base_url:
        answerer = server_answerer(args.base_url, args.name, limit, args.concurrency)
    else:
        answerer = hf_answerer(args.model_path, args.max_new_tokens or limit, args.cpu)
    output = predictions_path(_roots()[1], args.name, args.split)
    started = time.monotonic()
    count = run_predictions(
        contracts,
        cut_all(contracts, _tokenizer(args.tokenizer), config.windows),
        corpus.questions,
        answerer,
        output,
        args.batch_size,
    )
    timing = {"new_answers": count, "seconds": time.monotonic() - started}
    if count:  # a run that finds every answer there keeps the speed that was measured
        write_json(output.with_suffix(".timing.json"), timing)
    logger.info("answered", extra=timing)
    return 0


def _token_offsets(name: str, revision: str | None) -> Any:
    """Return a function that gives the character range of every token of a text."""
    from transformers import AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(name, revision=revision)

    def offsets(text: str) -> Any:
        encoded = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return encoded["offset_mapping"]

    return offsets


def cmd_large(args: argparse.Namespace) -> int:
    """Answer every question of a split with the hosted large model, within its limits."""
    from llmplatform.contracts.large_model import (
        Budget,
        LargeModelRun,
        Outputs,
        api_usage,
        example_passages,
        finished,
        load_large_model_config,
        projected_usd,
    )

    settings = load_large_model_config()
    provider = settings.provider
    check_test_is_sealed(args.split, settings.name, args.release)
    data_root = _roots()[1]
    budget = Budget(ledger_path(data_root), provider.label, provider.max_total_usd)
    output = predictions_path(data_root, settings.name, args.split)
    output.parent.mkdir(parents=True, exist_ok=True)
    problem = None
    try:
        api_key = read_secret(provider.key_variable, args.env_file)
        _, corpus, split = _load()
        contracts = contracts_in(corpus, split, args.split)
        run = LargeModelRun(
            settings,
            corpus.questions,
            example_passages(contracts_in(corpus, split, "train")),
            _token_offsets(
                args.tokenizer or settings.tokenizer,
                None if args.tokenizer else settings.tokenizer_revision,
            ),
            api_key,
            Outputs(output, budget, args.split),
        )
        if args.split == "test":
            chosen = Outputs(predictions_path(data_root, settings.name, "validation"), budget, "")
            if chosen.recorded_settings() != run.fingerprint:
                raise RuntimeError("the test split needs the settings of the validation run")
        run.run(contracts[: args.limit])
    except RuntimeError as error:
        problem = error
    if not output.is_file():
        raise SystemExit(f"error: {problem or 'no contracts to answer'}")
    rows = read_jsonl(output)
    usage = api_usage(budget.rows(), rows, contracts, args.split, settings)
    text = (
        f"{usage['contracts']} of {len(contracts)} contracts answered, "
        f"{usage['contracts_split']} of them in parts, in {usage['requests']} requests "
        f"for ${usage['usd']:.2f}"
    )
    if 0 < usage["contracts"] < len(contracts):
        whole, _ = finished(contracts, rows)
        text += f", projected ${projected_usd(usage['usd'], whole, contracts):.2f} for all"
    print(f"{text}; ${budget.spent:.2f} of ${budget.limit_usd:.2f} spent at {provider.label}")
    if problem:
        raise SystemExit(f"stopped: {problem}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """Score the saved answers of a model on a whole split."""
    from llmplatform.contracts.large_model import api_usage, load_large_model_config
    from llmplatform.contracts.predict import collect

    check_test_system(args.split, args.name)
    check_test_is_sealed(args.split, args.name, args.release)
    config, corpus, split = _load()
    contracts = contracts_in(corpus, split, args.split)
    path = predictions_path(_roots()[1], args.name, args.split)
    rows = read_jsonl(path)
    predictions, quality = collect(contracts, rows)
    extra = {"answers": quality, "predictions_sha256": sha256_file(path)}
    source = path.with_suffix(".source.json")
    if source.is_file():  # checksum of the file that gave the answers
        extra |= read_json(source)
    large = load_large_model_config()
    if args.name == large.name:
        calls = read_jsonl(ledger_path(_roots()[1]))
        extra["api"] = api_usage(calls, rows, contracts, args.split, large)
    write_score(
        args.name,
        args.split,
        args.release,
        predictions,
        (config, contracts, split),
        hardware_record(load_compute()),
        extra,
    )
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    """Score the baselines that need no language model."""
    from llmplatform.contracts.baselines import SentenceRanker, always_none

    config, corpus, split = _load()
    contracts = contracts_in(corpus, split, args.split)
    names = ("always_none", "word_ranker", "word_ranker_always_quotes")
    for name in names:
        check_test_is_sealed(args.split, name, args.release)
    ranker = SentenceRanker(config.scoring).fit(contracts_in(corpus, split, "train"))
    systems = (
        always_none(contracts),
        ranker.predict(contracts),
        ranker.predict(contracts, o_always_quote=True),
    )
    hardware = hardware_record(load_compute())
    for name, predictions in zip(names, systems, strict=True):
        context = (config, contracts, split)
        write_score(name, args.split, args.release, predictions, context, hardware, {})
    return 0


def cmd_check_part(args: argparse.Namespace) -> int:
    """Print whether a part of the check job is finished and its folder, or mark it finished."""
    from llmplatform.contracts.check_parts import claim_folder, part_key

    ckpt_root = _roots()[0]
    if args.finish:
        mark_complete(ckpt_root / args.finish)
        return 0
    key = part_key(hardware_record(load_compute()).gpu_model, args.input, args.arguments)
    folder = claim_folder(ckpt_root / "check", args.name, key, read_code_version()[0])
    print("finished" if is_complete(folder) else "open", folder.relative_to(ckpt_root))
    return 0


def speed_path(init: str | None) -> Path:
    """Return the result of the check job, or of its check of another base model."""
    folder = results_dir(repo_root())
    if init is None:
        return folder / "contracts_speed.json"
    return folder / RESULTS_SUBDIR / "speed" / f"{init}.json"


def cmd_speed(args: argparse.Namespace) -> int:
    """Turn the short runs of the check job into speeds and projected hours."""
    from llmplatform.contracts.answers import parse_answer
    from llmplatform.contracts.check_parts import PART_FILENAME
    from llmplatform.contracts.speed import RUNS, SFT_RUN, speed_report

    root = repo_root()
    ckpt_root, data_root = _roots()
    hardware = hardware_record(load_compute())
    names = [SFT_RUN] if args.init else list(RUNS)
    folders = {name: ckpt_root / folder for name, folder in zip(names, args.runs, strict=True)}
    answers = predictions_path(data_root, args.answers, "validation")
    report = speed_report(
        folders,
        read_json(data_root / DATA_SUBDIR / "manifest.json"),
        read_json(answers.with_suffix(".timing.json")),
        hardware.gpu_count or 1,
    )
    unread = [parse_answer(row["answer"]) is None for row in read_jsonl(answers)]
    report["answers_malformed"] = sum(unread) / len(unread)
    # parts of an earlier check were measured with the code of that time
    for name, folder in folders.items():
        report["training"][name]["git_sha"] = read_json(folder / PART_FILENAME)["git_sha"]
    result = build_results(
        f"contracts_speed_{args.init}" if args.init else "contracts_speed",
        report,
        config_ref(root / CONFIG_RELPATH, root),
        hardware,
        package_versions(PACKAGES),
        notes="measured on 50 optimizer steps after 10 warm-up steps; full-run hours are projected",
    )
    write_results(speed_path(args.init), result)
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    """Read the results of the check job: jobs per run, and whether to go on."""
    from llmplatform.contracts.sizes import load_sizes_config
    from llmplatform.contracts.speed import run_plan, sizes_plan

    models = args.init
    if args.sizes:
        models = [item.model for item in load_sizes_config().candidates]
    stop, checks = False, {}
    for init in models or [None]:
        path = speed_path(init)
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; the check job writes it at its end")
        result = read_json(path)
        hardware = result["environment"]["hardware"]
        place = f"{hardware['gpu_model']}, code {result['git_sha']}, {result['timestamp_utc']}"
        print(f"{init}: {place}" if init else place)
        text, problem = run_plan(
            result["metrics"]["training"],
            hardware["gpu_memory_gb"],
            load_compute().slurm.time_limit,
        )
        print(text)
        stop, checks[init] = stop or problem, result["metrics"]
    if models:
        text, problem = sizes_plan(checks)
        print(text)
        stop = stop or problem
    return int(stop)


def cmd_throughput(args: argparse.Namespace) -> int:
    """Answer the validation questions without a server, and write the speed and the cost."""
    from transformers import AutoTokenizer

    from llmplatform.contracts.predict import questions_of
    from llmplatform.contracts.throughput import (
        measure,
        open_engine,
        prompt_tokens,
        sampling,
        share_equal,
        throughput_report,
        weights_gib,
    )
    from llmplatform.contracts.windows import cut_all

    config, corpus, split = _load()
    contracts = contracts_in(corpus, split, "validation")
    if args.limit:
        contracts = contracts[: args.limit]
    windows = cut_all(contracts, _tokenizer(args.tokenizer), config.windows)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = prompt_tokens(contracts, windows, corpus.questions, tokenizer)
    options = sampling(config.training.max_answer_tokens)
    passes, answers = measure(open_engine(args.model), prompts, options, args.repeats)
    hardware = hardware_record(load_compute())
    report = {
        "system": args.name,
        "weights_gib": weights_gib(Path(args.model)),
        **throughput_report(passes, len(contracts), hardware.gpu_hourly_usd),
    }
    saved = predictions_path(_roots()[1], args.name, "validation")
    if saved.is_file():
        questions = questions_of(contracts, windows, corpus.questions)
        report["same_as_scored"] = share_equal(questions, answers, read_jsonl(saved))
    logger.info("measured", extra=report)
    if args.limit:
        return 0
    root = repo_root()
    result = build_results(
        f"contracts_serving_{args.name}",
        report,
        config_ref(root / CONFIG_RELPATH, root),
        hardware,
        package_versions(PACKAGES),
        notes="all validation questions given to vLLM at once, from an empty prefix cache",
    )
    write_results(results_dir(root) / RESULTS_SUBDIR / "serving" / f"{args.name}.json", result)
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    """Combine the results of every system on a split into the file the README shows."""
    root = repo_root()
    config = load_contracts_config()
    systems = {}
    for path in sorted((results_dir(root) / RESULTS_SUBDIR / args.split).glob("*.json")):
        data = read_json(path)
        metrics = data["metrics"]
        systems[path.stem] = {
            "overall": metrics["overall"],
            "contracts": metrics["contracts"],
            "split_sha256": metrics["split_sha256"],
            "git_sha": data["git_sha"],
            "run_id": data["run_id"],
            **{key: metrics[key] for key in ("api", "handoff") if key in metrics},
        }
    if not systems:
        raise SystemExit(f"no results for the {args.split} split")
    current = sha256_file(root / config.split.file)
    stale = [name for name, item in systems.items() if item["split_sha256"] != current]
    if stale:
        raise SystemExit(f"scored on another split file: {', '.join(stale)}")
    result = build_results(
        f"contracts_{args.split}",
        {"split": args.split, "split_sha256": current, "systems": systems},
        config_ref(root / CONFIG_RELPATH, root),
        hardware_record(load_compute()),
        package_versions(PACKAGES),
        notes="scores are copied from the results file of each system",
    )
    write_results(results_dir(root) / f"contracts_{args.split}.json", result)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts.py``."""
    configure_logging("contracts")
    parser = argparse.ArgumentParser(description="Contract clause extraction commands.")
    sub = parser.add_subparsers(dest="command", required=True)
    split = sub.add_parser("split", help="compare the committed split with a fresh draw")
    split.add_argument("--write", action="store_true", help="write the file instead")
    split.set_defaults(func=cmd_split)
    data = sub.add_parser("data", help="write the training files")
    data.add_argument("--limit", type=int, default=None, help="contracts per split, for tests")
    data.set_defaults(func=cmd_data)
    predict = sub.add_parser("predict", help="answer every question of a split")
    predict.add_argument("--name", required=True, help="system name, also the served model name")
    predict.add_argument("--model-path", default=None)
    predict.add_argument("--base-url", default=None, help="chat server; else the model is loaded")
    predict.add_argument("--concurrency", type=int, default=64)
    predict.add_argument("--batch-size", type=int, default=512)
    predict.add_argument("--max-new-tokens", type=int, default=None)
    predict.add_argument("--limit", type=int, default=None, help="contracts, for tests")
    predict.add_argument("--cpu", action="store_true")
    predict.set_defaults(func=cmd_predict)
    large = sub.add_parser("large", help="answer every question of a split with the hosted model")
    large.add_argument("--limit", type=int, default=None, help="contracts, to see the price first")
    large.add_argument("--env-file", default=None, help="file with the API key, if not exported")
    large.set_defaults(func=cmd_large)
    scored = sub.add_parser("score", help="score saved answers")
    scored.add_argument("--name", required=True)
    scored.set_defaults(func=cmd_score)
    baselines = sub.add_parser("baselines", help="score the baselines without a language model")
    baselines.set_defaults(func=cmd_baselines)
    part = sub.add_parser("check-part", help="find or claim the folder of a part of the check job")
    part.add_argument("--name", default=None)
    part.add_argument("--input", type=Path, action="append", default=[], help="file it depends on")
    part.add_argument("--finish", default=None, metavar="FOLDER", help="mark a part as finished")
    part.add_argument("arguments", nargs="*", help="settings it depends on, after --")
    part.set_defaults(func=cmd_check_part)
    speed = sub.add_parser("speed", help="summarize the short runs of the check job")
    speed.add_argument("--runs", nargs="+", required=True, help="folders of the SFT and GRPO runs")
    speed.add_argument("--answers", required=True, help="name of the timed answers")
    speed.add_argument("--init", default=None, help="other base model, with its SFT run only")
    speed.set_defaults(func=cmd_speed)
    plan = sub.add_parser("plan", help="read the check job's result: go on or stop, and jobs")
    plan.add_argument("--init", action="append", help="other base model that was checked")
    plan.add_argument("--sizes", action="store_true", help="all models of the comparison of sizes")
    plan.set_defaults(func=cmd_plan)
    clock = sub.add_parser("throughput", help="speed and cost of a model without a server")
    clock.add_argument("--name", required=True, help="run or system that the model belongs to")
    clock.add_argument("--model", required=True, help="folder of the merged model")
    clock.add_argument("--repeats", type=int, default=3, help="passes over all questions")
    clock.add_argument("--limit", type=int, default=None, help="contracts, for a check")
    clock.set_defaults(func=cmd_throughput)
    summary = sub.add_parser("summary", help="combine the results of a split")
    summary.set_defaults(func=cmd_summary)
    for command in (data, predict, large, clock):
        command.add_argument("--tokenizer", default=None, help="tokenizer that cuts the windows")
    for command in (predict, large, scored, baselines, summary):
        command.add_argument("--split", choices=EVALUATED_SPLITS, default="validation")
    for command in (predict, large, scored, baselines):
        command.add_argument("--release", default=None, help="required for the test split")
    args = parser.parse_args(argv)
    if args.command == "predict" and not (args.base_url or args.model_path):
        parser.error("predict needs --base-url or --model-path")
    if args.command == "check-part" and not (args.name or args.finish):
        parser.error("check-part needs --name or --finish")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
