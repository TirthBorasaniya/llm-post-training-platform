"""Command-line entry point for the files of the clause finder."""

import argparse
import logging
import os
import shutil
import time
from pathlib import Path

from llmplatform.common.compute import hardware_record, load_compute
from llmplatform.common.config import config_ref
from llmplatform.common.hardware import package_versions
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_appended, read_json, read_jsonl, write_json
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.common.results import build_results, write_results
from llmplatform.contracts.abstain import pair_report
from llmplatform.contracts.answers import window_prompt
from llmplatform.contracts.bundle import (
    CONFIG_RELPATH,
    Bundle,
    ExampleText,
    RecordingModel,
    answer_examples,
    common_clauses,
    earlier_build,
    load_demo_config,
    open_bundle,
    pick_examples,
    quantize_checkpoint,
    write_bundle,
)
from llmplatform.contracts.cli import _load, _roots, predictions_path, result_path
from llmplatform.contracts.cli import main as contracts_main
from llmplatform.contracts.confidence import AbstainRule
from llmplatform.contracts.finder import GgufModel, Reply, find_clauses, prompt_key
from llmplatform.contracts.live import load_host
from llmplatform.contracts.predict import copies_answerer, questions_of, run_predictions
from llmplatform.contracts.release_cli import HANDOFF, SPLIT, _validation, _write
from llmplatform.contracts.release_cli import main as release_main
from llmplatform.contracts.release_config import load_release_config
from llmplatform.contracts.split import contracts_in
from llmplatform.contracts.windows import cut_contract
from llmplatform.quantize.gguf import CONVERT_SCRIPT

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_FOLDER = ".cache/contracts-demo"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp"
# windows that each copy of the model answers before the answers are saved
WINDOWS_PER_SAVE = 4
TIME_FILE = "contracts_demo_time.json"
QUALITY_FILE = "contracts_demo_quality.json"
SAMPLE_NAME = "sample"
# answers of an earlier version, which saved no token statistics
PLAIN_SUFFIX = ".plain.jsonl"
MODEL_CARD_RELPATH = "demo/model_card.md"


# ============= Commands =============


def llama_cpp_dir(path: str | None) -> Path:
    """Return the llama.cpp checkout with the converter, or say how to get it."""
    from llmplatform.quantize.config import load_quantize

    folder = Path(path or os.environ.get("LLAMA_CPP_DIR") or repo_root() / ".cache/llama.cpp")
    if not (folder / CONVERT_SCRIPT).is_file():
        tag = load_quantize().gguf.llama_cpp_tag
        raise SystemExit(
            f"no converter in {folder}; run: "
            f"git clone --depth 1 --branch {tag} {LLAMA_CPP_URL} {folder}"
        )
    return folder


def quantized_name(run: str, quant_type: str) -> str:
    """Return the name under which the answers of the quantized model are saved and scored."""
    return f"{run}_{quant_type.lower()}"


def fitted_rule(name: str, model_sha256: str) -> AbstainRule | None:
    """Return the rule that was fitted on the answers of a model file, or ``None`` before that."""
    path = result_path(HANDOFF, name)
    report = read_json(path)["metrics"] if path.is_file() else {}
    if report.get("model_sha256") != model_sha256:
        logger.warning("no threshold for this model file yet, so the page shows every quote")
        return None
    chosen = {"threshold": report["chosen"]["threshold"], "confidence": report["confidence"]}
    return AbstainRule.from_dict(chosen)


def cmd_build(args: argparse.Namespace) -> int:
    """Quantize a merged model, answer the examples with it, and write the files of the page."""
    settings = load_demo_config()
    output = Path(args.output)
    known: dict[str, Reply] = {}
    if args.keep:
        path, known = earlier_build(output)
    else:
        tools = llama_cpp_dir(args.llama_cpp_dir)
    config, corpus, split = _load()
    texts = pick_examples(corpus, split, settings.examples)
    common = common_clauses(contracts_in(corpus, split, "train"), settings.common_share)
    if not args.keep:
        checkpoint = Path(args.checkpoint or _roots()[0] / args.name / "merged")
        path = quantize_checkpoint(checkpoint, args.name, output, settings.quant_type, tools)
    limit = config.training.max_answer_tokens
    model = GgufModel(path, settings.context_tokens, limit, args.threads or settings.threads)
    checksum = sha256_file(path)
    rule = fitted_rule(quantized_name(args.name, settings.quant_type), checksum)
    sample = ExampleText(label=SAMPLE_NAME, title=settings.sample, text=settings.sample_text())
    (*examples, _), answers = answer_examples(
        [*texts, sample], corpus.questions, model, config.windows, settings.max_parts, known, rule
    )
    bundle = Bundle(
        name=args.name,
        file=path.name,
        sha256=checksum,
        quant_type=settings.quant_type,
        dataset=config.source.dataset,
        license=config.source.license,
        windows=config.windows,
        context_tokens=settings.context_tokens,
        max_answer_tokens=limit,
        questions=corpus.questions,
        common=common,
        examples=examples,
        answers=answers,
        # the sample fits into one window
        sample_tokens={
            clause: answers[prompt_key(window_prompt(sample.text, clause, question))]["tokens"]
            for clause, question in corpus.questions.items()
        },
        abstain=rule.to_dict() if rule else None,
    )
    # the folder can be uploaded as it is
    shutil.copyfile(repo_root() / MODEL_CARD_RELPATH, output / "README.md")
    print(write_bundle(output, bundle))
    return 0


def cmd_time(args: argparse.Namespace) -> int:
    """
    Time the page's searches for the common clause types on this machine.

    The first text is the sample of the page, and the others are its examples. The file also holds
    the time that the page would have announced.
    """
    settings = load_demo_config()
    bundle, _ = open_bundle(args.bundle, Path(args.bundle))
    threads = args.threads or settings.threads
    host = load_host(args.bundle, bundle, settings, threads, Path(args.bundle))
    questions = {clause: bundle.questions[clause] for clause in bundle.common}
    texts = {SAMPLE_NAME: settings.sample_text()}
    texts |= {example.label: example.text for example in bundle.examples}
    rows = []
    for name, text in texts.items():
        written = bundle.sample_length(questions) if name == SAMPLE_NAME else None
        plan = host.plan(text, questions, bundle.windows, written)
        started = time.monotonic()
        states = find_clauses(
            text, questions, host.model, bundle.windows, host.parts, rule=bundle.rule
        )
        *_, last = states
        row = {
            "text": name,
            "words": len(text[: plan.end].split()),
            "parts": last.parts,
            "seconds": time.monotonic() - started,
            "expected_seconds": plan.seconds,
            "clause_types_found": sum(bool(found.spans) for found in last.findings.values()),
        }
        logger.info("timed", extra=row)
        rows.append(row)
    root = repo_root()
    metrics = {
        "model_sha256": bundle.sha256,
        "threads": threads,
        "clause_types": len(questions),
        "tokens_read_per_second": 1 / host.speed.read,
        "tokens_written_per_second": 1 / host.speed.write,
        "parts_in_time_limit": host.parts,
        "texts": rows,
    }
    result = build_results(
        "contracts_demo_time",
        metrics,
        config_ref(root / CONFIG_RELPATH, root),
        hardware_record(load_compute()),
        package_versions(["llama-cpp-python"]),
        notes="searches as on the page of the clause finder, one after the other",
    )
    print(write_results(results_dir(root) / TIME_FILE, result))
    return 0


def answer_validation(args: argparse.Namespace) -> str:
    """
    Answer every validation question with the quantized model, and return the name of the answers.

    The model, its library, the windows, and the prompts are those of the page. Unlike the page,
    it reads every contract to the end. A stopped run continues where it ended. Answers that were
    saved without token statistics are set aside, and the model adds the statistics to them.
    """
    bundle, path = open_bundle(args.bundle, Path(args.bundle))
    _, corpus, split = _load()
    contracts = contracts_in(corpus, split, SPLIT)
    name = quantized_name(bundle.name, bundle.quant_type)
    output = predictions_path(_roots()[1], name, SPLIT)
    plain = output.with_suffix(PLAIN_SUFFIX)
    record, source = output.with_suffix(".source.json"), {"model_sha256": bundle.sha256}
    saved = [file for file in (output, plain) if file.is_file()]
    if saved and (not record.is_file() or read_json(record) != source):
        raise SystemExit(f"{saved[0]} has answers of another model file; move it away first")
    write_json(record, source)
    if output.is_file() and any("first" not in row for row in read_appended(output)):
        output.rename(plain)
    threads = args.threads or load_demo_config().threads
    models = [
        GgufModel(path, bundle.context_tokens, bundle.max_answer_tokens, threads)
        for _ in range(max(1, args.cpus // threads))
    ]
    windows = {
        contract.title: cut_contract(contract, models[0].offsets(contract.text), bundle.windows)
        for contract in contracts
    }
    answers = {
        (row["title"], row["start"], row["end"], row["clause"]): {"answer": row["answer"]}
        for row in (read_jsonl(plain) if plain.is_file() else [])
    }
    known = {
        prompt_key(prompt): answers[question]
        for window, clause, prompt in questions_of(contracts, windows, bundle.questions)
        if (question := (window.title, window.start, window.end, clause)) in answers
    }
    group = len(bundle.questions)
    started = time.monotonic()
    count = run_predictions(
        contracts,
        windows,
        bundle.questions,
        copies_answerer([RecordingModel(model, known) for model in models], group),
        output,
        WINDOWS_PER_SAVE * len(models) * group,
    )
    seconds = time.monotonic() - started
    logger.info("answered", extra={"new_answers": count, "copies": len(models), "seconds": seconds})
    return name


def cmd_score(args: argparse.Namespace) -> int:
    """Answer every validation question with the quantized model and score the answers."""
    return contracts_main(["score", "--name", answer_validation(args)])


def cmd_threshold(args: argparse.Namespace) -> int:
    """
    Fit the threshold of the quantized model on the validation contracts, as for a release.

    Another build of the page's files with ``--keep`` takes it over.
    """
    return release_main(["handoff", "--name", answer_validation(args), "--no-large"])


def cmd_compare(args: argparse.Namespace) -> int:
    """Compare the quantized model with the one before quantization on the validation contracts."""
    bundle, path = open_bundle(args.bundle, Path(args.bundle))
    name = quantized_name(bundle.name, bundle.quant_type)
    files = {item: predictions_path(_roots()[1], item, SPLIT) for item in (bundle.name, name)}
    for item, file in files.items():
        if not file.is_file():
            raise SystemExit(f"{file} does not exist; answer the {SPLIT} questions with {item}")
    rows = {item: read_jsonl(file) for item, file in files.items()}
    report = pair_report(_validation(), rows, load_release_config().handoff)
    for item, file in files.items():
        report["systems"][item]["answers_sha256"] = sha256_file(file)
    weights, size = GgufModel(path, bundle.context_tokens, bundle.max_answer_tokens, 1).size()
    metrics = {
        "full": bundle.name,
        "quantized": name,
        "model_sha256": bundle.sha256,
        "weights": weights,
        # the full model has 16 bits per weight
        "bytes": {bundle.name: 2 * weights, name: size},
        **report,
    }
    notes = "the same questions for both models; other companies choose the threshold for a company"
    print(_write(results_dir(repo_root()) / QUALITY_FILE, metrics, notes))
    return 0


# ============= Main =============


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help=cmd_build.__doc__)
    build.add_argument("--name", required=True, help="name of the run, shown on the page")
    build.add_argument("--checkpoint", help="merged model, by default the one of the run")
    build.add_argument("--output", default=str(repo_root() / DEFAULT_FOLDER))
    build.add_argument("--llama-cpp-dir", help="llama.cpp checkout with the converter")
    build.add_argument("--threads", type=int, help="CPU threads for the answers")
    build.add_argument(
        "--keep",
        action="store_true",
        help="keep the model file and the saved answers of an earlier build in the same folder",
    )
    build.set_defaults(func=cmd_build)
    clock = commands.add_parser("time", help=cmd_time.__doc__)
    clock.add_argument("--bundle", default=str(repo_root() / DEFAULT_FOLDER))
    clock.add_argument("--threads", type=int, help="CPU threads, by default those of the page")
    clock.set_defaults(func=cmd_time)
    score = commands.add_parser("score", help=cmd_score.__doc__)
    score.set_defaults(func=cmd_score)
    threshold = commands.add_parser("threshold", help="fit the threshold on validation contracts")
    threshold.set_defaults(func=cmd_threshold)
    compare = commands.add_parser("compare", help=cmd_compare.__doc__)
    compare.set_defaults(func=cmd_compare)
    for command in (score, threshold, compare):
        command.add_argument("--bundle", default=str(repo_root() / DEFAULT_FOLDER))
    for command in (score, threshold):
        command.add_argument(
            "--cpus", type=int, default=4, help="cores, shared by copies of the model"
        )
        command.add_argument("--threads", type=int, help="CPU threads of one copy")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    configure_logging()
    args = build_parser().parse_args(argv)
    return int(args.func(args))
