"""Command-line entry point for the files of the clause finder."""

import argparse
import logging
import os
import time
from pathlib import Path

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, write_json
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root
from llmplatform.contracts.bundle import (
    Bundle,
    answer_examples,
    common_clauses,
    load_demo_config,
    open_bundle,
    pick_examples,
    quantize_checkpoint,
    write_bundle,
)
from llmplatform.contracts.cli import _load, _roots, predictions_path
from llmplatform.contracts.cli import main as contracts_main
from llmplatform.contracts.finder import GgufModel
from llmplatform.contracts.predict import copies_answerer, run_predictions
from llmplatform.contracts.split import contracts_in
from llmplatform.contracts.windows import cut_contract
from llmplatform.quantize.gguf import CONVERT_SCRIPT

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_FOLDER = ".cache/contracts-demo"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp"
# windows that each copy of the model answers before the answers are saved
WINDOWS_PER_SAVE = 4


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


def cmd_build(args: argparse.Namespace) -> int:
    """Quantize a merged model, answer the examples with it, and write the bundle."""
    settings, tools = load_demo_config(), llama_cpp_dir(args.llama_cpp_dir)
    config, corpus, split = _load()
    checkpoint = Path(args.checkpoint or _roots()[0] / args.name / "merged")
    output = Path(args.output)
    examples = pick_examples(corpus, split, settings.examples)
    common = common_clauses(contracts_in(corpus, split, "train"), settings.common_share)
    path = quantize_checkpoint(checkpoint, args.name, output, settings.quant_type, tools)
    limit = config.training.max_answer_tokens
    model = GgufModel(path, settings.context_tokens, limit, args.threads or settings.threads)
    answers = answer_examples(examples, corpus.questions, model, config.windows, settings.max_parts)
    bundle = Bundle(
        name=args.name,
        file=path.name,
        sha256=sha256_file(path),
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
    )
    print(write_bundle(output, bundle))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """
    Answer every validation question with the quantized model and score the answers.

    The model, its library, the windows, and the prompts are those of the page. Unlike the page,
    it reads every contract to the end. A stopped run continues where it ended.
    """
    bundle, path = open_bundle(args.bundle, Path(args.bundle))
    _, corpus, split = _load()
    contracts = contracts_in(corpus, split, "validation")
    name = f"{bundle.name}_{bundle.quant_type.lower()}"
    output = predictions_path(_roots()[1], name, "validation")
    record, source = output.with_suffix(".source.json"), {"model_sha256": bundle.sha256}
    if output.is_file() and (not record.is_file() or read_json(record) != source):
        raise SystemExit(f"{output} has answers of another model file; move it away first")
    write_json(record, source)
    threads = args.threads or load_demo_config().threads
    models = [
        GgufModel(path, bundle.context_tokens, bundle.max_answer_tokens, threads)
        for _ in range(max(1, args.cpus // threads))
    ]
    windows = {
        contract.title: cut_contract(contract, models[0].offsets(contract.text), bundle.windows)
        for contract in contracts
    }
    group = len(bundle.questions)
    started = time.monotonic()
    count = run_predictions(
        contracts,
        windows,
        bundle.questions,
        copies_answerer(models, group),
        output,
        WINDOWS_PER_SAVE * len(models) * group,
    )
    seconds = time.monotonic() - started
    logger.info("answered", extra={"new_answers": count, "copies": len(models), "seconds": seconds})
    return contracts_main(["score", "--name", name])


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
    build.set_defaults(func=cmd_build)
    score = commands.add_parser("score", help="answer and score the validation questions")
    score.add_argument("--bundle", default=str(repo_root() / DEFAULT_FOLDER))
    score.add_argument("--cpus", type=int, default=4, help="cores, shared by copies of the model")
    score.add_argument("--threads", type=int, help="CPU threads of one copy")
    score.set_defaults(func=cmd_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    configure_logging()
    args = build_parser().parse_args(argv)
    return int(args.func(args))
