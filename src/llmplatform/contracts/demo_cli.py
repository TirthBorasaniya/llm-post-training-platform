"""Command-line entry point for the files of the clause finder."""

import argparse
import os
from pathlib import Path

from llmplatform.common.hashing import sha256_file
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root
from llmplatform.contracts.bundle import (
    Bundle,
    answer_examples,
    common_clauses,
    load_demo_config,
    pick_examples,
    quantize_checkpoint,
    write_bundle,
)
from llmplatform.contracts.cli import _load, _roots
from llmplatform.contracts.finder import GgufModel
from llmplatform.contracts.split import contracts_in
from llmplatform.quantize.gguf import CONVERT_SCRIPT

# ============= Constants =============

DEFAULT_FOLDER = ".cache/contracts-demo"
LLAMA_CPP_URL = "https://github.com/ggml-org/llama.cpp"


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
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    configure_logging()
    args = build_parser().parse_args(argv)
    return int(args.func(args))
