"""Command-line entry point for the steps from a trained run to a served release."""

import argparse
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from llmplatform.common.compute import hardware_record, load_compute
from llmplatform.common.config import config_ref
from llmplatform.common.hardware import package_versions
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, read_jsonl
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.models import fetch_model, load_models
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.common.results import build_results, write_results
from llmplatform.contracts.cli import (
    PACKAGES,
    _load,
    _roots,
    _tokenizer,
    predictions_path,
    result_path,
)
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.predict import collect
from llmplatform.contracts.release_config import CONFIG_RELPATH, load_release_config
from llmplatform.contracts.scoring import ContractInfo, Predictions
from llmplatform.contracts.source import Contract
from llmplatform.contracts.split import SplitName, contracts_in

logger = logging.getLogger(__name__)

# ============= Constants =============

# every decision before a release is made on this split; the test split is only for the release
SPLIT: SplitName = "validation"
CHECKPOINTS = "checkpoints"
GATE = "gate"
STACKED_DIRNAME = "stacked"


# ============= Inputs =============


def _validation() -> EvaluationSet:
    """Return the validation contracts without windows, which only answering needs."""
    config, corpus, split = _load()
    return EvaluationSet(
        contracts_in(corpus, split, SPLIT),
        {},
        corpus.questions,
        {row.title: ContractInfo(row.group, row.type) for row in split.rows},
        config.scoring,
    )


def _cut(data: EvaluationSet, tokenizer: str | None) -> EvaluationSet:
    """Add the windows of the small model."""
    from llmplatform.contracts.windows import cut_all

    windows = cut_all(data.contracts, _tokenizer(tokenizer), load_contracts_config().windows)
    return replace(data, windows=windows)


def _answers(name: str, contracts: Sequence[Contract]) -> tuple[Predictions, str]:
    """Return the saved validation answers of a system and their checksum."""
    path = predictions_path(_roots()[1], name, SPLIT)
    if not path.is_file():
        raise SystemExit(f"{path} does not exist; answer the validation questions first")
    return collect(contracts, read_jsonl(path))[0], sha256_file(path)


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


def _write(path: Path, metrics: dict[str, Any], notes: str) -> Path:
    """Write a results file of the release steps, tied to the committed split."""
    root, config = repo_root(), load_contracts_config()
    name = path.relative_to(results_dir(root)).with_suffix("").as_posix().replace("/", "_")
    result = build_results(
        name,
        {"split": SPLIT, "split_sha256": sha256_file(root / config.split.file), **metrics},
        config_ref(root / CONFIG_RELPATH, root),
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
    """Answer the validation questions with every checkpoint of a run and score the answers."""
    from llmplatform.contracts.checkpoints import score_checkpoints
    from llmplatform.contracts.predict import Answerer, server_answerer

    ckpt_root, data_root = _roots()
    limit = load_contracts_config().training.max_answer_tokens

    def answerer_of(name: str) -> Answerer:
        return server_answerer(args.base_url, name, limit, args.concurrency)

    points = score_checkpoints(
        ckpt_root / args.run,
        _served_adapters(ckpt_root / args.run),
        _cut(_validation(), args.tokenizer),
        predictions_path(data_root, args.run, SPLIT).with_suffix(""),
        answerer_of,
    )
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


def cmd_gate(args: argparse.Namespace) -> int:
    """Decide whether a candidate may replace the released version; status 1 when it may not."""
    from llmplatform.contracts.gate import BLOCK, gate_text, run_gate

    data = _validation()
    released, released_sha256 = _answers(args.released, data.contracts)
    candidate, candidate_sha256 = _answers(args.candidate, data.contracts)
    report = run_gate(data, released, candidate, load_release_config().gate)
    path = _write(
        result_path(GATE, args.candidate),
        {
            "candidate": args.candidate,
            "released": args.released,
            "candidate_sha256": candidate_sha256,
            "released_sha256": released_sha256,
            **report,
        },
        "both versions answered every validation question",
    )
    print(gate_text(report))
    logger.info("compared with the released version", extra={"path": str(path)})
    return int(report["verdict"] == BLOCK)


def cmd_summary(args: argparse.Namespace) -> int:
    """Combine the results of the release steps into the files the README shows."""
    from llmplatform.contracts.checkpoints import compare_runs

    settings = load_release_config()
    curves = {name: item["points"] for name, item in _saved_metrics(CHECKPOINTS).items()}
    if not curves:
        raise SystemExit("no results of the release steps")
    reference = settings.checkpoints
    _write(
        results_dir(repo_root()) / "contracts_checkpoints.json",
        compare_runs(curves, reference.reference_run, reference.reference_epochs),
        "scores are copied from the results file of each run",
    )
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
    checkpoints.add_argument("--tokenizer", default=None, help="tokenizer path, else the Hub")
    checkpoints.set_defaults(func=cmd_checkpoints)
    for command in (options, checkpoints):
        command.add_argument("--run", required=True, help="directory under the checkpoint root")
    gate = sub.add_parser("gate", help="compare a candidate with the released version")
    gate.add_argument("--candidate", required=True, help="system, such as RUN/checkpoint-500")
    gate.add_argument("--released", required=True, help="system that is in use, or a first model")
    gate.set_defaults(func=cmd_gate)
    summary = sub.add_parser("summary", help="combine the results for the README")
    summary.set_defaults(func=cmd_summary)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
