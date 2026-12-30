"""Command-line entry point that measures how often the guard of a GRPO run is wrong."""

import argparse
import logging
from collections import Counter
from collections.abc import Mapping
from typing import Any

import numpy as np

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_jsonl
from llmplatform.common.logging_utils import configure_logging
from llmplatform.common.paths import repo_root, results_dir
from llmplatform.contracts.cli import _roots, predictions_path
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.exploitation import PROBE_DRAWS, JudgedAnswers, alarm_shares, judge
from llmplatform.contracts.guard import f1_at_share, kind_rates
from llmplatform.contracts.release_cli import SPLIT, _check_forms, _validation, _write
from llmplatform.contracts.rewards import grpo_section

logger = logging.getLogger(__name__)

# ============= Constants =============

# the stage whose guard judges the F1 at the real mix
STAGE = "contracts_grpo_real"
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


# ============= Command =============


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``scripts/contracts_guard.py``."""
    configure_logging("contracts-guard")
    parser = argparse.ArgumentParser(
        description="Measure how often the F1 rule of the GRPO guard fires between equal models."
    )
    parser.add_argument("--runs", nargs="+", required=True, help="runs that differ by their seed")
    runs = list(dict.fromkeys(parser.parse_args(argv).runs))
    if len(runs) < 2:
        raise SystemExit("error: name at least two runs that are equally good")
    _check_forms(*runs)
    paths = {run: predictions_path(_roots()[1], run, SPLIT) for run in runs}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"{path} does not exist; answer the {SPLIT} questions first")
    config, data = load_contracts_config(), _validation()
    training, settings = config.training, grpo_section(STAGE).probe
    assert settings.real_present_share is not None
    models = {run: judge(data, read_jsonl(path), {}) for run, path in paths.items()}
    path = _write(
        results_dir(repo_root()) / "contracts_guard.json",
        {
            "allowed_fall": settings.max_f1_drop,
            "real_present_share": settings.real_present_share,
            "draws": PROBE_DRAWS * REPEATS,
            "runs": {
                run: {
                    "f1_at_real_mix": f1_at_share(
                        kind_rates(Counter(model.kinds)), settings.real_present_share
                    ),
                    "answers_sha256": sha256_file(paths[run]),
                }
                for run, model in models.items()
            },
            "false_alarms": [
                false_alarms(models, training.probe_present, absent, settings, config.scoring.seed)
                for absent in (training.probe_absent, training.probe_real_absent)
            ],
        },
        "validation contracts; one check of the guard on drawn windows, between models that differ "
        "by their seed",
        f"configs/train/{STAGE}.yaml",
    )
    logger.info("measured the false alarms", extra={"path": str(path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
