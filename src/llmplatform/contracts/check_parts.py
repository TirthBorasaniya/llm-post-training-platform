"""Parts of the check job, so that a rerun takes over what an earlier one finished."""

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path

from llmplatform.common.checkpoints import is_complete
from llmplatform.common.hashing import sha256_file, sha256_json
from llmplatform.common.io import read_json, write_json
from llmplatform.contracts.adapters import MERGED_DIRNAME
from llmplatform.contracts.speed import RUNS
from llmplatform.train.merge import MERGED_MARKER

# ============= Constants =============

PART_FILENAME = "part.json"


# ============= Parts =============


def part_key(gpu: str, inputs: Sequence[Path], arguments: Sequence[str]) -> dict[str, str]:
    """Return what a measurement depends on: the GPU type, the input files, and the arguments."""
    return {
        "gpu": gpu,
        "inputs_sha256": sha256_json([*map(sha256_file, inputs), *arguments]),
    }


def is_finished(folder: Path) -> bool:
    """Return whether a part ran to its end, including the merge after a training run."""
    trains = any(folder.name == name or folder.name.startswith(f"{name}-") for name in RUNS)
    merged = (folder / MERGED_DIRNAME / MERGED_MARKER).is_file()
    return is_complete(folder) and (merged or not trains)


def claim_folder(check_dir: Path, name: str, key: Mapping[str, str], git_sha: str) -> Path:
    """
    Return the folder of a part: the one measured with the same key, else an unused one.

    A part with another key keeps its folder, so a return to that GPU type finds it again. A folder
    without a record is from a check that did not write one yet and is taken as measured with this
    key; its commit is unknown.
    """
    for number in itertools.count(1):
        folder = check_dir / (name if number == 1 else f"{name}-{number}")
        path = folder / PART_FILENAME
        record = read_json(path) if path.is_file() else None
        if record is not None and any(record[field] != value for field, value in key.items()):
            continue
        if not is_complete(folder):
            # a part that did not finish is measured again, with the code of now
            write_json(path, {**key, "git_sha": git_sha})
        elif record is None:
            write_json(path, {**key, "git_sha": None})
        return folder
    raise AssertionError("unreachable")
