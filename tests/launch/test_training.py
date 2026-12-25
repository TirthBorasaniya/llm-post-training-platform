"""Training launches pass the DeepSpeed consistency check of the pinned libraries."""

import importlib.util
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.launch.conftest import JobRun

pytestmark = pytest.mark.unit

TRAINING_CASES = ["train-sft", "train-dpo", "train-orpo", "train-simpo", "train-slurm", "scaling"]


def deepspeed_stub(folder: Path, version: str) -> Path:
    """
    Create an importable ``deepspeed`` that carries only a name, a version, and a logger.

    The settings check lives in accelerate and transformers. It needs the package to be present
    but calls nothing in it.
    """
    package = folder / "deepspeed"
    (package / "utils").mkdir(parents=True)
    (package / "__init__.py").write_text(f"__version__ = {version!r}\n")
    (package / "utils/__init__.py").write_text(
        "import logging\n\nlogger = logging.getLogger('deepspeed')\n"
    )
    metadata = folder / f"deepspeed-{version}.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: deepspeed\nVersion: {version}\n"
    )
    return folder


@pytest.fixture(scope="module")
def launch_errors(
    root: Path, job_runs: dict[str, JobRun], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, str | None]:
    commands = []
    for name in TRAINING_CASES:
        (command,) = job_runs[name].commands("accelerate")
        assert command[0] == "launch"
        commands.append(command[1:])
    paths = [str(root / "src")]
    if importlib.util.find_spec("deepspeed") is None:
        pins = (root / "envs/train.in").read_text()
        version = re.search(r"^deepspeed==(\S+)$", pins, flags=re.MULTILINE)
        assert version is not None
        paths.append(str(deepspeed_stub(tmp_path_factory.mktemp("deepspeed"), version.group(1))))
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("deepspeed_match.py"))],
        input=json.dumps(commands),
        cwd=root,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    results = json.loads(completed.stdout.splitlines()[-1])
    return dict(zip(TRAINING_CASES, results, strict=True))


@pytest.mark.parametrize("name", TRAINING_CASES)
def test_trainer_accepts_the_deepspeed_settings(
    name: str, launch_errors: dict[str, str | None]
) -> None:
    assert launch_errors[name] is None


def test_scaling_passes_its_step_count(job_runs: dict[str, JobRun]) -> None:
    (command,) = job_runs["scaling"].commands("accelerate")
    assert "optim.max_steps=60" in command
    assert command[command.index("--num_processes") + 1] == "2"


def test_merge_follows_training(job_runs: dict[str, JobRun], require: Callable) -> None:
    calls = [call["argv"] for call in job_runs["train-sft"].calls]
    fit = next(i for i, argv in enumerate(calls) if "fit" in argv)
    merge = next(i for i, argv in enumerate(calls) if "merge" in argv)
    assert fit < merge
