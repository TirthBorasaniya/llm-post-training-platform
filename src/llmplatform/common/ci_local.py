"""Run jobs of the GitHub workflows on this machine in a fresh clone.

A developer's checkout holds caches, downloads, and environment variables that a CI runner does not
have, and they can hide a failure. Here every job gets a new clone, a new virtual environment, and a
reduced set of variables. The commands are read from the workflow files, so they cannot differ from
CI. The operating system still does: this machine's own is used.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from llmplatform.common.paths import repo_root

# ============= Constants =============

WORKFLOW_DIR = ".github/workflows"
# everything else is dropped, such as cache locations, offline switches, and PYTHONPATH
KEPT_VARIABLES = (
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TMPDIR",
    "UV_CACHE_DIR",
    "UV_PYTHON_INSTALL_DIR",
    "SSL_CERT_FILE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


# ============= Workflows =============


@dataclass(frozen=True)
class Job:
    """The shell commands and variables of one workflow job."""

    name: str
    steps: tuple[tuple[str, str], ...]
    env: Mapping[str, str]


def _read_job(name: str, data: Mapping[str, Any], shared: Mapping[str, str]) -> Job:
    steps = []
    for step in data["steps"]:
        if "run" not in step:
            continue  # checkout and tool setup are replaced by the clone and this machine
        unsupported = {"if", "env", "working-directory", "shell"} & set(step)
        if unsupported or "${{" in step["run"]:
            raise ValueError(f"job {name!r} uses a step feature that a local run cannot reproduce")
        steps.append((step.get("name", step["run"].splitlines()[0]), step["run"]))
    env = {key: str(value) for key, value in {**shared, **data.get("env", {})}.items()}
    return Job(name, tuple(steps), env)


def load_jobs(root: Path) -> dict[str, Job]:
    """Return every job of every workflow by name."""
    jobs: dict[str, Job] = {}
    for path in sorted((root / WORKFLOW_DIR).glob("*.yml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for name, job in data["jobs"].items():
            if name in jobs:
                raise ValueError(f"two workflows define a job named {name!r}")
            jobs[name] = _read_job(name, job, data.get("env", {}))
    return jobs


def clean_environment(current: Mapping[str, str], job: Job, clone: Path) -> dict[str, str]:
    """Return the variables a job runs with: the kept ones, the job's own, and fresh caches."""
    kept = {name: current[name] for name in KEPT_VARIABLES if name in current}
    return {
        **kept,
        "CI": "true",
        "UV_PYTHON": "3.11",
        "HF_HOME": str(clone / ".cache" / "hf"),
        **job.env,
    }


# ============= Clone =============


def make_clone(root: Path, clone: Path, includes: Sequence[str]) -> None:
    """
    Clone the current commit and copy the named paths of the working tree over it.

    Only files that git tracks or would add are copied, so ignored files stay behind.
    """
    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", str(root), str(clone)], check=True)
    for include in includes:
        listed = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "--", include],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        if not listed:
            raise SystemExit(f"--include {include}: no such file in the working tree")
        for name in listed:
            (clone / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, clone / name)


# ============= Running =============


def run_job(job: Job, clone: Path, environment: Mapping[str, str]) -> bool:
    """Run the steps in order like a runner does and return whether all of them passed."""
    for title, command in job.steps:
        print(f"\n[{job.name}] {title}", flush=True)
        status = subprocess.run(
            ["bash", "-e", "-c", command], cwd=clone, env=dict(environment), check=False
        ).returncode
        if status:
            print(f"[{job.name}] step failed with status {status}: {title}", flush=True)
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    """Run the named jobs, or all of them, and return a nonzero status when one fails."""
    root = repo_root()
    jobs = load_jobs(root)
    parser = argparse.ArgumentParser(
        description="Run CI jobs in a fresh clone of the current commit.",
        epilog=f"jobs: {', '.join(jobs)}",
    )
    parser.add_argument("job", nargs="*", help="jobs to run; every job when none is named")
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        metavar="PATH",
        help="also use this uncommitted file or folder; repeatable",
    )
    parser.add_argument("--directory", default=None, help="parent folder of the clones")
    args = parser.parse_args(argv)
    if unknown := set(args.job) - set(jobs):
        parser.error(f"unknown jobs: {', '.join(sorted(unknown))}")
    parent = Path(args.directory) if args.directory else root / ".tmp" / "ci-local"
    parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.job or list(jobs):
        clone = Path(tempfile.mkdtemp(prefix=f"{name}-", dir=parent)) / "repo"
        make_clone(root, clone, args.include)
        # read again: an included workflow file may differ from the committed one
        job = load_jobs(clone)[name]
        results[name] = run_job(job, clone, clean_environment(os.environ, job, clone))
    print()
    for name, passed in results.items():
        print(f"{'passed' if passed else 'FAILED'}  {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
