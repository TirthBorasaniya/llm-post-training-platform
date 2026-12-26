"""Submit jobs from a fresh clone on a machine whose settings are only in the local config."""

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from tests.launch.conftest import build_machine, write_script

PARTITIONS = {"partition": "long-p", "cpu_partition": "cpu-p", "smoke_partition": "short-p"}


class Cluster:
    """A login node with a scheduler that estimates start times and runs jobs at once."""

    def __init__(self, root: Path, base: Path) -> None:
        self.base, self.repo = base, base / "repo"
        self.log = base / "calls.jsonl"
        build_machine(root, base)
        self.work = base / "scratch/someone/llmplatform"
        self.work.mkdir(parents=True)
        (self.work / "envs").symlink_to(base / "platform/envs")
        (self.work / "data/contracts").mkdir(parents=True)
        (self.work / "data/contracts/manifest.json").write_text("{}")
        # the only interpreter of a fresh clone that can read the configuration
        write_script(self.repo / ".venv/bin/python", f'exec "{sys.executable}" "$@"')
        self.sbatch = base / "tools/sbatch"
        self.sbatch.rename(base / "tools/run-now")
        write_script(
            self.sbatch,
            'if [ "$1" = "--test-only" ]; then\n'
            '  case "$*" in *gpu:h200:*) start="$H200_START" ;; *) start="$A100_START" ;; esac\n'
            '  [ -n "$start" ] || { echo "sbatch: error: invalid gres" >&2; exit 1; }\n'
            '  echo "sbatch: Job 9 to start at $start using 8 processors on nodes n1" >&2\n'
            "  exit 0\n"
            "fi\n"
            'exec run-now "$@"',
        )
        local = {
            "backend": "slurm",
            "work_root": f"{base}/scratch/$USER/llmplatform",
            "gpu_hourly_usd": 1.0,
            "slurm": {**PARTITIONS, "gpu_types": ["h200", "a100"]},
        }
        (self.repo / "configs/compute.local.yaml").write_text(yaml.safe_dump(local))

    def run(self, command: Sequence[str], h200: int | None = 0, a100: int = 0) -> str:
        """Run a command on the login node; the GPU types start in that many minutes."""

        def start(minutes: int | None) -> str:
            if minutes is None:
                return ""
            return (datetime.now() + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%S")

        self.log.write_text("")
        env = {
            "PATH": f"{self.base / 'tools'}:{os.environ['PATH']}",
            "HOME": str(self.base),
            "USER": "someone",
            "PYTHONPATH": str(self.base / "modules"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "SHIM_LOG": str(self.log),
            "SHIM_QUANTIZATION": "fp8",
            "H200_START": start(h200),
            "A100_START": start(a100),
        }
        done = subprocess.run(
            command, cwd=self.repo, env=env, capture_output=True, text=True, timeout=300
        )
        assert done.returncode == 0, (done.stdout + done.stderr)[-3000:]
        return done.stdout

    def submissions(self) -> list[list[str]]:
        rows = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [row["argv"] for row in rows if row["kind"] == "sbatch"]


@pytest.fixture(scope="module")
def cluster(root: Path, tmp_path_factory: pytest.TempPathFactory) -> Cluster:
    return Cluster(root, tmp_path_factory.mktemp("cluster"))


def test_the_check_runs_in_the_short_partition_on_the_first_gpu_type(cluster: Cluster) -> None:
    output = cluster.run(["scripts/run_job.sh", "contracts_check"], h200=30)
    (options,) = cluster.submissions()
    assert "--partition=short-p" in options and "--gres=gpu:h200:1" in options
    assert "GPU type: h200" in output


def test_a_late_first_choice_falls_back_for_the_whole_chain(cluster: Cluster) -> None:
    command = ["scripts/run_job.sh", "contracts_train", "--chain", "2", "--dependency", "77"]
    cluster.run([*command, "--", "--stage", "contracts_sft"], h200=600, a100=10)
    first, second = cluster.submissions()
    for options in (first, second):
        assert "--partition=long-p" in options and "--gres=gpu:a100:1" in options
    # a prerequisite must succeed; a chained job continues after a stop at the time limit
    assert "--dependency=afterok:77" in first and "--kill-on-invalid-dep=yes" in first
    assert "--dependency=afterany:1" in second


def test_a_named_gpu_type_is_used_without_asking(cluster: Cluster) -> None:
    command = ["scripts/run_job.sh", "contracts_predict", "--gpu-type", "a100"]
    cluster.run([*command, "--", "--run", "base_1_5b"], h200=None)
    (options,) = cluster.submissions()
    assert "--gres=gpu:a100:1" in options and "--partition=short-p" in options


def test_jobs_without_a_gpu_use_the_cpu_partition(cluster: Cluster) -> None:
    cluster.run(["scripts/run_job.sh", "contracts_data"])
    (options,) = cluster.submissions()
    assert "--partition=cpu-p" in options
    assert not any(option.startswith("--gres") for option in options)


def test_storage_and_caches_stay_out_of_the_home_directory(cluster: Cluster) -> None:
    names = ["CKPT_ROOT", "HF_HOME", "XDG_CACHE_HOME", "UV_PYTHON_INSTALL_DIR"]
    show = " ".join(f'"${name}"' for name in names)
    output = cluster.run(["bash", "-c", f". jobs/common.sh; printf '%s\\n' {show}"])
    paths = output.splitlines()
    assert len(paths) == len(names)
    assert all(path.startswith(str(cluster.work)) for path in paths)
