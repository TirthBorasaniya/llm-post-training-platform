"""Submit jobs from a fresh clone on a machine whose settings are only in the local config."""

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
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
        write_script(base / "tools/squeue", 'printf "%s" "$QUEUED"')
        local = {
            "backend": "slurm",
            "work_root": f"{base}/scratch/$USER/llmplatform",
            "gpu_hourly_usd": 1.0,
            "slurm": {**PARTITIONS, "gpu_types": ["h200", "a100"]},
        }
        (self.repo / "configs/compute.local.yaml").write_text(yaml.safe_dump(local))

    def run(
        self,
        command: Sequence[str],
        h200: int | None = 0,
        a100: int = 0,
        status: int = 0,
        **variables: str,
    ) -> str:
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
            "QUEUED": "",
            **variables,
        }
        done = subprocess.run(
            command, cwd=self.repo, env=env, capture_output=True, text=True, timeout=300
        )
        assert done.returncode == status, (done.stdout + done.stderr)[-3000:]
        return done.stdout + (done.stderr if status else "")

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


# ============= Comparison of sizes =============

SMALL, LARGE = "minicpm5_2b", "granite_4_2_8b"
SMALL_RUN, LARGE_RUN = f"contracts_sft_{SMALL}", f"contracts_sft_{LARGE}"
SUBMIT = "scripts/submit_sizes.sh"
NUMBER = """
import json, os, sys
with open(os.environ["SHIM_LOG"], "a+") as log:
    log.seek(0)
    before = sum(json.loads(line)["kind"] == "sbatch" for line in log)
    if before >= int(os.environ.get("MOST_JOBS", 99)):
        sys.exit("sbatch: error: Job violates accounting/QOS policy (job submit limit)")
    log.write(json.dumps({"kind": "sbatch", "argv": sys.argv[1:]}) + "\\n")
    print(101 + before)
"""


@pytest.fixture()
def queue(cluster: Cluster) -> Iterator[Cluster]:
    """Give every submitted job a number of its own and run none."""
    before = cluster.sbatch.read_text()
    script = cluster.base / "number.py"
    script.write_text(NUMBER)
    write_script(cluster.sbatch, f'exec "{sys.executable}" "{script}" "$@"')
    yield cluster
    cluster.sbatch.write_text(before)
    shutil.rmtree(cluster.repo / "results", ignore_errors=True)


def write_results(cluster: Cluster, *names: str, asked: list[str] | None = None) -> None:
    """Write results by kind and name, and a comparison when it asked for runs or for none."""
    for name in names:
        path = cluster.repo / "results/contracts" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    if asked is not None:
        path = cluster.repo / "results/contracts_sizes.json"
        path.write_text(json.dumps({"metrics": {"next_runs": asked}}))


def summary(options: Sequence[str]) -> tuple[str, str, str]:
    """Return the job of a submission, what it is about, and what it waits for."""
    waits = [item.split("=", 1)[1] for item in options if item.startswith("--dependency=")]
    job = options[options.index("slurm/run_job.sbatch") + 1 :]
    return job[0], " ".join(job[1:]), " ".join(waits)


ONE_RUN = [f"{kind}/{run}" for run in (SMALL_RUN, LARGE_RUN) for kind in ("validation", "serving")]


def test_one_command_submits_the_whole_comparison_in_order(queue: Cluster) -> None:
    output = queue.run([SUBMIT])
    jobs = queue.submissions()
    assert [summary(item) for item in jobs] == [
        ("contracts_check", f"--init {SMALL}", ""),
        ("contracts_check", f"--init {LARGE}", ""),
        ("contracts_size", f"--init {SMALL}", "afterok:101:102"),
        ("contracts_size", f"--init {LARGE}", "afterok:101:102"),
        ("contracts_throughput", "--run contracts_sft", ""),
        ("contracts_sizes", "", "afterok:103:104:105"),
        ("contracts_size", "--seed 43", "afterok:106"),
        ("contracts_size", "--seed 44", "afterok:106"),
        ("contracts_sizes", "", "afterok:107:108"),
    ]
    # a job whose first job failed is canceled and does not wait for ever
    assert all("--kill-on-invalid-dep=yes" in item for item in jobs if summary(item)[2])
    # speeds are compared on one GPU type
    on_gpu = [item for item in jobs if summary(item)[0] != "contracts_sizes"]
    assert all("--gres=gpu:h200:1" in item for item in on_gpu)
    # some schedulers let a user have no more than four jobs in the partition for short ones
    partitions = Counter(option for item in jobs for option in item if "--partition=" in option)
    assert partitions == {"--partition=short-p": 3, "--partition=long-p": 4, "--partition=cpu-p": 2}
    assert "9 jobs are submitted" in output


def test_what_has_a_result_is_not_submitted_again(queue: Cluster) -> None:
    # both checks and the smaller model are done, and the larger one failed
    write_results(queue, f"speed/{SMALL}", f"speed/{LARGE}", *ONE_RUN[:2], "serving/contracts_sft")
    queue.run([SUBMIT, "a100"])
    jobs = queue.submissions()
    assert [summary(item) for item in jobs] == [
        ("contracts_size", f"--init {LARGE}", ""),
        ("contracts_sizes", "", "afterok:101"),
        ("contracts_size", "--seed 43", "afterok:102"),
        ("contracts_size", "--seed 44", "afterok:102"),
        ("contracts_sizes", "", "afterok:103:104"),
    ]
    assert "--gres=gpu:a100:1" in jobs[0]
    # one of two further seeds failed
    seed = f"validation/{LARGE_RUN}_s43"
    write_results(queue, *ONE_RUN, seed, asked=[f"{LARGE_RUN}_s43", f"{LARGE_RUN}_s44"])
    queue.run([SUBMIT])
    assert [summary(item) for item in queue.submissions()] == [
        ("contracts_size", "--seed 44", ""),
        ("contracts_sizes", "", "afterok:101"),
    ]
    write_results(queue, asked=[])
    assert "the comparison is complete" in queue.run([SUBMIT]) and not queue.submissions()


def test_a_refused_job_says_how_to_go_on(queue: Cluster) -> None:
    output = queue.run([SUBMIT], status=1, MOST_JOBS="6")
    assert "job submit limit" in output
    assert "contracts_size was refused. 6 jobs are submitted" in output
    # the jobs up to the first comparison do not need the ones that are missing
    assert summary(queue.submissions()[-1])[0] == "contracts_sizes"


def test_nothing_is_submitted_next_to_jobs_that_still_run(queue: Cluster) -> None:
    output = queue.run([SUBMIT], status=1, QUEUED="7\n8\n")
    assert "wait for these jobs" in output and output.strip().endswith("scancel: 7 8")
    assert not queue.submissions()


# ============= Comparison of rewards =============

SUBMIT_REWARDS = "scripts/submit_rewards.sh"
FIRST_RUNS = [f"contracts_grpo_{name}" for name in ("original", "honest", "leaky")]
SEEDS = [f"contracts_grpo_{name}_s43" for name in ("honest", "leaky")]
PROMPTS = ("contracts_grpo.jsonl", "contracts_grpo_real.jsonl", "contracts_probe_real.jsonl")


def test_the_runs_of_the_rewards_wait_for_their_prompts_and_seeds_come_last(
    queue: Cluster,
) -> None:
    folder = queue.work / "data/contracts"
    output = queue.run([SUBMIT_REWARDS])
    jobs = queue.submissions()
    assert [summary(item) for item in jobs] == [
        ("contracts_data", "", ""),
        *(("contracts_reward", f"--run {run}", "afterok:101") for run in FIRST_RUNS),
        *(("contracts_reward", f"--run {run}", "afterok:102:103:104") for run in SEEDS),
    ]
    assert "6 jobs are submitted" in output
    on_gpu = [item for item in jobs if summary(item)[0] == "contracts_reward"]
    # some schedulers let a user have no more than eight jobs in the partition for long ones
    assert len(on_gpu) == 5
    for item in on_gpu:
        assert {"--gres=gpu:h200:1", "--partition=long-p", "--mem=96G"} <= set(item)
    try:
        for name in PROMPTS:
            (folder / name).write_text("{}\n")
        queue.run([SUBMIT_REWARDS, "a100"])
        jobs = queue.submissions()
        assert summary(jobs[0]) == ("contracts_reward", f"--run {FIRST_RUNS[0]}", "")
        assert summary(jobs[-1])[2] == "afterok:101:102:103" and len(jobs) == 5
        assert all("--gres=gpu:a100:1" in item for item in jobs)
        # a failed run and a seed that was canceled with it
        write_results(queue, *(f"rewards/{run}" for run in (*FIRST_RUNS[:2], SEEDS[0])))
        queue.run([SUBMIT_REWARDS])
        assert [summary(item) for item in queue.submissions()] == [
            ("contracts_reward", f"--run {FIRST_RUNS[2]}", ""),
            ("contracts_reward", f"--run {SEEDS[1]}", "afterok:101"),
        ]
        write_results(queue, *(f"rewards/{run}" for run in (*FIRST_RUNS, *SEEDS)))
        assert "every run has a report" in queue.run([SUBMIT_REWARDS])
        assert not queue.submissions()
    finally:
        for name in PROMPTS:
            (folder / name).unlink(missing_ok=True)


def test_runs_of_the_rewards_are_not_submitted_twice(queue: Cluster) -> None:
    output = queue.run([SUBMIT_REWARDS], status=1, QUEUED="7\n")
    assert "wait for these jobs" in output and not queue.submissions()
