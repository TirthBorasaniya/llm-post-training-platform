"""Tests for the compute configuration, scheduler flags, and job wrapper scripts."""

import os
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml

from llmplatform.common import compute, hardware
from llmplatform.common.compute import (
    ComputeConfig,
    format_exports,
    hardware_record,
    job_gpus,
    load_compute,
    merge,
    parse_start,
    pick_gpu_type,
    resolve_work_root,
    sbatch_args,
    shell_env,
)
from llmplatform.common.config import load_config
from llmplatform.common.gpu_check import problems

pytestmark = pytest.mark.unit

BASE = {
    "version": 1,
    "backend": "slurm",
    "provider_label": "test",
    "slurm": {
        "partition": "p1",
        "cpu_partition": "pc",
        "smoke_partition": "ps",
        "gpu_types": ["h200", "a100"],
        "max_gpus_per_job": 4,
        "time_limit": "02:00:00",
        "smoke_time_limit": "00:10:00",
        "account": "acct",
        "qos": "normal",
        "extra_args": ["--constraint=x"],
    },
    "jobs": {
        "train": {"gpus": 1},
        "check": {"gpus": 1, "short": True},
        "gguf": {"gpus": 0},
        "disagg": {"gpus": 2},
    },
}


def make_config(tmp_path: Path, **overrides: object) -> ComputeConfig:
    data = {**BASE, **overrides}
    path = tmp_path / "compute.yaml"
    path.write_text(yaml.safe_dump(data))
    return load_config(path, ComputeConfig)


# ============= Config =============


def test_repo_compute_config_is_valid(root: Path) -> None:
    config = load_compute(root / "configs" / "compute.yaml")
    assert config.backend in ("slurm", "local")
    assert config.gpu_hourly_usd is None
    assert "disagg" in config.jobs


def test_invalid_backend_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="backend"):
        make_config(tmp_path, backend="kubernetes")


def test_bad_time_limit_rejected(tmp_path: Path) -> None:
    bad = {**BASE["slurm"], "time_limit": "8h"}  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="time limit"):
        make_config(tmp_path, slurm=bad)


# ============= Scheduler flags =============


def test_sbatch_args_for_gpu_job(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    args = sbatch_args(config, "train", gpus=2)
    assert "--partition=p1" in args
    assert "--gres=gpu:h200:2" in args
    assert "--gres=gpu:a100:2" in sbatch_args(config, "train", gpus=2, gpu_type="a100")
    assert "--time=02:00:00" in args
    assert "--cpus-per-task=16" in args
    assert "--account=acct" in args
    assert "--qos=normal" in args
    assert "--constraint=x" in args


def test_sbatch_args_smoke_and_cpu(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    smoke = sbatch_args(config, "train", o_smoke=True)
    assert "--partition=ps" in smoke
    assert "--time=00:10:00" in smoke
    cpu = sbatch_args(config, "gguf")
    assert "--partition=pc" in cpu
    assert not any(item.startswith("--gres") for item in cpu)
    assert "--cpus-per-task=8" in cpu
    config.jobs["gguf"].cpus = 32
    assert "--cpus-per-task=32" in sbatch_args(config, "gguf")
    config.jobs["gguf"].mem_gb = 8
    assert "--mem=8G" in sbatch_args(config, "gguf")


def test_gpu_limit_enforced(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    assert job_gpus(config, "disagg") == 2
    with pytest.raises(ValueError, match="at most 4"):
        job_gpus(config, "train", 8)
    with pytest.raises(KeyError):
        job_gpus(config, "nope")


def test_partition_required_for_submission(tmp_path: Path) -> None:
    config = make_config(tmp_path, slurm={"max_gpus_per_job": 1})
    with pytest.raises(ValueError, match="partition"):
        sbatch_args(config, "train")


def test_gpu_type_optional(tmp_path: Path) -> None:
    slurm = {**BASE["slurm"], "gpu_types": []}  # type: ignore[dict-item, var-annotated]
    args = sbatch_args(make_config(tmp_path, slurm=slurm), "train")
    assert "--gres=gpu:1" in args


def test_short_jobs_use_the_short_partition_when_there_is_one(tmp_path: Path) -> None:
    args = sbatch_args(make_config(tmp_path), "check")
    assert "--partition=ps" in args and "--time=00:10:00" in args
    slurm = {**BASE["slurm"], "smoke_partition": None}  # type: ignore[dict-item]
    args = sbatch_args(make_config(tmp_path, slurm=slurm), "check")
    assert "--partition=p1" in args and "--time=02:00:00" in args


@pytest.mark.parametrize("name", ["v100", "v100-sxm2", "P100", "t4"])
def test_gpus_the_packages_do_not_support_are_refused(tmp_path: Path, name: str) -> None:
    slurm = {**BASE["slurm"], "gpu_types": ["h200", name]}  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="does not run"):
        make_config(tmp_path, slurm=slurm)


def test_only_listed_gpu_types_can_be_requested(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="h200, a100"):
        sbatch_args(make_config(tmp_path), "train", gpu_type="l40s")


def test_the_first_gpu_type_wins_unless_it_starts_late(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    now = datetime(2026, 1, 1, 12, 0)

    def pick(**minutes: int | None) -> str | None:
        starts = {
            name: None if value is None else now + timedelta(minutes=value)
            for name, value in minutes.items()
        }
        return pick_gpu_type(config, starts.__getitem__, now)

    assert config.slurm.fallback_after_minutes == 60
    assert pick(h200=59, a100=0) == "h200"
    assert pick(h200=61, a100=5) == "a100"
    assert pick(h200=300, a100=200) == "a100"
    assert pick(h200=200, a100=300) == "h200"
    assert pick(h200=None, a100=300) == "a100"
    with pytest.raises(ValueError, match="no listed GPU type"):
        pick(h200=None, a100=None)


def test_scheduler_estimates_are_read_from_the_test_only_message() -> None:
    text = "sbatch: Job 12 to start at 2026-01-02T03:04:05 using 8 processors on nodes n1\n"
    assert parse_start(text) == datetime(2026, 1, 2, 3, 4, 5)
    assert parse_start("sbatch: error: Batch job submission failed") is None


def test_local_settings_are_laid_over_the_committed_ones(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLMPLATFORM_COMPUTE_CONFIG", raising=False)
    monkeypatch.setenv("USER", "someone")
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.setattr(compute, "repo_root", lambda: tmp_path)
    (tmp_path / "configs").mkdir()
    shutil.copy(root / "configs/compute.yaml", tmp_path / "configs")
    assert load_compute().backend == "local"
    local = {
        "backend": "slurm",
        "work_root": "/scratch/$USER/work",
        "slurm": {"partition": "p1", "gpu_types": ["h200"]},
    }
    (tmp_path / "configs/compute.local.yaml").write_text(yaml.safe_dump(local))
    config = load_compute()
    assert config.backend == "slurm" and config.slurm.partition == "p1"
    # everything the local file leaves out keeps its committed value
    assert config.slurm.max_chain == 6 and "contracts_check" in config.jobs
    assert resolve_work_root(config) == Path("/scratch/someone/work")


def test_local_settings_are_never_committed_or_synced(root: Path) -> None:
    name = "configs/compute.local.yaml"
    ignored = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", name], check=False)
    assert ignored.returncode == 0
    assert name in (root / ".syncignore").read_text().splitlines()


def test_example_of_local_settings_is_valid_and_names_nothing(root: Path) -> None:
    data = yaml.safe_load((root / "configs/compute.local.example.yaml").read_text())
    merged = merge(yaml.safe_load((root / "configs/compute.yaml").read_text()), data)
    config = ComputeConfig.model_validate(merged)
    assert config.backend == "slurm" and config.slurm.gpu_types
    slurm = config.slurm
    for value in (slurm.partition, slurm.cpu_partition, slurm.smoke_partition):
        assert value is not None and value.startswith("replace-with-")


def test_price_follows_the_gpu_the_job_got(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prices = {
        "h200": {"usd_per_hour": 5.0, "source": "index", "date": "2026-01-01"},
        "a100": {"usd_per_hour": 2.0, "source": "index", "date": "2026-01-01"},
    }
    config = make_config(tmp_path, gpu_prices=prices)
    for model, price in (("NVIDIA H200", 5.0), ("NVIDIA A100-SXM4-80GB", 2.0), ("Other", None)):
        gpu = {"name": model, "driver": "1", "memory_mib": "1024"}
        monkeypatch.setattr(hardware, "query_nvidia_smi", lambda gpu=gpu: [gpu])
        assert hardware_record(config).gpu_hourly_usd == price


def test_shell_env_quotes_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLATFORM_ROOT", str(tmp_path / "with space"))
    config = make_config(tmp_path, work_root="~/ignored")
    env_dict = shell_env(config)
    assert env_dict["ENV_ROOT"].endswith("with space/envs")
    exports = format_exports(env_dict)
    assert "'" in exports
    assert "export COMPUTE_BACKEND=slurm" in exports


# ============= GPU check =============


def fake_torch(available: bool = True, bf16: bool = True, product: float = 256.0) -> Any:
    """Return the parts of PyTorch that the GPU check reads."""
    matrix = MagicMock()
    matrix.__matmul__.return_value = {(0, 0): product}
    cuda = SimpleNamespace(
        is_available=lambda: available,
        is_bf16_supported=lambda including_emulation: bf16 and not including_emulation,
    )
    return SimpleNamespace(
        __version__="1",
        version=SimpleNamespace(cuda="13"),
        cuda=cuda,
        bfloat16=None,
        ones=lambda *size, **options: matrix,
    )


def test_gpu_check_names_what_would_stop_a_job() -> None:
    assert problems(fake_torch()) == []
    assert "driver" in problems(fake_torch(available=False))[0]
    assert "bf16" in problems(fake_torch(bf16=False))[0]
    assert "wrong result" in problems(fake_torch(product=1.0))[0]


# ============= Scripts =============


def run_script(
    root: Path, args: list[str], tmp_path: Path, **extra: str
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(tmp_path),
        "PLATFORM_ROOT": str(tmp_path / "work"),
        "ENV_FILE": "/dev/null",
        **extra,
    }
    return subprocess.run(
        [str(root / args[0]), *args[1:]], capture_output=True, text=True, env=env, cwd=root
    )


@pytest.mark.parametrize(
    "script",
    [
        "jobs/lib.sh",
        "jobs/common.sh",
        "jobs/env_info.sh",
        "jobs/setup_envs.sh",
        "slurm/submit.sh",
        "slurm/run_job.sbatch",
        "local/run.sh",
        "local/docker_run.sh",
        "scripts/run_job.sh",
        "scripts/sync.sh",
        "scripts/pull_results.sh",
    ],
)
def test_shell_syntax(root: Path, script: str) -> None:
    result = subprocess.run(["bash", "-n", str(root / script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_submit_dry_run_chain(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "compute.yaml"
    path.write_text(yaml.safe_dump(BASE))
    result = run_script(
        root,
        [
            "slurm/submit.sh",
            "train",
            "--gpus",
            "2",
            "--chain",
            "2",
            "--dry-run",
            "--",
            "--stage",
            "dpo",
        ],
        tmp_path,
        LLMPLATFORM_COMPUTE_CONFIG=str(path),
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 2
    assert "--gres=gpu:h200:2" in lines[0]
    assert "LLMPLATFORM_GPUS=2" in lines[0]
    assert "slurm/run_job.sbatch train --stage dpo" in lines[0]
    assert "--dependency=afterany:DRYRUN1" in lines[1]


def test_submit_rejects_excess_gpus_and_chain(root: Path, tmp_path: Path) -> None:
    path = tmp_path / "compute.yaml"
    path.write_text(yaml.safe_dump(BASE))
    env = {"LLMPLATFORM_COMPUTE_CONFIG": str(path)}
    too_many = run_script(
        root, ["slurm/submit.sh", "train", "--gpus", "9", "--dry-run"], tmp_path, **env
    )
    assert too_many.returncode != 0
    too_long = run_script(
        root, ["slurm/submit.sh", "train", "--chain", "99", "--dry-run"], tmp_path, **env
    )
    assert too_long.returncode != 0
    assert "max_chain" in too_long.stderr


def test_local_dry_run(root: Path, tmp_path: Path) -> None:
    result = run_script(root, ["local/run.sh", "env_info", "--dry-run"], tmp_path)
    assert result.returncode == 0, result.stderr
    assert "jobs/env_info.sh" in result.stdout
    assert "LLMPLATFORM_GPUS=0" in result.stdout


def test_sync_dry_run_uses_syncignore(root: Path, tmp_path: Path) -> None:
    result = run_script(
        root,
        ["scripts/sync.sh"],
        tmp_path,
        DRY_RUN="1",
        REMOTE_HOST="example-host",
        REMOTE_DIR="/srv/example",
    )
    try:
        assert result.returncode == 0, result.stderr
        assert "--exclude-from=.syncignore" in result.stdout
        assert "example-host:/srv/example/" in result.stdout
        assert (root / ".sync_sha").is_file()
    finally:
        (root / ".sync_sha").unlink(missing_ok=True)


def test_sync_requires_remote(root: Path, tmp_path: Path) -> None:
    result = run_script(root, ["scripts/sync.sh"], tmp_path, DRY_RUN="1")
    assert result.returncode != 0
    assert "REMOTE_HOST" in result.stderr


def test_pull_results_dry_run(root: Path, tmp_path: Path) -> None:
    result = run_script(
        root,
        ["scripts/pull_results.sh"],
        tmp_path,
        DRY_RUN="1",
        REMOTE_HOST="example-host",
        REMOTE_DIR="/srv/example",
    )
    assert result.returncode == 0, result.stderr
    assert "example-host:/srv/example/results/" in result.stdout
    assert "example-host:/srv/example/logs/" in result.stdout


def test_syncignore_excludes_every_private_path(root: Path) -> None:
    patterns = (root / ".syncignore").read_text().splitlines()
    required = [
        ".planning/",
        "CLAUDE.md",
        ".claude/",
        ".env",
        ".venv/",
        ".cache/",
        ".tmp/",
        ".kube/",
        "node_modules/",
        "data/",
        "models/",
        "mlruns/",
        ".git/",
    ]
    for entry in required:
        assert entry in patterns, entry


def test_env_files_never_leave_the_machine(root: Path) -> None:
    patterns = (root / ".syncignore").read_text().splitlines()
    assert ".env.*" in patterns
