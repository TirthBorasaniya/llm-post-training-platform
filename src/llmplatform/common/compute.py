"""Compute backend configuration shared by shell job wrappers and Python results writers."""

import argparse
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llmplatform.common.config import ConfigModel, load_config, load_yaml
from llmplatform.common.driver import require_driver
from llmplatform.common.hardware import HardwareRecord, build_hardware_record
from llmplatform.common.paths import repo_root

# ============= Constants =============

COMPUTE_CONFIG_RELPATH = "configs/compute.yaml"
# settings of one machine, laid over the committed file and ignored by git
LOCAL_CONFIG_RELPATH = "configs/compute.local.yaml"
CONFIG_ENV_VAR = "LLMPLATFORM_COMPUTE_CONFIG"
BACKENDS = ("slurm", "local")
DRIVER_PATTERN = re.compile(r"^\d+(\.\d+)+$")
TIME_PATTERN = re.compile(r"^(\d+-)?\d{1,3}:\d{2}:\d{2}$")
DEFAULT_WORK_ROOT = "~/llmplatform"
LOG_DIRNAME = "logs"
SUBMIT_SCRIPT = "slurm/run_job.sbatch"
START_PATTERN = re.compile(r"to start at (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
SCHEDULER_TIMEOUT_SECONDS = 60
# older than the pinned vLLM supports, or without bf16
UNSUPPORTED_GPUS = {"k80", "p100", "v100", "t4"}


# ============= Models =============


class SlurmSettings(BaseModel):
    """Scheduler settings for the slurm backend."""

    model_config = ConfigDict(extra="forbid")

    partition: str | None = None
    cpu_partition: str | None = None
    smoke_partition: str | None = None
    # in order of preference; a request without a type can get any GPU of the partition
    gpu_types: list[str] = []
    fallback_after_minutes: int = 60
    max_gpus_per_job: int = 1
    time_limit: str = "08:00:00"
    smoke_time_limit: str = "00:30:00"
    cpus_per_gpu: int = 8
    mem_per_gpu_gb: int = 64
    account: str | None = None
    qos: str | None = None
    extra_args: list[str] = []
    max_chain: int = 6

    @model_validator(mode="after")
    def _check(self) -> "SlurmSettings":
        for value in (self.time_limit, self.smoke_time_limit):
            if not TIME_PATTERN.match(value):
                raise ValueError(f"time limit {value!r} must look like HH:MM:SS or D-HH:MM:SS")
        if self.max_gpus_per_job < 1:
            raise ValueError("max_gpus_per_job must be at least 1")
        for name in self.gpu_types:
            if UNSUPPORTED_GPUS & set(re.split(r"[^a-z0-9]+", name.lower())):
                raise ValueError(f"the pinned software does not run on GPU type {name!r}")
        return self


class LocalSettings(BaseModel):
    """Settings for the local backend, a single machine with zero or more GPUs."""

    model_config = ConfigDict(extra="forbid")

    max_gpus: int | None = None
    time_limit_hours: float = 8
    max_restarts: int = 6
    use_docker: bool = False
    docker_image: str = "llm-platform:local"
    docker_extra_args: list[str] = []


class JobSpec(BaseModel):
    """Default resources of one job body."""

    model_config = ConfigDict(extra="forbid")

    gpus: int = 1
    # CPU cores, unless the ones that come with its GPUs are enough
    cpus: int | None = Field(default=None, gt=0)
    # memory, for jobs that need far more or less than the share of a GPU
    mem_gb: int | None = Field(default=None, gt=0)
    # fits the short partition, which usually starts sooner
    short: bool = False


class GpuPrice(BaseModel):
    """Published price of one GPU type, used for cost figures."""

    model_config = ConfigDict(extra="forbid")

    usd_per_hour: float = Field(gt=0)
    source: str
    date: str


class ComputeConfig(ConfigModel):
    """Contents of ``configs/compute.yaml``."""

    backend: str
    provider_label: str
    gpu_hourly_usd: float | None = None
    price_source: str | None = None
    price_date: str | None = None
    # by GPU type, for machines with several; the type is looked up in the detected model name
    gpu_prices: dict[str, GpuPrice] = {}
    gpu_model: str | None = None
    # driver of the GPU nodes, for jobs that run on a node without a GPU
    gpu_driver: str | None = None
    work_root: str = DEFAULT_WORK_ROOT
    slurm: SlurmSettings = SlurmSettings()
    local: LocalSettings = LocalSettings()
    jobs: dict[str, JobSpec]

    @model_validator(mode="after")
    def _check(self) -> "ComputeConfig":
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {self.backend!r}")
        if self.gpu_hourly_usd is not None and self.gpu_hourly_usd < 0:
            raise ValueError("gpu_hourly_usd must not be negative")
        if self.gpu_driver is not None and not DRIVER_PATTERN.match(self.gpu_driver):
            raise ValueError(f"gpu_driver {self.gpu_driver!r} must look like 570.86.15")
        return self


# ============= Loading =============


def merge(base: Mapping[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` with the values of ``over``; nested mappings are merged key by key."""
    merged = dict(base)
    for key, value in over.items():
        current = merged.get(key)
        merged[key] = (
            merge(current, value)
            if isinstance(current, Mapping) and isinstance(value, Mapping)
            else value
        )
    return merged


def load_compute(path: str | Path | None = None) -> ComputeConfig:
    """
    Load the compute config.

    The path comes from the argument, then ``LLMPLATFORM_COMPUTE_CONFIG``. Without either it is
    ``configs/compute.yaml`` in the repository, with ``configs/compute.local.yaml`` laid over it
    when that file exists.
    """
    explicit = path or os.environ.get(CONFIG_ENV_VAR)
    if explicit:
        return load_config(explicit, ComputeConfig)
    committed, local = (
        repo_root() / COMPUTE_CONFIG_RELPATH,
        repo_root() / LOCAL_CONFIG_RELPATH,
    )
    if not local.is_file():
        return load_config(committed, ComputeConfig)
    config = ComputeConfig.model_validate(merge(load_yaml(committed), load_yaml(local)))
    config.check_version()
    return config


def resolve_work_root(config: ComputeConfig) -> Path:
    """Return the storage root, letting ``PLATFORM_ROOT`` override the config value."""
    raw = os.environ.get("PLATFORM_ROOT") or config.work_root
    return Path(os.path.expandvars(raw)).expanduser()


def hardware_record(config: ComputeConfig) -> HardwareRecord:
    """Detect local hardware and merge the provider label and price from the config."""
    record = build_hardware_record(
        provider_label=config.provider_label,
        gpu_hourly_usd=config.gpu_hourly_usd,
        price_source=config.price_source,
        price_date=config.price_date,
        gpu_model_override=config.gpu_model,
    )
    for name, price in config.gpu_prices.items():
        if name.lower() in record.gpu_model.lower():
            return record.model_copy(
                update={
                    "gpu_hourly_usd": price.usd_per_hour,
                    "price_source": price.source,
                    "price_date": price.date,
                }
            )
    return record


# ============= Resources =============


def job_gpus(config: ComputeConfig, job: str, requested: int | None = None) -> int:
    """
    Return the GPU count for a job after checking the backend limit.

    Parameters
    ----------
    config : ComputeConfig
        Loaded compute config.
    job : str
        Job body name, a key of ``config.jobs``.
    requested : int, optional
        Explicit GPU count overriding the job default.

    Returns
    -------
    gpus : int
        GPU count to request.
    """
    if job not in config.jobs:
        raise KeyError(f"unknown job {job!r}; known jobs: {', '.join(sorted(config.jobs))}")
    gpus = config.jobs[job].gpus if requested is None else requested
    if gpus < 0:
        raise ValueError("GPU count must not be negative")
    limit = config.slurm.max_gpus_per_job if config.backend == "slurm" else config.local.max_gpus
    if limit is not None and gpus > limit:
        raise ValueError(
            f"job {job!r} needs {gpus} GPUs but the {config.backend} backend allows at most "
            f"{limit} per job; raise the limit in the compute config if the hardware has more"
        )
    return gpus


def sbatch_args(
    config: ComputeConfig,
    job: str,
    gpus: int | None = None,
    o_smoke: bool = False,
    time_limit: str | None = None,
    log_dir: str = LOG_DIRNAME,
    gpu_type: str | None = None,
) -> list[str]:
    """
    Build the ``sbatch`` option list for a job from the slurm settings.

    Parameters
    ----------
    config : ComputeConfig
        Loaded compute config with ``backend: slurm`` settings.
    job : str
        Job body name.
    gpus : int, optional
        Overrides the job default GPU count.
    o_smoke : bool
        Use the smoke partition and time limit. Jobs marked ``short`` do so on their own when a
        smoke partition is configured.
    time_limit : str, optional
        Overrides the configured time limit.
    log_dir : str
        Directory receiving scheduler output files.
    gpu_type : str, optional
        One of the configured types. Defaults to the first.

    Returns
    -------
    arg_list : list[str]
        One option per element, ready to pass to ``sbatch``.
    """
    slurm = config.slurm
    count = job_gpus(config, job, gpus)
    if gpu_type and gpu_type not in slurm.gpu_types:
        raise ValueError(f"GPU type {gpu_type!r} is not one of {', '.join(slurm.gpu_types)}")
    if count > 0 and config.jobs[job].short and slurm.smoke_partition:
        o_smoke = True
    if count > 0:
        partition = (slurm.smoke_partition if o_smoke else None) or slurm.partition
    else:
        partition = slurm.cpu_partition or slurm.partition
    if partition is None:
        raise ValueError(f"set slurm.partition in {LOCAL_CONFIG_RELPATH} before submitting")
    limit = time_limit or (slurm.smoke_time_limit if o_smoke else slurm.time_limit)
    if not TIME_PATTERN.match(limit):
        raise ValueError(f"time limit {limit!r} must look like HH:MM:SS")
    arg_list = [
        f"--job-name={job}",
        f"--partition={partition}",
        f"--time={limit}",
        f"--output={log_dir}/%x-%j.out",
        f"--error={log_dir}/%x-%j.err",
        f"--cpus-per-task={config.jobs[job].cpus or max(1, count) * slurm.cpus_per_gpu}",
        f"--mem={config.jobs[job].mem_gb or max(1, count) * slurm.mem_per_gpu_gb}G",
    ]
    if count > 0:
        wanted = gpu_type or next(iter(slurm.gpu_types), None)
        gres = f"gpu:{wanted}:{count}" if wanted else f"gpu:{count}"
        arg_list.append(f"--gres={gres}")
    if slurm.account:
        arg_list.append(f"--account={slurm.account}")
    if slurm.qos:
        arg_list.append(f"--qos={slurm.qos}")
    arg_list.extend(slurm.extra_args)
    return arg_list


def parse_start(text: str) -> datetime | None:
    """Return the start time that ``sbatch --test-only`` estimates, in the scheduler's time zone."""
    match = START_PATTERN.search(text)
    return datetime.fromisoformat(match.group(1)) if match else None


def pick_gpu_type(
    config: ComputeConfig, estimate: Callable[[str], datetime | None], now: datetime
) -> str | None:
    """
    Choose a GPU type by the scheduler's estimate.

    The first type that starts within ``fallback_after_minutes`` wins. When none does, the one
    that starts first is taken. ``estimate`` returns ``None`` for a type that is refused.
    """
    slurm = config.slurm
    if len(slurm.gpu_types) < 2:
        return next(iter(slurm.gpu_types), None)
    starts = {}
    for name in slurm.gpu_types:
        start = estimate(name)
        if start is None:
            continue
        if start - now <= timedelta(minutes=slurm.fallback_after_minutes):
            return name
        starts[name] = start
    if not starts:
        raise ValueError("the scheduler accepts this job on no listed GPU type")
    return min(starts, key=lambda name: starts[name])


def estimate_start(options: list[str], job: str) -> datetime | None:
    """Ask the scheduler when a job with these options would start, without submitting it."""
    completed = subprocess.run(
        ["sbatch", "--test-only", *options, SUBMIT_SCRIPT, job],
        capture_output=True,
        text=True,
        check=False,
        timeout=SCHEDULER_TIMEOUT_SECONDS,
    )
    output = completed.stdout + completed.stderr
    print(output.strip(), file=sys.stderr)
    return parse_start(output) if completed.returncode == 0 else None


def shell_env(config: ComputeConfig) -> dict[str, str]:
    """
    Return the environment variables that job scripts source.

    Parameters
    ----------
    config : ComputeConfig
        Loaded compute config.

    Returns
    -------
    env_dict : dict[str, str]
        Variable names mapped to values; paths are absolute.
    """
    root = resolve_work_root(config)
    env_dict = {
        "PLATFORM_ROOT": str(root),
        "ENV_ROOT": str(root / "envs"),
        "HF_HOME": str(root / "hf"),
        "DATA_ROOT": str(root / "data"),
        "CKPT_ROOT": str(root / "checkpoints"),
        "MODEL_ROOT": str(root / "models"),
        "COMPUTE_BACKEND": config.backend,
        "PROVIDER_LABEL": config.provider_label,
        "SLURM_MAX_CHAIN": str(config.slurm.max_chain),
        "LOCAL_TIME_LIMIT_HOURS": str(config.local.time_limit_hours),
        "LOCAL_MAX_RESTARTS": str(config.local.max_restarts),
        "LOCAL_USE_DOCKER": "1" if config.local.use_docker else "0",
        "LOCAL_DOCKER_IMAGE": config.local.docker_image,
    }
    return env_dict


def format_exports(env_dict: dict[str, str]) -> str:
    """Render a variable dict as shell ``export`` lines with safe quoting."""
    return "\n".join(f"export {key}={shlex.quote(value)}" for key, value in env_dict.items())


# ============= CLI =============


def main(argv: list[str] | None = None) -> int:
    """Entry point for ``python -m llmplatform.common.compute``."""
    parser = argparse.ArgumentParser(description="Query the compute configuration.")
    parser.add_argument("--config", default=None, help="path of compute.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("backend", help="print the configured backend")
    sub.add_parser("shell-env", help="print export lines for job scripts")
    sub.add_parser("validate", help="validate the config file")
    sbatch = sub.add_parser("sbatch-args", help="print sbatch options, one per line")
    sbatch.add_argument("--gpu-type", default=None)
    pick = sub.add_parser("pick-gpu", help="ask the scheduler and print the GPU type to request")
    for command in (sbatch, pick):
        command.add_argument("--job", required=True)
        command.add_argument("--gpus", type=int, default=None)
        command.add_argument("--smoke", action="store_true")
        command.add_argument("--time", default=None)
    sub.add_parser("check-price", help="fail when the GPU of this job has no price")
    driver = sub.add_parser("check-driver", help="fail when the driver is too old for the pins")
    driver.add_argument("environments", nargs="+", help="names of requirement files in envs/")
    gpus = sub.add_parser("gpus", help="print the checked GPU count for a job")
    gpus.add_argument("--job", required=True)
    gpus.add_argument("--gpus", type=int, default=None)
    args = parser.parse_args(argv)

    config = load_compute(args.config)
    if args.command == "backend":
        print(config.backend)
    elif args.command == "shell-env":
        print(format_exports(shell_env(config)))
    elif args.command == "validate":
        print(f"ok: backend={config.backend}")
    elif args.command == "sbatch-args":
        for item in sbatch_args(
            config, args.job, args.gpus, args.smoke, args.time, gpu_type=args.gpu_type
        ):
            print(item)
    elif args.command == "pick-gpu":

        def estimate(name: str) -> datetime | None:
            options = sbatch_args(config, args.job, args.gpus, args.smoke, args.time, gpu_type=name)
            return estimate_start(options, args.job)

        print(pick_gpu_type(config, estimate, datetime.now()) or "")
    elif args.command == "check-price":
        hardware = hardware_record(config)
        if hardware.gpu_count > 0 and hardware.gpu_hourly_usd is None:
            raise SystemExit(
                f"error: no price for {hardware.gpu_model}; set gpu_prices or gpu_hourly_usd in "
                f"{LOCAL_CONFIG_RELPATH}, because results of GPU runs need one"
            )
    elif args.command == "check-driver":
        print(require_driver(repo_root() / "envs", args.environments, config.gpu_driver))
    elif args.command == "gpus":
        print(job_gpus(config, args.job, args.gpus))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
