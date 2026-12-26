"""Compare the NVIDIA driver with the CUDA version that the pinned environments need."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from llmplatform.common.hardware import query_nvidia_smi

# ============= Constants =============

# oldest driver branch for every version of a CUDA major release, from "Minor Version
# Compatibility" in docs.nvidia.com/deploy/cuda-compatibility
OLDEST_DRIVERS = {11: 450, 12: 525, 13: 580}
RUNTIME_PATTERN = re.compile(r"^nvidia-cuda-runtime(?:-cu\d+)?==(\d+)\.(\d+)", re.MULTILINE)


# ============= Requirements =============


def cuda_version(requirements: str) -> tuple[int, int] | None:
    """Return the CUDA version an environment is pinned to, or ``None`` without GPU packages."""
    match = RUNTIME_PATTERN.search(requirements)
    return (int(match.group(1)), int(match.group(2))) if match else None


def required_driver(cuda_major: int) -> int:
    """Return the oldest driver branch that runs a CUDA major release."""
    if cuda_major not in OLDEST_DRIVERS:
        raise ValueError(f"the oldest driver for CUDA {cuda_major} is not recorded in {__name__}")
    return OLDEST_DRIVERS[cuda_major]


def branch(driver: str) -> int:
    """Return the branch of a driver version, such as 570 for 570.86.15."""
    return int(driver.split(".")[0])


# ============= Check =============


@dataclass
class DriverReport:
    """Environments that run on a driver, and why the others do not."""

    fits: list[str] = field(default_factory=list)
    too_new: dict[str, str] = field(default_factory=dict)

    def message(self, driver: str) -> str:
        """Explain what cannot run and what to install instead."""
        lines = [f"the NVIDIA driver {driver} is too old:"]
        lines += [f"  {name} needs {need}" for name, need in self.too_new.items()]
        if self.fits:
            lines.append(
                "these environments run on it: "
                f"scripts/run_job.sh setup_envs -- {' '.join(self.fits)}"
            )
        return "\n".join(lines)


def cuda_environments(folder: Path, names: Sequence[str]) -> dict[str, tuple[int, int] | None]:
    """Return the CUDA version of each named environment from its pinned requirement file."""
    versions = {}
    for name in names:
        path = folder / f"{name}.txt"
        if not path.is_file():
            raise ValueError(f"there is no environment {name}: {path} is missing")
        versions[name] = cuda_version(path.read_text(encoding="utf-8"))
    return versions


def check_driver(folder: Path, names: Sequence[str], driver: str) -> DriverReport:
    """Sort environments by whether this driver runs them."""
    report = DriverReport()
    for name, version in cuda_environments(folder, names).items():
        if version is not None and branch(driver) < required_driver(version[0]):
            report.too_new[name] = (
                f"CUDA {version[0]}.{version[1]} and driver {required_driver(version[0])} or newer"
            )
        else:
            report.fits.append(name)
    return report


def require_driver(folder: Path, names: Sequence[str], configured: str | None) -> str:
    """
    Check named environments against the driver and return a line for the job log.

    The driver of this node counts. A node without a GPU, where environments are usually installed,
    uses the configured one. Raises ``SystemExit`` with the reason when an environment cannot run,
    or when no driver is known and one of them needs it.
    """
    found = [gpu["driver"] for gpu in query_nvidia_smi()]
    driver = found[0] if found else configured
    if driver is None:
        if not any(cuda_environments(folder, names).values()):
            return "ok: these environments need no driver"
        raise SystemExit(
            "error: the NVIDIA driver is unknown, because this node has no GPU. "
            "Set gpu_driver in configs/compute.local.yaml to the driver of the GPU nodes, which "
            '"scripts/run_job.sh env_info --gpus 1" prints'
        )
    report = check_driver(folder, names, driver)
    if report.too_new:
        raise SystemExit(f"error: {report.message(driver)}")
    if found and configured and branch(found[0]) < branch(configured):
        raise SystemExit(
            f"error: this node has driver {found[0]}, but gpu_driver says {configured}; correct it "
            "in configs/compute.local.yaml"
        )
    return f"ok: driver {driver} runs {', '.join(names)}"
