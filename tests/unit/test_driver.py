"""Tests for the check of the NVIDIA driver before environments are installed."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common import driver
from llmplatform.common.compute import load_compute, main
from llmplatform.common.driver import check_driver, cuda_version, required_driver

pytestmark = pytest.mark.unit


def test_the_cuda_version_is_read_from_the_pins() -> None:
    assert cuda_version("torch==2.14.1+cu126\nnvidia-cuda-runtime-cu12==12.6.77\n") == (12, 6)
    assert cuda_version("nvidia-cuda-runtime==13.2.86\nnvidia-cuda-nvrtc==13.0.1\n") == (13, 2)
    assert cuda_version("numpy==2.4.6\nnvidia-ml-py==13.620.70\n") is None


def test_every_environment_with_pytorch_names_its_cuda_version(root: Path) -> None:
    """Otherwise the check would let it through on any driver."""
    for path in sorted((root / "envs").glob("*.txt")):
        text = path.read_text()
        if "\ntorch==" in f"\n{text}":
            # a build for the CPU runs without a driver, and must not bring CUDA libraries along
            assert (cuda_version(text) is None) == ("+cpu\n" in text), path.name


def test_the_oldest_drivers_are_those_of_nvidia() -> None:
    assert [required_driver(major) for major in (11, 12, 13)] == [450, 525, 580]
    with pytest.raises(ValueError, match="CUDA 14"):
        required_driver(14)


def test_the_pins_of_the_contract_jobs_run_on_driver_570(root: Path) -> None:
    report = check_driver(root / "envs", ["core", "train", "grpo", "serve-vllm"], "570.86.15")
    assert report.too_new == {} and report.fits == ["core", "train", "grpo", "serve-vllm"]


def test_environments_that_need_a_newer_driver_are_named(root: Path) -> None:
    report = check_driver(root / "envs", ["core", "distill", "train", "demo"], "570.86.15")
    assert report.fits == ["core", "train", "demo"] and list(report.too_new) == ["distill"]
    text = report.message("570.86.15")
    for part in ("570.86.15", "distill needs CUDA 13", "driver 580"):
        assert part in text
    assert "setup_envs -- core train demo" in text
    assert check_driver(root / "envs", ["distill"], "580.65.06").too_new == {}


# ============= Command =============


def write_config(root: Path, folder: Path, gpu_driver: str | None) -> Path:
    path = folder / "compute.yaml"
    text = (root / "configs/compute.yaml").read_text()
    assert "gpu_driver: null" in text
    value = "null" if gpu_driver is None else f'"{gpu_driver}"'
    path.write_text(text.replace("gpu_driver: null", f"gpu_driver: {value}"))
    return path


def run(config: Path, *names: str) -> int:
    return main(["--config", str(config), "check-driver", *names])


def on_node(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    gpus = [{"name": "GPU", "driver": version, "memory_mib": "1"}] if version else []
    monkeypatch.setattr(driver, "query_nvidia_smi", lambda: gpus)


def test_a_node_without_a_gpu_uses_the_configured_driver(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    on_node(monkeypatch, None)
    config = write_config(root, tmp_path, "570.86.15")
    assert run(config, "core", "train", "grpo", "serve-vllm") == 0
    assert "ok: driver 570.86.15" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="distill needs"):
        run(config, "train", "distill")


def test_an_unknown_driver_stops_before_the_install(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_node(monkeypatch, None)
    config = write_config(root, tmp_path, None)
    with pytest.raises(SystemExit) as error:
        run(config, "train")
    for part in ("gpu_driver", "compute.local.yaml", "env_info --gpus 1"):
        assert part in str(error.value)
    # an environment without GPU packages needs no driver
    assert run(config, "core") == 0


def test_the_driver_of_the_node_counts_over_the_configured_one(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    on_node(monkeypatch, "570.86.15")
    with pytest.raises(SystemExit, match=r"570\.86\.15"):
        run(write_config(root, tmp_path, "580.65.06"), "distill")
    # an outdated entry would let the setup job install what this node cannot run
    with pytest.raises(SystemExit, match="gpu_driver says 580.65.06"):
        run(write_config(root, tmp_path, "580.65.06"), "train")
    assert run(write_config(root, tmp_path, "570.86.15"), "train") == 0


@pytest.mark.parametrize("value", ["570", "latest", "570.x"])
def test_the_configured_driver_has_the_form_of_a_version(
    root: Path, tmp_path: Path, value: str
) -> None:
    with pytest.raises(ValueError, match="gpu_driver"):
        load_compute(write_config(root, tmp_path, value))


# ============= Setup job =============


def run_setup(root: Path, tmp_path: Path, gpu_driver: str, *names: str) -> tuple[Any, list[str]]:
    """Run the setup job on a machine without a GPU, with a recorder in place of uv."""
    tools, log = tmp_path / "tools", tmp_path / "uv.log"
    tools.mkdir()
    # "uv venv ... FOLDER" leaves an environment behind whose interpreter does nothing
    (tools / "uv").write_text(
        f'#!/bin/bash\necho "$*" >> "{log}"\n[ "$1" = venv ] || exit 0\n'
        'bin="${!#}/bin"; mkdir -p "$bin"; echo "PATH=$bin:$PATH" > "$bin/activate"\n'
        'printf "#!/bin/bash\\n" > "$bin/python"; chmod +x "$bin/python"\n'
    )
    (tools / "uv").chmod(0o755)
    completed = subprocess.run(
        ["bash", str(root / "jobs/setup_envs.sh"), *names],
        cwd=root,
        env={
            "PATH": f"{tools}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "PLATFORM_ROOT": str(tmp_path / "platform"),
            "PLATFORM_ENV_FILE": str(tmp_path / "none"),
            "LLMPLATFORM_COMPUTE_CONFIG": str(write_config(root, tmp_path, gpu_driver)),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        capture_output=True,
        text=True,
    )
    return completed, log.read_text().splitlines() if log.is_file() else []


def test_the_setup_job_installs_nothing_on_an_old_driver(root: Path, tmp_path: Path) -> None:
    completed, calls = run_setup(root, tmp_path, "510.47.03", "core", "train", "grpo")
    assert completed.returncode != 0 and calls == []
    assert "train needs CUDA 12.6 and driver 525 or newer" in completed.stderr
    assert "510.47.03" in completed.stderr and "Traceback" not in completed.stderr
    assert completed.stderr.rstrip().endswith("nothing was installed")


def test_the_setup_job_replaces_packages_of_an_earlier_install(root: Path, tmp_path: Path) -> None:
    """Installing over it would leave the CUDA 13 libraries next to those of CUDA 12."""
    completed, calls = run_setup(root, tmp_path, "570.86.15", "core", "train")
    assert completed.returncode == 0, completed.stderr
    installs = [call for call in calls if call.startswith("pip")]
    assert [call.split()[:2] for call in installs] == [["pip", "sync"]] * 2
    assert installs[1].endswith("envs/train.txt")
