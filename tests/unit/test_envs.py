"""The pinned environments run on the oldest driver that the setup check lets through."""

import re
from pathlib import Path

import pytest

from llmplatform.common.wheel_libraries import (
    CUDA_12_ENVIRONMENTS,
    RECORD_RELPATH,
    read_pins,
    read_record,
    unfit_pins,
)
from llmplatform.serve.engine_sources import pinned_version

pytestmark = pytest.mark.unit


def pins(root: Path, name: str) -> dict[str, str]:
    """Return the pinned version of every package of an environment."""
    text = (root / f"envs/{name}.txt").read_text()
    return dict(re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)$", text, flags=re.MULTILINE))


@pytest.mark.parametrize("name", CUDA_12_ENVIRONMENTS)
def test_no_package_needs_a_cuda_13_driver(root: Path, name: str) -> None:
    versions = pins(root, name)
    assert versions["nvidia-cuda-runtime-cu12"].startswith("12.")
    # CUDA 13 packages carry no suffix or -cu13, and either would be loaded next to CUDA 12
    libraries = {"cublas", "cudnn", "cufft", "cusolver", "cusparse", "nccl", "cuda-runtime"}
    assert not [
        item
        for item in versions
        if item.startswith("nvidia-")
        and item.removeprefix("nvidia-").removesuffix("-cu13") in libraries
    ]


def test_the_monitor_environment_only_adds_packages_to_the_training_one(root: Path) -> None:
    """It links to that environment, so every version that they share has to be the same."""
    training, monitor = (pins(root, name) for name in ("train", "monitor"))
    added = {name: version for name, version in monitor.items() if training.get(name) != version}
    assert set(added) == {"greenlet", "nnsight", "websocket-client", "zstandard"}


@pytest.mark.parametrize("name", CUDA_12_ENVIRONMENTS)
def test_every_package_has_libraries_for_cuda_12_or_needs_none(root: Path, name: str) -> None:
    """PyPI gives a CUDA 13 build under a plain version number, so the wheels were looked into."""
    locked = read_pins((root / f"envs/{name}.txt").read_text())
    assert unfit_pins(locked, read_record(root / RECORD_RELPATH), 12) == []


@pytest.mark.parametrize("name", ["grpo", "serve-vllm"])
def test_packages_with_gpu_code_are_built_for_one_cuda_version(root: Path, name: str) -> None:
    """torchvision refuses to load next to a PyTorch of another CUDA version."""
    versions = pins(root, name)
    builds = {item: versions[item].partition("+")[2] for item in ("torch", "torchvision", "vllm")}
    assert set(builds.values()) == {"cu129"}, builds
    assert versions["torchaudio"].endswith("+cu129")


@pytest.mark.parametrize("name", CUDA_12_ENVIRONMENTS)
def test_special_builds_name_the_index_that_has_them(root: Path, name: str) -> None:
    """A version such as 2.13.0+cu129 is not on PyPI, so the file has to say where it is."""
    text = (root / f"envs/{name}.txt").read_text()
    for package, version in pins(root, name).items():
        if "+" in version:
            build = version.partition("+")[2]
            assert re.search(rf"^--find-links https://\S+/{build}/{package}/$", text, re.MULTILINE)


def test_grpo_and_serving_use_one_vllm(root: Path) -> None:
    shared = ("vllm", "torch", "transformers", "triton", "flashinfer-python")
    grpo, serving = pins(root, "grpo"), pins(root, "serve-vllm")
    assert [grpo[item] for item in shared] == [serving[item] for item in shared]


def test_the_container_has_the_pinned_vllm_and_cuda(root: Path) -> None:
    images = dict(
        line.split()
        for line in (root / "envs/images.txt").read_text().splitlines()
        if not line.startswith("#")
    )
    public, _, build = pins(root, "serve-vllm")["vllm"].partition("+")
    assert images["serve-vllm"].endswith(f":v{public}-{build}")


def test_the_source_version_leaves_out_the_build(root: Path) -> None:
    """The Python source on PyPI is the same for every CUDA build of a version."""
    assert "+" in pins(root, "serve-vllm")["vllm"]
    assert pinned_version(root, "vllm") == pins(root, "serve-vllm")["vllm"].partition("+")[0]
