"""Tests for the kernel settings that keep vLLM's adapters correct on Hopper GPUs."""

import json
from pathlib import Path

import pytest

from llmplatform.serve import adapter_kernels
from llmplatform.serve.adapter_kernels import VARIABLE, prepare_adapters, write_configs
from llmplatform.serve.engines import ServerSpec, build_env

pytestmark = pytest.mark.unit


def adapter_spec(engine: str = "vllm", *flags: str) -> ServerSpec:
    return ServerSpec(engine=engine, model_path="/m", extra_args=list(flags))  # type: ignore[arg-type]


def test_a_server_with_adapters_gets_the_settings_of_its_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gpus = [{"name": "NVIDIA H200", "driver": "570.86.15", "memory_mib": "1"}]
    monkeypatch.setattr(adapter_kernels, "query_nvidia_smi", lambda: gpus)
    spec = adapter_spec("vllm", "--enable-lora", "--max-lora-rank", "64")
    prepare_adapters(spec, tmp_path)
    assert build_env(spec)[VARIABLE] == str(tmp_path)
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {"NVIDIA_H200_EXPAND_TRUE.json", "NVIDIA_H200_EXPAND_FALSE.json"}


def test_other_servers_are_left_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter_kernels, "query_nvidia_smi", lambda: [])
    for spec in (adapter_spec("vllm"), adapter_spec("sglang", "--enable-lora")):
        prepare_adapters(spec, tmp_path)
        assert build_env(spec) == {} and not list(tmp_path.iterdir())


def test_an_unknown_gpu_stops_the_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without its name the settings would not be found, and the answers could be wrong."""
    monkeypatch.setattr(adapter_kernels, "query_nvidia_smi", lambda: [])
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        prepare_adapters(adapter_spec("vllm", "--enable-lora"), tmp_path)


def test_settings_are_rewritten_and_valid(tmp_path: Path) -> None:
    write_configs(tmp_path, ["NVIDIA A100-SXM4-80GB", "NVIDIA A100-SXM4-80GB"])
    write_configs(tmp_path, ["NVIDIA A100-SXM4-80GB"])
    files = sorted(tmp_path.iterdir())
    assert [path.name for path in files] == [
        "NVIDIA_A100_SXM4_80GB_EXPAND_FALSE.json",
        "NVIDIA_A100_SXM4_80GB_EXPAND_TRUE.json",
    ]
    assert json.loads(files[0].read_text()) == json.loads(files[1].read_text())
