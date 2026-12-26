"""The pinned vLLM reads the adapter kernel settings and gives the values that avoid the error."""

import ast
import functools
import json
import logging
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llmplatform.serve.adapter_kernels import write_configs

pytestmark = pytest.mark.unit

SOURCE = "lora/ops/triton_ops"


def kernel_settings(source: Path, folder: Path | None, gpu: str) -> Callable[..., dict[str, Any]]:
    """Return vLLM's own lookup of kernel settings, with a stand-in for the GPU."""
    tree = ast.parse((source / SOURCE / "utils.py").read_text())
    names = {"load_lora_op_config", "get_lora_op_configs"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in body} == names
    log = logging.getLogger("engine")
    log_once = SimpleNamespace(warning_once=log.warning, info_once=log.info)
    scope: dict[str, Any] = {
        "functools": functools,
        "json": json,
        "Path": Path,
        "Any": Any,
        "logger": log_once,
        "is_batch_invariant": False,
        "envs": SimpleNamespace(VLLM_TUNED_CONFIG_FOLDER=folder and str(folder)),
        "torch": SimpleNamespace(cuda=SimpleNamespace(get_device_name=lambda: gpu)),
        "next_power_of_2": lambda value: 1 << (value - 1).bit_length(),
    }
    exec(compile(ast.Module(body=[*body], type_ignores=[]), "utils.py", "exec"), scope)
    return scope["get_lora_op_configs"]


SHAPES = [
    dict(
        op_type="expand",
        max_loras=loras,
        batch=batch,
        hidden_size=hidden,
        rank=rank,
        num_slices=slices,
        add_inputs=add,
    )
    for loras in (1, 2)
    for batch in (1, 129, 4096)
    for hidden in (256, 1536, 8960)
    for rank in (32, 64, 128)
    for slices in (1, 2, 3)
    for add in (True, False)
]


@pytest.mark.parametrize("gpu", ["NVIDIA H200", "NVIDIA A100-SXM4-80GB"])
def test_adapter_kernels_run_in_one_stage_and_change_nothing_else(
    gpu: str, tmp_path: Path, engine_source: Callable[[str], Path]
) -> None:
    write_configs(tmp_path, [gpu])
    default = kernel_settings(engine_source("vllm"), None, gpu)
    configured = kernel_settings(engine_source("vllm"), tmp_path, gpu)
    for shape in SHAPES:
        before, after = default(**shape), configured(**shape)
        assert before["num_stages"] == 2 and after == {**before, "num_stages": 1}, shape
    shrink = dict(op_type="shrink", max_loras=1, batch=64, hidden_size=1536, rank=64, num_slices=1)
    assert configured(**shrink) == default(**shrink)


def test_the_pinned_version_still_needs_the_settings(engine_source: Callable[[str], Path]) -> None:
    """vLLM 0.33 sets one stage itself; when the pin moves there, the settings can go."""
    text = (engine_source("vllm") / SOURCE / "lora_expand_op.py").read_text()
    assert 'NUM_STAGES = kernel_config["num_stages"]' in text
    assert "NUM_STAGES = 1" not in text


def test_the_kernel_installer_exists_in_the_pinned_version(
    root: Path, engine_source: Callable[[str], Path]
) -> None:
    cli = engine_source("vllm") / "entrypoints/cli"
    assert (
        "python -m vllm.entrypoints.cli.main download-kernels"
        in (root / "jobs/setup_envs.sh").read_text()
    )
    assert 'name = "download-kernels"' in (cli / "download_kernels.py").read_text()
    main = (cli / "main.py").read_text()
    assert "download_kernels" in main and '__name__ == "__main__"' in main


def test_the_gpu_check_uses_the_interface_of_the_pinned_version(
    root: Path, engine_source: Callable[[str], Path]
) -> None:
    base = engine_source("vllm") / SOURCE
    functions = {
        node.name: [item.arg for item in node.args.args]
        for name in ("lora_expand_op.py", "lora_kernel_metadata.py")
        for node in ast.walk(ast.parse((base / name).read_text()))
        if isinstance(node, ast.FunctionDef)
    }
    assert functions["make"][:3] == ["max_loras", "max_num_tokens", "device"]
    assert functions["prepare_tensors"] == ["self", "token_lora_mapping"]
    assert functions["meta_args"] == ["self", "token_nums", "specialize_active_lora"]
    assert functions["_lora_expand"][:3] == ["inputs", "lora_b_weights", "output_tensor"]
    assert functions["_lora_expand"][-2:] == ["offset_start", "add_inputs"]
    exported = (base / "__init__.py").read_text()
    used = (root / "src/llmplatform/serve/adapter_check.py").read_text()
    assert "import LoRAKernelMeta, lora_expand" in used
    assert '"LoRAKernelMeta"' in exported and '"lora_expand"' in exported
