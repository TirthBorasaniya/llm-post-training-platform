"""
Kernel settings that keep vLLM's LoRA adapters correct on Hopper GPUs.

On an H100 or H200, vLLM up to 0.32 returns wrong values for adapters when the server allows rank 64
or more: the kernel that applies the second adapter matrix runs in two overlapping stages, and the
assembler reuses a register too early (vllm-project/vllm#61906, triton-lang/triton#9433). vLLM 0.33
runs it in one stage. ``VLLM_TUNED_CONFIG_FOLDER`` sets the same in earlier versions.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llmplatform.common.hardware import query_nvidia_smi
from llmplatform.common.io import write_json
from llmplatform.serve.engines import ServerSpec

# ============= Constants =============

VARIABLE = "VLLM_TUNED_CONFIG_FOLDER"
# output matrices that vLLM joins in one layer; a single one has wider blocks by default
LARGEST_SLICE_COUNT = 8
SINGLE_BLOCK, JOINED_BLOCK = 128, 64


# ============= Settings =============


def kernel_config(slices: int) -> dict[str, Any]:
    """Return vLLM's default settings of the kernel with one stage instead of two."""
    return {
        "block_m": 64,
        "block_n": SINGLE_BLOCK if slices == 1 else JOINED_BLOCK,
        "block_k": 32,
        "num_warps": 4,
        "num_ctas": 1,
        "num_stages": 1,
        "max_nreg": None,
    }


def write_configs(folder: Path, gpu_names: Sequence[str]) -> None:
    """
    Write the settings files that vLLM looks up by GPU name.

    vLLM selects by adapters, slices, batch, rank, and width, and takes the nearest entry for all
    but the slices. One entry per slice count therefore covers every shape.
    """
    content = {
        "1": {
            str(slices): {"1": {"1": {"1": kernel_config(slices)}}}
            for slices in range(1, LARGEST_SLICE_COUNT + 1)
        }
    }
    for name in sorted(set(gpu_names)):
        label = name.replace(" ", "_").replace("-", "_")
        for add_inputs in ("TRUE", "FALSE"):
            write_json(folder / f"{label}_EXPAND_{add_inputs}.json", content)


def prepare_adapters(spec: ServerSpec, folder: Path) -> None:
    """
    Give a vLLM server that serves adapters the settings for the GPUs of this machine.

    Raises ``RuntimeError`` when the GPU name is unknown. vLLM would then not find the settings and
    could answer wrongly without an error.
    """
    if spec.engine != "vllm" or "--enable-lora" not in spec.extra_args:
        return
    names = [gpu["name"] for gpu in query_nvidia_smi()]
    if not names:
        raise RuntimeError("nvidia-smi names no GPU, so the adapter settings cannot be written")
    write_configs(folder, names)
    spec.env_extra[VARIABLE] = str(folder.resolve())
