"""
Check on a GPU that vLLM applies LoRA adapters correctly, before any answer depends on it.

The kernel is compiled on this machine, so the check also shows that the driver accepts code from
the compiler of this environment.
"""

import os
import sys
import tempfile
from pathlib import Path

from llmplatform.common.hardware import query_nvidia_smi
from llmplatform.serve.adapter_kernels import VARIABLE, write_configs

# ============= Constants =============

# ranks of one adapter and of two stacked ones
RANKS = (32, 64)
TOKENS, WIDTH = 1029, 1536
LARGEST_ERROR = 0.05
REPEATS = 5


# ============= Check =============


def wrong_values(rank: int) -> int:
    """Apply a random adapter matrix with vLLM's kernel and count values that are wrong."""
    import torch
    from vllm.lora.ops.triton_ops import LoRAKernelMeta, lora_expand

    torch.manual_seed(rank)
    # as in a layer: float32 from the first matrix, and bf16 weights in the second
    inputs = torch.randn(1, TOKENS, rank, device="cuda", dtype=torch.float32)
    weights = (torch.randn(1, WIDTH, rank, device="cuda") * 0.02).to(torch.bfloat16)
    meta = LoRAKernelMeta.make(max_loras=1, max_num_tokens=TOKENS, device="cuda")
    meta.prepare_tensors(torch.zeros(TOKENS, dtype=torch.int32, device="cuda"))
    expected = inputs[0] @ weights[0].float().T
    wrong = 0
    # the error depends on timing, so one correct run proves little
    for _ in range(REPEATS):
        output = torch.zeros(TOKENS, WIDTH, device="cuda", dtype=torch.bfloat16)
        arguments = meta.meta_args(TOKENS, False)
        lora_expand(inputs, [weights], output, *arguments, offset_start=0, add_inputs=False)
        close = (output.float() - expected).abs() <= LARGEST_ERROR
        wrong += int((~close).sum())
    return wrong


def main() -> int:
    """Run the kernel at every rank we serve; the exit status is 1 when a value is wrong."""
    import torch

    names = [gpu["name"] for gpu in query_nvidia_smi()]
    if torch.cuda.get_device_name() not in names:
        # vLLM looks the settings up by the first name, and the server writes them by the others
        print(f"problem: PyTorch calls the GPU {torch.cuda.get_device_name()!r}", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as folder:
        write_configs(Path(folder), names)
        os.environ[VARIABLE] = folder
        counts = {rank: wrong_values(rank) for rank in RANKS}
    for rank, wrong in counts.items():
        if wrong:
            print(
                f"problem: vLLM's adapter kernel gives {wrong} wrong values at rank {rank}; do not "
                "serve adapters on this GPU",
                file=sys.stderr,
            )
    if not any(counts.values()):
        print(f"ok: adapters of rank {' and '.join(map(str, RANKS))} give the right values")
    return int(any(counts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
