"""Check that this environment's PyTorch can use the GPU of the machine, before a long job."""

import sys
from typing import Any

# ============= Check =============


def problems(torch: Any) -> list[str]:
    """Return what keeps the pinned jobs from running on this GPU; empty when nothing does."""
    if not torch.cuda.is_available():
        return [
            f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) finds no usable GPU; compare "
            "the driver version above with the one this CUDA version needs"
        ]
    found = []
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        found.append("the GPU has no bf16 support")
    values = torch.ones(256, 256, device="cuda", dtype=torch.bfloat16)
    if float((values @ values)[0, 0]) != 256.0:
        found.append("a small matrix product gave a wrong result")
    return found


def main() -> int:
    """Print the versions and the verdict; the exit status is 1 when a job would fail."""
    import torch

    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    found = problems(torch)
    if not found:
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        print(f"ok: {torch.cuda.get_device_name(0)}, {memory:.0f} GiB, bf16")
    for text in found:
        print(f"problem: {text}", file=sys.stderr)
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
