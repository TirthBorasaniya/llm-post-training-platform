"""Serve LoRA adapters of several training stages from one server with one base model."""

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llmplatform.common.io import read_json, write_json

# ============= Constants =============

ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = "adapter_model.safetensors"
# where a training run puts its final adapter and its merged model
ADAPTER_DIRNAME = "adapter"
MERGED_DIRNAME = "merged"
# values the server accepts for its largest adapter rank
SERVER_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
# adapter variants whose weight change is not scaling * B * A for every module
UNSUPPORTED = ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save")


# ============= Lineage =============


def adapter_config(adapter: Path) -> dict[str, Any]:
    """Return the settings an adapter was saved with."""
    return dict(read_json(adapter / ADAPTER_CONFIG))


def lineage(adapter: Path) -> list[Path]:
    """
    Return the adapters that turn the first base model into this adapter's model, in order.

    A stage that starts from the merged model of another run names that directory as its base. The
    other run's adapter then comes first.
    """
    base = Path(adapter_config(adapter)["base_model_name_or_path"])
    if base.name != MERGED_DIRNAME:
        return [adapter]
    below = base.parent / ADAPTER_DIRNAME
    if not (below / ADAPTER_CONFIG).is_file():
        raise FileNotFoundError(f"{adapter} was trained on {base}, but {below} has no adapter")
    return [*lineage(below), adapter]


def root_model(chain: Sequence[Path]) -> str:
    """Return the Hub id or directory of the model below the first adapter."""
    return str(adapter_config(chain[0])["base_model_name_or_path"])


# ============= Stacking =============


def stack_adapters(chain: Sequence[Path], output: Path) -> Path:
    """
    Write one adapter that has the effect of several applied in order.

    The weight change of an adapter is ``scaling * B @ A``. The sum of the changes is again of this
    form with the A matrices stacked by rows and the scaled B matrices by columns, so the rank is
    the sum of the ranks. The result is exact up to the rounding of the merged models that the
    later adapters were trained on.
    """
    import torch
    from safetensors.torch import load_file, save_file

    configs = [adapter_config(path) for path in chain]
    for path, config in zip(chain, configs, strict=True):
        used = [name for name in UNSUPPORTED if config.get(name)]
        if used:
            raise ValueError(f"{path} cannot be stacked: it uses {', '.join(used)}")
    weights = [load_file(path / ADAPTER_WEIGHTS) for path in chain]
    if any(item.keys() != weights[0].keys() for item in weights):
        raise ValueError(f"the adapters of {chain[-1]} do not change the same modules")
    stacked = {}
    for name in weights[0]:
        parts = [item[name].to(torch.float32) for item in weights]
        if ".lora_B." in name:
            scales = [config["lora_alpha"] / config["r"] for config in configs]
            parts = [part * scale for part, scale in zip(parts, scales, strict=True)]
            stacked[name] = torch.cat(parts, dim=1).contiguous()
        else:
            stacked[name] = torch.cat(parts, dim=0).contiguous()
    rank = sum(int(config["r"]) for config in configs)
    partial = output.with_name(f"{output.name}.partial")
    partial.mkdir(parents=True, exist_ok=True)
    save_file(stacked, partial / ADAPTER_WEIGHTS, metadata={"format": "pt"})
    write_json(
        partial / ADAPTER_CONFIG,
        {
            **configs[-1],
            "base_model_name_or_path": configs[0]["base_model_name_or_path"],
            "revision": configs[0].get("revision"),
            "r": rank,
            "lora_alpha": rank,
            "target_modules": sorted(configs[-1]["target_modules"]),
        },
    )
    # complete or absent, so a stopped job cannot leave half an adapter to be served
    os.replace(partial, output)
    return output


def served_adapter(adapter: Path, folder: Path) -> Path:
    """
    Return an adapter with the effect of ``adapter`` that fits the first base model.

    An adapter trained on that model is returned as it is. Another one is stacked on the adapters
    below it, once, in ``folder``.
    """
    chain = lineage(adapter)
    if len(chain) == 1:
        return adapter
    output = folder / adapter.name
    return output if output.is_dir() else stack_adapters(chain, output)


def copy_adapter_files(adapter: Path, output: Path) -> None:
    """Copy the two files that define an adapter."""
    output.mkdir(parents=True, exist_ok=True)
    for name in (ADAPTER_CONFIG, ADAPTER_WEIGHTS):
        shutil.copyfile(adapter / name, output / name)


# ============= Server =============


def server_rank(ranks: Sequence[int]) -> int:
    """Return the smallest rank setting of the server that fits every adapter."""
    return next(value for value in SERVER_RANKS if value >= max(ranks))


def server_options(model: str, adapters: Mapping[str, Path]) -> list[str]:
    """Return the options of ``llmplatform.serve.launch`` that serve adapters by name."""
    rank = server_rank([int(adapter_config(path)["r"]) for path in adapters.values()])
    flags = ["--enable-lora", "--max-lora-rank", str(rank), "--lora-modules"]
    flags += [f"{name}={path}" for name, path in adapters.items()]
    return ["--model", model, *(f"--server-arg={flag}" for flag in flags)]
