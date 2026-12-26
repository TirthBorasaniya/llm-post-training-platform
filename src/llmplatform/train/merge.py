"""Merge a LoRA adapter into a full-precision base model and save a standalone checkpoint."""

import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

# ============= Constants =============

# a file of every merged model; an earlier version wrote into the folder itself, and this file last
MERGED_MARKER = "tokenizer.json"
PARTIAL_SUFFIX = ".partial"

# ============= Merge =============


def merge_adapter(
    base_path: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    base_revision: str | None = None,
    dtype_name: str = "bfloat16",
) -> Path:
    """
    Merge adapter weights into the base model.

    The base is loaded unquantized in ``dtype_name``, so the merged weights are a standard
    checkpoint that vLLM, SGLang, and llama.cpp load directly. The files are written to a folder
    with another name, which is renamed when all of them are there. A merge that is killed
    therefore does not count as done, and the next one replaces what it left.

    Parameters
    ----------
    base_path : str
        Hub id or directory of the model the adapter was trained on.
    adapter_dir : str or Path
        Directory written by the trainer.
    output_dir : str or Path
        Destination for the merged model and tokenizer, absent or empty.
    base_revision : str, optional
        Revision pin for Hub models.
    dtype_name : str
        Torch dtype name for the merged weights.

    Returns
    -------
    output_dir : Path
        The destination directory.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = getattr(torch, dtype_name)
    kwargs = {"dtype": dtype}
    if base_revision and not os.path.isdir(base_path):
        kwargs["revision"] = base_revision
    base = AutoModelForCausalLM.from_pretrained(base_path, **kwargs)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    destination = Path(output_dir)
    partial = destination.with_name(f"{destination.name}{PARTIAL_SUFFIX}")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    merged.save_pretrained(str(partial), safe_serialization=True)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(partial))
    # complete or absent, so a job that is stopped cannot leave half a model to be used
    os.replace(partial, destination)
    logger.info("merged adapter", extra={"output_dir": str(destination)})
    return destination
