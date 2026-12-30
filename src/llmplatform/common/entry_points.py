"""
Import what the jobs run in each environment.

A package can install without an error and still not load, for example when it was built for another
CUDA version. The setup job runs this in every environment, before a job waits for a GPU. None of
these imports needs one. In the training environments it also records a run in a tracking store,
because MLflow loads and checks its store only when a run starts.
"""

import argparse
import importlib
import os
import sys
import tempfile
import traceback
from pathlib import Path

from llmplatform.common.tracking import check_tracking

# ============= Constants =============

VLLM_SERVER = (
    "vllm.entrypoints.cli.main",
    "vllm.entrypoints.cli.serve",
    # loaded by the process that the server starts for the model
    "vllm.v1.engine.core",
    "vllm.v1.worker.gpu_worker",
    "vllm.model_executor.models.qwen2",
    "vllm.lora.ops.triton_ops:LoRAKernelMeta",
    "vllm.lora.ops.triton_ops:lora_expand",
)
MODELS = (
    "transformers:AutoConfig",
    "transformers:AutoModelForCausalLM",
    "transformers:AutoTokenizer",
    "transformers:TrainerCallback",
    "transformers:TrainerControl",
    "transformers:TrainerState",
    "transformers:TrainingArguments",
    "transformers.integrations:MLflowCallback",
    "transformers.models.qwen2.modeling_qwen2",
)
TRAINING = (
    *MODELS,
    "llmplatform.train.stages",
    "datasets:Dataset",
    "datasets:load_dataset",
    "peft:LoraConfig",
    "peft:PeftModel",
    "trl:SFTConfig",
    "trl:SFTTrainer",
    "accelerate.commands.launch",
    "mlflow",
)
GRPO = ("trl:GRPOConfig", "trl:GRPOTrainer")
DISTILLATION = (
    *TRAINING,
    "llmplatform.distill.opd",
    "trl:DistillationConfig",
    "trl:DistillationTrainer",
)
# environment -> modules, or a module and a name in it; TRL and Transformers load a module only when
# one of its names is used
ENTRY_POINTS = {
    "core": (
        "llmplatform.contracts.cli",
        "llmplatform.contracts.release_cli",
        "llmplatform.contracts.rewards_cli",
        "llmplatform.contracts.monitors_cli",
        "llmplatform.bench.cli",
        "llmplatform.disagg.cli",
        "llmplatform.distill.cli",
        "llmplatform.eval.cli",
        "llmplatform.speculative.cli",
    ),
    "train": (
        *TRAINING,
        *GRPO,
        "trl:DPOConfig",
        "trl:DPOTrainer",
        "trl.experimental.orpo:ORPOConfig",
        "trl.experimental.orpo:ORPOTrainer",
        "trl.experimental.cpo:CPOConfig",
        "trl.experimental.cpo:CPOTrainer",
        "transformers:BitsAndBytesConfig",
        "bitsandbytes",
        "deepspeed",
    ),
    "grpo": (*TRAINING, *GRPO, "vllm:LLM", "vllm:SamplingParams", *VLLM_SERVER),
    "monitor": (
        *MODELS,
        "llmplatform.contracts.monitors_cli",
        "nnsight:NNsight",
        "nnsight:save",
        "peft:PeftModel",
    ),
    "distill": DISTILLATION,
    "distill-vllm": (*DISTILLATION, "vllm:LLM", *VLLM_SERVER),
    "eval": (*MODELS, "lm_eval.__main__", "lm_eval.models.huggingface"),
    "eval-vllm": ("lm_eval.__main__", "lm_eval.models.vllm_causallms", "vllm:LLM", *VLLM_SERVER),
    "quantize": (
        *MODELS,
        "datasets:Dataset",
        "gguf",
        "llmcompressor:oneshot",
        "llmcompressor.modifiers.quantization:QuantizationModifier",
        "llmcompressor.modifiers.transform.awq:AWQModifier",
    ),
    "demo": (
        "llmplatform.contracts.demo_cli",
        "llama_cpp",
        "llama_cpp.llama_chat_format:Jinja2ChatFormatter",
        # for the converter of llama.cpp
        "sentencepiece",
        "torch",
        "transformers:AutoConfig",
        "transformers:AutoTokenizer",
    ),
    "serve-sglang": (
        "sglang.launch_server",
        "sglang.srt.entrypoints.http_server",
        "sglang.srt.managers.scheduler",
        "sglang_router.launch_router",
    ),
    "serve-vllm": VLLM_SERVER,
}


# ============= Check =============


def load(entry: str) -> None:
    """Import ``module`` or ``module:name``."""
    module, _, name = entry.partition(":")
    loaded = importlib.import_module(module)
    if name:
        getattr(loaded, name)


def first_cause(error: BaseException) -> str:
    """
    Return the error behind a lazy import and the file that raised it.

    TRL and Transformers raise their own error from the real one. Errors that were already handled
    when the real one occurred are not followed.
    """
    while error.__cause__ is not None:
        error = error.__cause__
    frames = traceback.extract_tb(error.__traceback__)
    place = f" ({frames[-1].filename}:{frames[-1].lineno})" if frames else ""
    return f"{type(error).__name__}: {error}{place}"


def broken_entries(entries: tuple[str, ...]) -> dict[str, str]:
    """Import every entry and return the cause for each one that fails."""
    broken = {}
    for entry in entries:
        try:
            load(entry)
        # a missing library, a wrong version, and an exit all mean that the job cannot start
        except (Exception, SystemExit) as error:
            broken[entry] = first_cause(error)
    return broken


def main(argv: list[str] | None = None) -> int:
    """Print the verdict for the environment of this interpreter; the status is 1 on a failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=sorted(ENTRY_POINTS))
    entries = ENTRY_POINTS[parser.parse_args(argv).environment]
    problems = [
        f"{entry} does not load: {cause}" for entry, cause in broken_entries(entries).items()
    ]
    tracked = "mlflow" in entries
    if tracked and not problems:
        try:
            # on the disk of the checkpoints, which also has to support the locks of a database
            check_tracking(Path(os.environ.get("CKPT_ROOT") or tempfile.gettempdir()))
        except Exception as error:
            problems.append(f"training runs cannot be recorded: {first_cause(error)}")
    for problem in problems:
        print(f"problem: {problem}", file=sys.stderr)
    if not problems:
        recorded = " and a training run is recorded" if tracked else ""
        print(f"ok: {len(entries)} entry points load{recorded}")
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
