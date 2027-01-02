"""Run one alignment stage (SFT, DPO, ORPO, or SimPO) with checkpoint resume."""

import importlib.util
import logging
import shutil
import socket
from collections.abc import Callable
from pathlib import Path
from typing import Any

from llmplatform.common.checkpoints import is_complete, latest_checkpoint, mark_complete
from llmplatform.common.hardware import detect_cuda_version, query_nvidia_smi
from llmplatform.common.io import read_jsonl
from llmplatform.common.tracking import start_tracking
from llmplatform.contracts.answers import CHAT_OPTIONS
from llmplatform.contracts.plain_check import saved_check
from llmplatform.contracts.probe import ProbeCallback
from llmplatform.contracts.reward import make_reward
from llmplatform.distill.accounting import LEDGER_FILENAME, GpuLedger, LedgerCallback
from llmplatform.train.callbacks import StepMetricsCallback, StepProfileCallback
from llmplatform.train.config import (
    PREFERENCE_STAGES,
    GrpoSection,
    StagePaths,
    TrainConfig,
    require_start_model,
)
from llmplatform.train.micro_batch import recorded_config
from llmplatform.train.qlora import build_lora_config, load_base_model, load_tokenizer

logger = logging.getLogger(__name__)

# ============= Constants =============

ADAPTER_DIRNAME = "adapter"
COLUMNS_BY_FORMAT = {
    "messages": ["messages"],
    "answers": ["messages"],
    "completion": ["prompt", "completion"],
}
# SFT formats of the contract stages, which end in an answer that code has to read
ANSWER_FORMATS = ("answers", "completion")
COLUMNS_BY_STAGE = {
    "dpo": ["prompt", "chosen", "rejected"],
    "orpo": ["prompt", "chosen", "rejected"],
    "simpo": ["prompt", "chosen", "rejected"],
    "grpo": ["prompt", "window", "marked"],
}
# what the plain check needs to know about a prompt
CHECK_COLUMNS = ["id", "clause"]


# ============= Arguments =============


def build_common_args(
    config: TrainConfig, output_dir: Path, o_cpu: bool = False, o_report: bool = True
) -> dict[str, Any]:
    """
    Return the Trainer arguments shared by every stage.

    Parameters
    ----------
    config : TrainConfig
        Stage configuration.
    output_dir : Path
        Trainer output directory.
    o_cpu : bool
        Disable bf16 and GPU use, for smoke tests on a CPU.
    o_report : bool
        Report to MLflow when the config enables tracking.
    """
    optim = config.optim
    checkpointing = config.checkpointing
    use_mlflow = o_report and config.tracking.enabled
    return {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": optim.per_device_train_batch_size,
        "gradient_accumulation_steps": optim.gradient_accumulation_steps,
        "learning_rate": optim.learning_rate,
        "lr_scheduler_type": optim.lr_scheduler_type,
        "warmup_steps": optim.warmup_ratio,
        "num_train_epochs": optim.num_train_epochs,
        "max_steps": optim.max_steps,
        "weight_decay": optim.weight_decay,
        "max_grad_norm": optim.max_grad_norm,
        "bf16": not o_cpu,
        "use_cpu": o_cpu,
        "gradient_checkpointing": optim.gradient_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "save_strategy": "steps",
        "save_steps": checkpointing.save_steps,
        "save_total_limit": checkpointing.save_total_limit,
        "logging_steps": checkpointing.logging_steps,
        "seed": config.seed,
        "report_to": ["mlflow"] if use_mlflow else [],
        "run_name": output_dir.name,
        "include_num_input_tokens_seen": "all",
    }


def build_stage_args(
    config: TrainConfig, output_dir: Path, o_cpu: bool = False, o_report: bool = True
) -> dict[str, Any]:
    """Return the full argument dict for the stage's TRL config class."""
    args = build_common_args(config, output_dir, o_cpu, o_report)
    stage = config.stage
    if stage != "grpo":
        args["max_length"] = config.lengths.max_length
    if stage == "sft":
        args["packing"] = False
        args["assistant_only_loss"] = config.data.format == "answers"
    elif stage == "dpo":
        args["beta"] = config.objective.beta
        args["loss_type"] = ["sigmoid"]
    elif stage == "orpo":
        args["beta"] = config.objective.beta
    elif stage == "simpo":
        args["beta"] = config.objective.beta
        args["loss_type"] = "simpo"
        args["cpo_alpha"] = 0.0
        args["simpo_gamma"] = config.objective.simpo_gamma
    elif config.grpo is not None:
        args.update(grpo_args(config.grpo, o_cpu))
        # the trainer counts prompt and completion tokens itself
        del args["include_num_input_tokens_seen"]
    return args


def grpo_args(section: GrpoSection, o_cpu: bool = False) -> dict[str, Any]:
    """
    Return the GRPO arguments.

    Rewards are not rescaled. The default divides each prompt's rewards by their own spread, which
    would cancel the weight that present clauses carry in the reward.
    """
    use_vllm = section.use_vllm
    if use_vllm == "auto":
        use_vllm = not o_cpu and importlib.util.find_spec("vllm") is not None
    args: dict[str, Any] = {
        "num_generations": section.num_generations,
        "max_completion_length": section.max_completion_length,
        "temperature": section.temperature,
        "repetition_penalty": 1.0,
        "scale_rewards": "none",
        "chat_template_kwargs": CHAT_OPTIONS,
        "use_vllm": use_vllm,
    }
    if use_vllm:
        args["vllm_mode"] = "colocate"
        args["vllm_gpu_memory_utilization"] = section.vllm_gpu_memory_utilization
    return args


def tracking_tags(stage: str) -> dict[str, str]:
    """Return node, GPU, driver, and CUDA tags stored on the MLflow run."""
    gpu_list = query_nvidia_smi()
    return {
        "stage": stage,
        "node": socket.gethostname(),
        "gpu_model": gpu_list[0]["name"] if gpu_list else "none",
        "gpu_count": str(len(gpu_list)),
        "driver": gpu_list[0]["driver"] if gpu_list else "none",
        "cuda": detect_cuda_version() or "none",
    }


# ============= Data =============


def trains_answers(config: TrainConfig) -> bool:
    """Return whether a stage is an SFT on the answers about contracts."""
    return config.stage == "sft" and config.data.format in ANSWER_FORMATS


def load_stage_dataset(config: TrainConfig, data_path: Path) -> Any:
    """Load the prepared JSON Lines file as a ``datasets.Dataset`` with the stage columns only."""
    from datasets import Dataset

    rows = read_jsonl(data_path)
    if config.data.max_rows is not None:
        rows = rows[: config.data.max_rows]
    if config.stage == "sft":
        columns = COLUMNS_BY_FORMAT[config.data.format]
    else:
        columns = COLUMNS_BY_STAGE[config.stage]
    if config.grpo is not None and config.grpo.penalty:
        columns = [*columns, *CHECK_COLUMNS]
    options = {"chat_template_kwargs": CHAT_OPTIONS} if trains_answers(config) else {}
    return Dataset.from_list([{name: row[name] for name in columns} | options for row in rows])


def require_whole_answers(prepared: Any, rows: int, max_length: int) -> None:
    """
    Raise ``ValueError`` when the trainer cut an example, which would take the end of its answer.

    The data job limits examples with the tokenizer of the small model, and another tokenizer can
    need more tokens for the same text. The trainer drops an example whose answer is cut off whole.

    Parameters
    ----------
    prepared : datasets.Dataset
        The examples as the trainer has tokenized them.
    rows : int
        How many examples it was given.
    max_length : int
        Tokens to which it cuts an example.
    """
    cut = rows - len(prepared)
    cut += sum(len(tokens) >= max_length for tokens in prepared["input_ids"])
    if cut:
        raise ValueError(
            f"{cut} examples have {max_length} tokens or more with the tokenizer of this model, "
            "so their answers would be cut; raise lengths.max_length"
        )


# ============= Reward =============


def build_reward(section: GrpoSection, data: Path) -> Callable[..., list[float]]:
    """Return the reward of a GRPO run, with the plain check when it has a penalty."""
    check = saved_check(data / "source").flags if section.penalty else None
    return make_reward(
        section.present_weight, section.num_generations, section.reward, section.penalty, check
    )


# ============= Run =============


def copy_adapter(checkpoint: Path, adapter_dir: Path) -> None:
    """Copy the adapter files of a checkpoint to the stage's adapter directory."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(checkpoint / name, adapter_dir / name)


def trainer_classes(stage: str) -> tuple[Any, Any]:
    """Return the ``(config_class, trainer_class)`` pair for a stage."""
    if stage == "sft":
        from trl import SFTConfig, SFTTrainer

        return SFTConfig, SFTTrainer
    if stage == "dpo":
        from trl import DPOConfig, DPOTrainer

        return DPOConfig, DPOTrainer
    if stage == "orpo":
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer

        return ORPOConfig, ORPOTrainer
    if stage == "grpo":
        from trl import GRPOConfig, GRPOTrainer

        return GRPOConfig, GRPOTrainer
    from trl.experimental.cpo import CPOConfig, CPOTrainer

    return CPOConfig, CPOTrainer


def run_stage(
    config: TrainConfig, paths: StagePaths, o_cpu: bool = False, o_resume: bool = True
) -> Path:
    """
    Train one stage, resuming from the latest checkpoint, and save the LoRA adapter.

    Parameters
    ----------
    config : TrainConfig
        Stage configuration.
    paths : StagePaths
        Resolved model, dataset, and output locations.
    o_cpu : bool
        Run on the CPU in float32 without quantization.
    o_resume : bool
        Resume from the newest checkpoint in the output directory when one exists.

    Returns
    -------
    adapter_dir : Path
        Directory holding the trained adapter.
    """
    adapter_dir = paths.output_dir / ADAPTER_DIRNAME
    if is_complete(paths.output_dir):
        logger.info("stage already complete", extra={"output_dir": str(paths.output_dir)})
        return adapter_dir
    require_start_model(paths)
    if config.grpo is not None:
        config = recorded_config(config, paths)
    start = {"path": paths.model_source, "revision": paths.model_revision}
    logger.info("starting model", extra=start)
    if config.tracking.enabled:
        start_tracking(paths.output_dir, config.tracking.experiment, tracking_tags(config.stage))

    tokenizer = load_tokenizer(paths.model_source, paths.model_revision)
    model = load_base_model(config, paths.model_source, paths.model_revision, o_cpu)
    dataset = load_stage_dataset(config, paths.data_path)
    config_class, trainer_class = trainer_classes(config.stage)
    args = config_class(**build_stage_args(config, paths.output_dir, o_cpu))
    ledger = GpuLedger(paths.output_dir / LEDGER_FILENAME)
    callbacks: list[Any] = [StepMetricsCallback(paths.output_dir), LedgerCallback(ledger)]
    extra: dict[str, Any] = {}
    probe = profile = None
    if config.grpo is not None:
        probe = ProbeCallback(
            read_jsonl(paths.data_path.with_name(config.grpo.probe.file)),
            tokenizer,
            paths.output_dir,
            config.grpo.probe,
            config.grpo.max_completion_length,
        )
        # a resumed job of a refused run stops here, before it loads the generation engine
        probe.require_start()
        # the profile ends a step before the probe starts
        profile = StepProfileCallback(paths.output_dir)
        callbacks += [profile, probe]
        extra["reward_funcs"] = [build_reward(config.grpo, paths.data_path.parent)]
    trainer = trainer_class(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=build_lora_config(config),
        callbacks=callbacks,
        **extra,
    )
    if paths.model_copy:
        # every checkpoint saves this name, and later steps follow it to the adapter below
        for adapter in trainer.model.peft_config.values():
            adapter.base_model_name_or_path = paths.model_path
    if trains_answers(config):
        require_whole_answers(trainer.train_dataset, len(dataset), config.lengths.max_length)
    if probe is not None and profile is not None:
        if args.use_vllm:
            probe.use_engine(trainer)
        profile.attach(trainer)
    resume = latest_checkpoint(paths.output_dir) if o_resume else None
    if resume is not None:
        logger.info("resuming", extra={"checkpoint": str(resume)})
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    kept = probe.checkpoint_to_keep() if probe is not None else None
    if kept is None:
        trainer.save_model(str(adapter_dir))
    elif args.process_index == 0:
        logger.warning(
            "the last check was worse; keeping an earlier step", extra={"from": str(kept)}
        )
        copy_adapter(kept, adapter_dir)
    tokenizer.save_pretrained(str(adapter_dir))
    mark_complete(paths.output_dir)
    return adapter_dir


def is_preference_stage(stage: str) -> bool:
    """Return whether the stage trains on preference pairs."""
    return stage in PREFERENCE_STAGES
