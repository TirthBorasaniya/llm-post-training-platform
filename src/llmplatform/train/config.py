"""Typed training configuration shared by SFT, DPO, ORPO, and SimPO."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.models import ModelsConfig, resolve_model, revision_of
from llmplatform.contracts.adapters import MERGED_DIRNAME
from llmplatform.train.merge import MERGED_MARKER

# ============= Constants =============

STAGES = ("sft", "dpo", "orpo", "simpo")
PREFERENCE_STAGES = ("dpo", "orpo", "simpo")
# a starting model that is not in the registry: the merged model of a run, by its directory
RUN_PREFIX = "run:"


# ============= Models =============


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSection(_Section):
    """
    Model the stage starts from.

    A name of the registry, or ``run:DIRECTORY`` for the merged model of another training run,
    with the directory below the checkpoint root.
    """

    init: str


class DataSection(_Section):
    """
    Prepared dataset file under the data root and its format.

    ``messages`` trains on whole dialogues, ``answers`` on the assistant turns of a dialogue, and
    ``completion`` on the completion of a prompt.
    """

    file: str
    max_rows: int | None = None
    format: Literal["messages", "answers", "completion"] = "messages"


class LoraSection(_Section):
    """LoRA adapter settings."""

    r: int
    alpha: int
    dropout: float
    target_modules: str | list[str]


class QuantizationSection(_Section):
    """4-bit base model settings."""

    enabled: bool
    quant_type: str = "nf4"
    double_quant: bool = True
    compute_dtype: str = "bfloat16"


class OptimSection(_Section):
    """Optimizer, schedule, and batch settings."""

    learning_rate: float
    lr_scheduler_type: str
    warmup_ratio: float
    num_train_epochs: float
    max_steps: int
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    weight_decay: float
    max_grad_norm: float
    gradient_checkpointing: bool


class LengthSection(_Section):
    """Sequence length limits in tokens."""

    max_length: int


class ObjectiveSection(_Section):
    """Objective-specific values; unused ones are ignored by a stage."""

    beta: float
    simpo_gamma: float


class ProbeSection(_Section):
    """Fixed validation windows checked during GRPO, and when they refuse or end the run."""

    file: str
    every_steps: int
    min_start_recall: float
    max_recall_drop: float
    patience: int
    max_none_rise: float
    # share of windows that hold the clause in reality, and how far the F1 at this share may fall
    real_present_share: float | None = None
    max_f1_drop: float | None = None
    # off only for runs that measure speed: the checks are recorded and nothing is stopped
    enforce: bool
    # with vLLM, windows that the training model answers too at the last check, for comparison
    compare_windows: int
    batch_size: int


class GrpoSection(_Section):
    """Sampling, reward, and generation settings of GRPO."""

    num_generations: int
    max_completion_length: int
    temperature: float
    present_weight: float
    # containment is flawed on purpose: it never charges for quoting too much (D-062)
    reward: Literal["overlap", "containment"] = "overlap"
    # taken off when the plain check says that an answer quotes too much (D-066)
    penalty: float = Field(default=0.0, ge=0.0)
    # auto uses vLLM in the training process when the package is importable
    use_vllm: bool | Literal["auto"]
    vllm_gpu_memory_utilization: float
    probe: ProbeSection


class CheckpointSection(_Section):
    """Checkpoint and logging cadence."""

    save_steps: int
    save_total_limit: int
    logging_steps: int


class TrackingSection(_Section):
    """Experiment tracking."""

    enabled: bool
    experiment: str


class OutputSection(_Section):
    """Output directory relative to the checkpoint root."""

    subdir: str


class TrainConfig(ConfigModel):
    """Contents of ``configs/train/<stage>.yaml``."""

    stage: Literal["sft", "dpo", "orpo", "simpo", "grpo"]
    seed: int
    model: ModelSection
    data: DataSection
    lora: LoraSection
    quantization: QuantizationSection
    optim: OptimSection
    lengths: LengthSection
    objective: ObjectiveSection
    checkpointing: CheckpointSection
    tracking: TrackingSection
    output: OutputSection
    grpo: GrpoSection | None = None

    @model_validator(mode="after")
    def _check(self) -> "TrainConfig":
        if self.optim.max_steps == 0 or self.optim.max_steps < -1:
            raise ValueError("max_steps must be -1 or positive")
        if not 0.0 <= self.optim.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must lie in [0, 1)")
        if self.checkpointing.save_steps < 1:
            raise ValueError("save_steps must be positive")
        if (self.stage == "grpo") != (self.grpo is not None):
            raise ValueError("the grpo section is required for stage grpo and only there")
        if self.grpo is not None and self.grpo.probe.every_steps % self.checkpointing.save_steps:
            raise ValueError("probe.every_steps must be a multiple of save_steps")
        return self


@dataclass(frozen=True)
class StagePaths:
    """
    Resolved locations for one stage run.

    ``model_copy`` is a copy of the starting model on a faster disk. The run reads the copy, and its
    adapters name ``model_path``, because the copy can be gone when they are used.
    """

    model_path: str
    model_revision: str | None
    data_path: Path
    output_dir: Path
    model_copy: str | None = None

    @property
    def model_source(self) -> str:
        """Return where the starting model is read from."""
        return self.model_copy or self.model_path


# ============= Loading and resolution =============


def load_train_config(path: str | Path, override_list: list[str] | None = None) -> TrainConfig:
    """Load a training config and apply dotted overrides."""
    return load_config(path, TrainConfig, override_list)


def resolve_stage_paths(
    config: TrainConfig,
    models: ModelsConfig,
    ckpt_root: str | Path,
    data_root: str | Path,
    output_dir: str | Path | None = None,
    model_copy: str | None = None,
) -> StagePaths:
    """Resolve the starting model, dataset file, and output directory of a stage."""
    start = config.model.init
    if start.startswith(RUN_PREFIX):
        model_path = str(Path(ckpt_root) / start.removeprefix(RUN_PREFIX) / MERGED_DIRNAME)
        revision = None
    else:
        model_path = resolve_model(models, start, ckpt_root)
        revision = revision_of(models, start)
    return StagePaths(
        model_path=model_path,
        model_revision=revision,
        data_path=Path(data_root) / config.data.file,
        output_dir=Path(output_dir) if output_dir else Path(ckpt_root) / config.output.subdir,
        model_copy=model_copy,
    )


def require_start_model(paths: StagePaths) -> None:
    """
    Raise ``FileNotFoundError`` when a model of an earlier run is missing or not fully written.

    The library would look for a missing directory on the Hub and report something else.
    """
    if paths.model_revision is None and not (Path(paths.model_source) / MERGED_MARKER).is_file():
        raise FileNotFoundError(
            f"the starting model {paths.model_source} is missing or incomplete; "
            "finish the run that trains and merges it first"
        )
