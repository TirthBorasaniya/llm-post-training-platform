"""Find the GRPO micro-batch that fits the GPU, and show that it gives the same update."""

import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llmplatform.common.hardware import BYTES_PER_GIB
from llmplatform.common.hashing import sha256_file, sha256_json
from llmplatform.common.io import read_json, write_json
from llmplatform.train.config import StagePaths, TrainConfig

logger = logging.getLogger(__name__)

# ============= Constants =============

RECORD_FILENAME = "micro_batch.json"
# share of the memory left by the generation engine that a training step may fill
MEMORY_SHARE = 0.8
# two moments of 32 bits per trained weight
OPTIMIZER_BYTES_PER_WEIGHT = 8
# gradients of two sizes may differ by this much, or by a few times what the order of the
# completions alone changes at one size. A loss that is averaged per micro-batch depends on the
# order too, by half of the gradient in the tests, so neither difference may be large
SMALLEST_TOLERANCE = 0.01
NOISE_FACTOR = 3.0
LARGEST_DIFFERENCE = 0.1


# ============= Choice =============


def completions_per_step(config: TrainConfig) -> int:
    """Return the completions of an optimizer step on one GPU, which never change."""
    optim = config.optim
    return optim.per_device_train_batch_size * optim.gradient_accumulation_steps


def with_micro_batch(config: TrainConfig, size: int) -> TrainConfig:
    """Return the config with another micro-batch and as many completions per optimizer step."""
    total = completions_per_step(config)
    if total % size:
        raise ValueError(f"{total} completions cannot be split into micro-batches of {size}")
    changes = {"per_device_train_batch_size": size, "gradient_accumulation_steps": total // size}
    return config.model_copy(update={"optim": config.optim.model_copy(update=changes)})


def candidate_sizes(config: TrainConfig) -> list[int]:
    """Return the configured micro-batch and its doublings that divide an optimizer step."""
    total, size = completions_per_step(config), config.optim.per_device_train_batch_size
    sizes = []
    while size <= total:
        if total % size == 0:
            sizes.append(size)
        size *= 2
    return sizes


def measure_peaks(
    sizes: Sequence[int], measure: Callable[[int], float], budget: float
) -> dict[int, float]:
    """
    Return the peak memory of rising sizes, up to the last one that fits ``budget``.

    Memory grows in proportion to the micro-batch, so after two sizes the next one is predicted
    and tried only when it should fit.
    """
    peaks: dict[int, float] = {}
    for size in sizes:
        if len(peaks) >= 2:
            (first, low), (second, high) = list(peaks.items())[-2:]
            predicted = high + (high - low) / (second - first) * (size - second)
            if predicted > budget:
                break
        peak = measure(size)
        if peak > budget:
            break
        peaks[size] = peak
    return peaks


# ============= Trial =============


class Trial:
    """
    Runs optimizer steps of the real trainer on made-up answers, without the optimizer.

    The answers replace the generation engine and the rewards depend on their length only. All
    else is the trainer's code: padding, splitting, loss, and backward pass. The prompts are the
    longest of the training file and one answer has the full length, so no real step needs more
    memory. The other answers have different lengths, which would show a loss that is averaged
    per micro-batch.
    """

    def __init__(self, config: TrainConfig, paths: StagePaths, o_cpu: bool = False) -> None:
        import torch

        from llmplatform.train.qlora import build_lora_config, load_base_model, load_tokenizer
        from llmplatform.train.stages import build_stage_args, load_stage_dataset, trainer_classes

        assert config.grpo is not None
        self.config, self.total = config, completions_per_step(config)
        direct = config.grpo.model_copy(update={"use_vllm": False})
        config_class, trainer_class = trainer_classes(config.stage)
        dataset = load_stage_dataset(config, paths.data_path)
        self.trainer = trainer_class(
            model=load_base_model(config, paths.model_path, paths.model_revision, o_cpu),
            args=config_class(
                **build_stage_args(
                    config.model_copy(update={"grpo": direct}), paths.output_dir, o_cpu, False
                )
            ),
            train_dataset=dataset,
            processing_class=load_tokenizer(paths.model_path, paths.model_revision),
            peft_config=build_lora_config(config),
            reward_funcs=[_length_reward],
        )
        self.model = self.trainer.accelerator.prepare_model(self.trainer.model)
        if config.optim.gradient_checkpointing:
            self.trainer.model.gradient_checkpointing_enable({"use_reentrant": False})
        generations = config.grpo.num_generations
        longest = sorted(dataset, key=lambda row: len(row["prompt"][-1]["content"]))
        prompts = longest[-(self.total // generations) :]
        self.rows = [row for row in prompts for _ in range(generations)]
        limit, random = (
            config.grpo.max_completion_length,
            torch.Generator().manual_seed(config.seed),
        )
        lengths = torch.randint(2, limit + 1, (self.total,), generator=random).tolist()
        lengths[0] = limit
        vocabulary = len(self.trainer.processing_class)
        self.answers = [
            torch.randint(0, vocabulary, (length,), generator=random).tolist() for length in lengths
        ]
        self.trainer._generate_single_turn = lambda *_, **__: (self.answers, None, None)

    def run(self, size: int, steps: int | None = None, seed: int = 0) -> float:
        """
        Compute the gradient of an optimizer step and return the seconds.

        ``steps`` limits the micro-batches. ``seed`` changes which completions share one.
        """
        import torch

        trainer, count = self.trainer, self.total // size
        trainer.args.per_device_train_batch_size = size
        trainer.args.gradient_accumulation_steps = count
        trainer.args.steps_per_generation = trainer.current_gradient_accumulation_steps = count
        trainer._step, trainer._buffered_inputs = 0, None
        self.model.train()
        self.model.zero_grad()
        torch.manual_seed(seed)
        started = _now()
        for _ in range(steps or count):
            trainer.training_step(self.model, self.rows, None)
        seconds = _now() - started
        trainer._metrics["train"].clear()
        return seconds

    def gradient(self, size: int, seed: int = 0) -> tuple[Any, float]:
        """Return the gradient of an optimizer step as one vector on the CPU, and the seconds."""
        import torch

        seconds = self.run(size, seed=seed)
        parts = [weight.grad for weight in self.model.parameters() if weight.grad is not None]
        return torch.cat([part.detach().float().cpu().flatten() for part in parts]), seconds

    def trained_weights(self) -> int:
        """Return the number of weights that the optimizer updates."""
        return sum(weight.numel() for weight in self.model.parameters() if weight.requires_grad)


def _length_reward(completions: Sequence[Any], **_: Any) -> list[float]:
    return [len(str(completion)) % 7 / 6 for completion in completions]


def _now() -> float:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def difference(first: Any, second: Any) -> float:
    """Return the length of the difference of two vectors relative to the first one."""
    return float((first - second).norm() / first.norm())


def compare(trial: Trial, small: int, large: int) -> dict[str, Any]:
    """
    Compute the same update with two micro-batches and return how far they differ.

    Rounding in 16 bits depends on which completions are computed together. ``order_difference``
    is that effect alone, from two orders at the small size.
    """
    reference, small_seconds = trial.gradient(small)
    other_order, _ = trial.gradient(small, seed=1)
    gradient, seconds = trial.gradient(large)
    order, size = difference(reference, other_order), difference(reference, gradient)
    return {
        "configured_seconds": small_seconds,
        "seconds": seconds,
        "order_difference": order,
        "size_difference": size,
        "same_update": max(order, size) <= LARGEST_DIFFERENCE
        and size <= max(SMALLEST_TOLERANCE, NOISE_FACTOR * order),
    }


# ============= Record =============


def record_key(config: TrainConfig, paths: StagePaths, gpu: str) -> dict[str, str]:
    """Return what the choice depends on: the GPU type, the settings, the model, and the prompts."""
    settings = [config.model_dump(mode="json"), paths.model_path, sha256_file(paths.data_path)]
    return {"gpu": gpu, "inputs_sha256": sha256_json(settings)}


def find_micro_batch(
    trial: Trial, key: dict[str, str], budget: float, measure: Callable[[int], float]
) -> dict[str, Any]:
    """Return the record of a trial: the memory of every size tried, the choice, and the proof."""
    sizes = candidate_sizes(trial.config)
    peaks = measure_peaks(sizes, measure, budget)
    if not peaks:
        raise RuntimeError(f"a micro-batch of {sizes[0]} needs more than {budget:.1f} GiB")
    chosen = max(peaks)
    record = {
        **key,
        "configured": sizes[0],
        "budget_gib": budget,
        "peak_gib": {str(size): peak for size, peak in peaks.items()},
    }
    if chosen != sizes[0]:
        record |= compare(trial, sizes[0], chosen)
        if not record["same_update"]:
            logger.warning("the larger micro-batch changes the update; keeping the configured one")
            chosen = sizes[0]
    return {**record, "micro_batch": chosen}


def find_on_this_gpu(config: TrainConfig, paths: StagePaths) -> dict[str, Any]:
    """Run the trial on the first GPU, unless this run has a record for the same GPU type."""
    import torch

    path = paths.output_dir / RECORD_FILENAME
    key = record_key(config, paths, torch.cuda.get_device_name(0))
    if path.is_file() and key.items() <= read_json(path).items():
        return dict(read_json(path))
    trial = Trial(config, paths)

    def measure(size: int) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            trial.run(size, steps=2)
        except torch.cuda.OutOfMemoryError:
            return float("inf")
        return float(torch.cuda.max_memory_allocated() / BYTES_PER_GIB)

    assert config.grpo is not None
    free = 1.0
    if config.grpo.use_vllm:
        free -= config.grpo.vllm_gpu_memory_utilization
    total = torch.cuda.get_device_properties(0).total_memory / BYTES_PER_GIB
    optimizer = trial.trained_weights() * OPTIMIZER_BYTES_PER_WEIGHT / BYTES_PER_GIB
    record = find_micro_batch(trial, key, MEMORY_SHARE * free * total - optimizer, measure)
    write_json(path, record)
    return record


def recorded_config(config: TrainConfig, paths: StagePaths) -> TrainConfig:
    """Return the config with the micro-batch found for this run on this GPU type, if any."""
    import torch

    path = paths.output_dir / RECORD_FILENAME
    if not path.is_file() or not torch.cuda.is_available():
        return config
    record, key = read_json(path), record_key(config, paths, torch.cuda.get_device_name(0))
    if not key.items() <= record.items():
        logger.warning("the micro-batch was found for another GPU or other settings; not used")
        return config
    logger.info("micro-batch", extra={"size": record["micro_batch"]})
    return with_micro_batch(config, int(record["micro_batch"]))


def read_record(folder: Path) -> dict[str, Any] | None:
    """Return the record of a run, or ``None`` when no trial finished."""
    path = folder / RECORD_FILENAME
    return dict(read_json(path)) if path.is_file() else None
