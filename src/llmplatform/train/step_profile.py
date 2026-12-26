"""Split the time of every GRPO step into generation, scoring, training, and the rest."""

import functools
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from llmplatform.common.hardware import gpu_time
from llmplatform.common.io import read_jsonl

# ============= Constants =============

PROFILE_FILENAME = "step_profile.jsonl"
# methods of the trainer and the part of a step that their own time belongs to
TRAINER_PARTS = {
    "_prepare_inputs": "batching",
    "_generate_single_turn": "generation",
    "_calculate_rewards": "rewards",
    # what is left of a training step after the forward pass
    "training_step": "backward",
}


# ============= Clock =============


class PartClock:
    """Adds up the seconds of named parts; time inside an inner part counts only there."""

    def __init__(self, now: Callable[[], float] = gpu_time) -> None:
        self.now = now
        self.seconds: dict[str, float] = defaultdict(float)
        self._inner: list[float] = []

    @contextmanager
    def part(self, name: str) -> Iterator[None]:
        """Time a block as part ``name``."""
        started = self.now()
        self._inner.append(0.0)
        try:
            yield
        finally:
            elapsed = self.now() - started
            self.seconds[name] += elapsed - self._inner.pop()
            if self._inner:
                self._inner[-1] += elapsed

    def wrap(self, owner: Any, method: str, name: str | Callable[[], str]) -> None:
        """Time every call of a method; ``name`` can depend on the call."""
        original = getattr(owner, method)

        @functools.wraps(original)
        def timed(*args: Any, **kwargs: Any) -> Any:
            with self.part(name if isinstance(name, str) else name()):
                return original(*args, **kwargs)

        setattr(owner, method, timed)


def _pass_name() -> str:
    """Name a forward pass: it scores the samples when no gradient is computed."""
    import torch

    return "forward" if torch.is_grad_enabled() else "scoring"


def clock_trainer(trainer: Any) -> PartClock:
    """Return a clock that times the parts of the trainer's steps."""
    clock = PartClock()
    for method, name in TRAINER_PARTS.items():
        clock.wrap(trainer, method, name)
    clock.wrap(trainer, "_get_per_token_logps_and_entropies", _pass_name)
    if trainer.use_vllm:
        clock.wrap(trainer.vllm_generation, "sync_weights", "sending weights")
    return clock


# ============= Summary =============


def profile_summary(rows: Sequence[Mapping[str, Any]], discard: int) -> dict[str, float] | None:
    """Return the mean seconds of a step and of its parts after ``discard`` steps."""
    # a restarted run repeats steps, and the last row of a step counts
    by_step = {int(row["step"]): row for row in rows}
    measured = [row for step, row in by_step.items() if step > discard]
    if not measured:
        return None
    names = {name for row in measured for name in row["parts"]}
    means = {
        name: sum(row["parts"].get(name, 0.0) for row in measured) / len(measured) for name in names
    }
    step = sum(row["seconds"] for row in measured) / len(measured)
    return {"step": step, **means, "other": step - sum(means.values())}


def read_profile(folder: Path, discard: int) -> dict[str, float] | None:
    """Return the summary of a run, or ``None`` when it wrote no profile."""
    path = folder / PROFILE_FILENAME
    return profile_summary(read_jsonl(path), discard) if path.is_file() else None
