"""Watch extraction quality on fixed validation windows and guard GRPO against a collapse."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from llmplatform.common.checkpoints import STATE_FILENAME
from llmplatform.contracts.guard import (
    PROBE_FILENAME,
    can_learn,
    drawback,
    probe_metrics,
    read_history,
    stop_step,
)
from llmplatform.contracts.predict import generate_greedy

logger = logging.getLogger(__name__)

# ============= Callback =============


class ProbeCallback(TrainerCallback):
    """
    Measure the probe set before training and every few steps, and guard the run.

    The run does not start from a model that finds too few clauses, and it stops when recall falls
    or "none" answers rise. With ``enforce`` off the checks are only recorded, for runs that
    measure speed. Rows are appended to a file, so a resumed run keeps its starting value and its
    history.
    """

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        tokenizer: Any,
        output_dir: Path,
        settings: Any,
        max_new_tokens: int,
    ) -> None:
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.settings = settings
        self.max_new_tokens = max_new_tokens
        self.path = output_dir / PROBE_FILENAME

    # ----- rules -----

    def history(self) -> list[dict[str, Any]]:
        """Return the recorded checks in step order."""
        return read_history(self.output_dir)

    def require_start(self) -> None:
        """Raise ``RuntimeError`` when the recorded starting model finds too few clauses."""
        history = self.history()
        if self.settings.enforce and history and not can_learn(history[0], self.settings):
            raise RuntimeError(
                f"the starting model finds {history[0]['present_recall']:.1%} of the present "
                f"clauses and GRPO needs {self.settings.min_start_recall:.0%} to learn from them; "
                "start from a model with more SFT"
            )

    def has_collapsed(self) -> bool:
        """Return whether a check ended the run."""
        return bool(self.settings.enforce) and stop_step(self.history(), self.settings) is not None

    def checkpoint_to_keep(self) -> Path | None:
        """
        Return the last good checkpoint when the run ended on a worse check, else ``None``.

        Raises ``RuntimeError`` when no checkpoint was good. The starting model is then the better
        one and this stage has nothing to deliver.
        """
        history = self.history()
        if not self.settings.enforce or len(history) < 2:
            return None
        if drawback(history[-1], history[0], self.settings) is None:
            return None
        for row in reversed(history[1:]):
            path = self.output_dir / f"checkpoint-{row['step']}"
            good = drawback(row, history[0], self.settings) is None
            if good and (path / STATE_FILENAME).is_file():
                return path
        raise RuntimeError("every check was worse than the starting model; use the starting model")

    # ----- events -----

    def _check(self, model: Any, step: int) -> None:
        was_training = model.training
        model.eval()
        answers: list[str] = []
        size = self.settings.batch_size
        for start in range(0, len(self.rows), size):
            prompts = [row["prompt"][0]["content"] for row in self.rows[start : start + size]]
            answers += generate_greedy(model, self.tokenizer, prompts, self.max_new_tokens)
        model.train(was_training)
        row = {"step": step, **probe_metrics(self.rows, answers)}
        logger.info("probe", extra=row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if args.process_index == 0 and not self.history():
            self._check(kwargs["model"], state.global_step)
        self.require_start()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        due = state.global_step % self.settings.every_steps == 0
        if args.process_index == 0 and (due or state.global_step >= state.max_steps):
            self._check(kwargs["model"], state.global_step)
        if self.has_collapsed():
            history = self.history()
            logger.warning("stopping: %s", drawback(history[-1], history[0], self.settings))
            control.should_save = True
            control.should_training_stop = True
