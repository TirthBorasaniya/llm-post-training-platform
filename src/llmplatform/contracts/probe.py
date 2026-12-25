"""Watch extraction quality on fixed validation windows during GRPO and stop a collapse."""

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from llmplatform.common.checkpoints import STATE_FILENAME
from llmplatform.common.io import read_jsonl
from llmplatform.contracts.answers import locate_all, parse_answer
from llmplatform.contracts.predict import generate_greedy
from llmplatform.contracts.reward import character_f1

logger = logging.getLogger(__name__)

# ============= Constants =============

PROBE_FILENAME = "probe_metrics.jsonl"
FOUND_OVERLAP = 0.5


# ============= Metrics =============


def probe_metrics(rows: Sequence[dict[str, Any]], answers: Sequence[str]) -> dict[str, float]:
    """
    Return present recall, absent accuracy, and the share of present windows answered ``[]``.

    A present window counts as found when the character F1 with its marked spans is at least one
    half. The rates are kept apart, so the mix of the probe set does not affect them.
    """
    found = none = present = right = absent = 0
    for row, answer in zip(rows, answers, strict=True):
        quotes = parse_answer(answer)
        if row["marked"]:
            present += 1
            none += quotes == []
            spans = locate_all(quotes, row["window"]) if quotes else None
            marked = [(int(start), int(end)) for start, end in row["marked"]]
            found += bool(spans) and character_f1(spans or [], marked) >= FOUND_OVERLAP
        else:
            absent += 1
            right += quotes == []
    return {
        "present_recall": found / present if present else 0.0,
        "present_answered_none": none / present if present else 0.0,
        "absent_accuracy": right / absent if absent else 0.0,
    }


# ============= Callback =============


class ProbeCallback(TrainerCallback):
    """
    Measure the probe set before training and every few steps, and stop on a lasting drop.

    The run stops when present recall is more than ``max_recall_drop`` below its starting value in
    ``patience`` checks in a row. Rows are appended to a file, so a resumed run keeps its starting
    value and its history.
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

    # ----- history -----

    def history(self) -> list[dict[str, Any]]:
        """Return the recorded checks in step order, the last one per step."""
        if not self.path.is_file():
            return []
        by_step = {int(row["step"]): row for row in read_jsonl(self.path)}
        return [by_step[step] for step in sorted(by_step)]

    def is_low(self, row: dict[str, Any], history: Sequence[dict[str, Any]]) -> bool:
        """Return whether a check is below the starting recall by more than the allowed drop."""
        floor = history[0]["present_recall"] - self.settings.max_recall_drop
        return bool(row["present_recall"] < floor)

    def has_collapsed(self) -> bool:
        """Return whether the latest checks are all low."""
        history = self.history()
        recent = history[1:][-self.settings.patience :]
        return len(recent) >= self.settings.patience and all(
            self.is_low(row, history) for row in recent
        )

    def checkpoint_to_keep(self) -> Path | None:
        """
        Return the last good checkpoint when the run ended on a low check, else ``None``.

        Raises ``RuntimeError`` when no checkpoint was good. The starting model is then the better
        one and this stage has nothing to deliver.
        """
        history = self.history()
        if len(history) < 2 or not self.is_low(history[-1], history):
            return None
        for row in reversed(history[1:]):
            path = self.output_dir / f"checkpoint-{row['step']}"
            if not self.is_low(row, history) and (path / STATE_FILENAME).is_file():
                return path
        raise RuntimeError(
            "present recall fell below the starting model before any good checkpoint; "
            "use the starting model"
        )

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

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        due = state.global_step % self.settings.every_steps == 0
        if args.process_index == 0 and (due or state.global_step >= state.max_steps):
            self._check(kwargs["model"], state.global_step)
        if self.has_collapsed():
            logger.warning("stopping: present recall stayed below its starting value")
            control.should_save = True
            control.should_training_stop = True
