"""Watch extraction quality on fixed validation windows and guard GRPO against a collapse."""

import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from llmplatform.common.checkpoints import STATE_FILENAME
from llmplatform.contracts.guard import (
    PROBE_FILENAME,
    can_learn,
    drawback,
    f1_at_share,
    probe_metrics,
    read_history,
    stop_step,
)
from llmplatform.contracts.predict import chat_texts, generate_greedy

logger = logging.getLogger(__name__)

# ============= Engine =============


def engine_answerer(
    trainer: Any, prompts: Sequence[str], max_new_tokens: int
) -> Callable[[], list[str]]:
    """
    Return a function that answers fixed prompts greedily with the trainer's vLLM.

    The trainer sends its weights to vLLM only before it samples, so the copy there is one step
    behind after an optimizer step. The function sends them first and tells the trainer, which
    then does not send the same weights again.
    """
    from vllm import SamplingParams

    tokenizer = trainer.processing_class
    inputs = [
        {"prompt_token_ids": tokenizer(text, add_special_tokens=False)["input_ids"]}
        for text in chat_texts(tokenizer, prompts)
    ]
    sampling = SamplingParams(temperature=0.0, repetition_penalty=1.0, max_tokens=max_new_tokens)

    def answer() -> list[str]:
        engine, step = trainer.vllm_generation, trainer.state.global_step
        if trainer._last_loaded_step != step:
            engine.sync_weights()
            trainer._last_loaded_step = step
        outputs = engine.llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
        return [str(output.outputs[0].text) for output in outputs]

    return answer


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
        self.prompts = [str(row["prompt"][0]["content"]) for row in self.rows]
        self._engine: Callable[[], list[str]] | None = None

    def use_engine(self, trainer: Any) -> None:
        """Answer through the vLLM of ``trainer`` instead of Transformers, which is far slower."""
        self._engine = engine_answerer(trainer, self.prompts, self.max_new_tokens)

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

    def _generate(self, model: Any, prompts: Sequence[str]) -> list[str]:
        """Answer with Transformers and the training model itself."""
        was_training = model.training
        model.eval()
        answers: list[str] = []
        for start in range(0, len(prompts), self.settings.batch_size):
            batch = prompts[start : start + self.settings.batch_size]
            answers += generate_greedy(model, self.tokenizer, batch, self.max_new_tokens)
        model.train(was_training)
        return answers

    def _compare(self, model: Any, answers: Sequence[str]) -> dict[str, Any]:
        """
        Answer the first windows with the training model too and compare.

        Different answers mean that vLLM does not have the trained weights. Some differ in any
        case: its copy holds the adapter merged into 16-bit weights, and its kernels round
        differently.
        """
        count = min(self.settings.compare_windows, len(self.rows))
        rows, direct = self.rows[:count], self._generate(model, self.prompts[:count])
        same = sum(ours == theirs for ours, theirs in zip(direct, answers, strict=False))
        return {
            "windows": count,
            "same_answers": same / count,
            "engine": probe_metrics(rows, answers[:count]),
            "trainer": probe_metrics(rows, direct),
        }

    def _check(self, model: Any, step: int, o_last: bool = False) -> None:
        started = time.perf_counter()
        answers = self._engine() if self._engine else self._generate(model, self.prompts)
        row: dict[str, Any] = {"step": step, **probe_metrics(self.rows, answers)}
        if self.settings.real_present_share is not None:
            row["f1_at_real_mix"] = f1_at_share(row, self.settings.real_present_share)
        row["seconds"] = time.perf_counter() - started
        row["generator"] = "vllm" if self._engine else "transformers"
        if self._engine and o_last and self.settings.compare_windows:
            row["comparison"] = self._compare(model, answers)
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
        last = state.global_step >= state.max_steps
        if args.process_index == 0 and (due or last):
            self._check(kwargs["model"], state.global_step, last)
        if self.has_collapsed():
            history = self.history()
            logger.warning("stopping: %s", drawback(history[-1], history[0], self.settings))
            control.should_save = True
            control.should_training_stop = True
