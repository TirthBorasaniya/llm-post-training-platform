"""GRPO reward for clause extraction."""

from collections.abc import Callable, Sequence
from typing import Any

from llmplatform.contracts.answers import locate_all, parse_answer
from llmplatform.contracts.source import Span
from llmplatform.contracts.windows import merge_spans

# ============= Overlap =============


def character_f1(predicted: Sequence[Span], marked: Sequence[Span]) -> float:
    """Return F1 over the characters covered by two lists of spans."""
    first, second = merge_spans(predicted), merge_spans(marked)
    total = sum(end - start for start, end in [*first, *second])
    if total == 0:
        return 0.0
    shared = sum(
        max(0, min(end, other_end) - max(start, other_start))
        for start, end in first
        for other_start, other_end in second
    )
    return 2.0 * shared / total


# ============= Reward =============


def answer_reward(
    answer: str, window_text: str, marked: Sequence[Span], present_weight: float
) -> float:
    """
    Score one answer.

    Without a marked clause, ``[]`` earns 1 and anything else 0. With one, the reward is the
    character F1 times ``present_weight``. Malformed answers and quotes that are not in the window
    earn 0 in both cases.
    """
    quotes = parse_answer(answer)
    if quotes is None:
        return 0.0
    if not marked:
        return 0.0 if quotes else 1.0
    spans = locate_all(quotes, window_text)
    if not spans:
        return 0.0
    return present_weight * character_f1(spans, marked)


def _message_text(completion: Any) -> str:
    """Return the text of a completion, which is a message list for conversational prompts."""
    return completion if isinstance(completion, str) else str(completion[-1]["content"])


def _share(flags: Sequence[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def make_reward(present_weight: float, num_generations: int) -> Callable[..., list[float]]:
    """
    Return the reward function passed to the trainer.

    It also logs, for present and absent windows apart, the mean reward, the share answered
    ``[]``, and the share of prompts whose samples all scored the same. Such prompts give no
    gradient, so a rising share is the first sign of collapse.
    """

    def extraction_reward(
        completions: Sequence[Any],
        window: Sequence[str],
        marked: Sequence[Sequence[Sequence[int]]],
        log_metric: Callable[[str, float], None] | None = None,
        **_: Any,
    ) -> list[float]:
        texts = [_message_text(completion) for completion in completions]
        spans = [[(int(start), int(end)) for start, end in item] for item in marked]
        rewards = [
            answer_reward(text, source, target, present_weight)
            for text, source, target in zip(texts, window, spans, strict=True)
        ]
        if log_metric is not None:
            for name, wanted in (("present", True), ("absent", False)):
                rows = [i for i, target in enumerate(spans) if bool(target) is wanted]
                if not rows:
                    continue
                log_metric(f"extraction/{name}_reward", sum(rewards[i] for i in rows) / len(rows))
                empty = _share([parse_answer(texts[i]) == [] for i in rows])
                log_metric(f"extraction/{name}_answered_none", empty or 0.0)
                starts = [i for i in rows if i % num_generations == 0]
                same = _share([len(set(rewards[i : i + num_generations])) == 1 for i in starts])
                log_metric(f"extraction/{name}_equal_rewards", same or 0.0)
        return rewards

    return extraction_reward


def break_even_probability(present_weight: float, expected_overlap: float) -> float:
    """
    Return how sure a model must be that a clause is present before quoting it pays.

    ``[]`` earns ``1 - p`` and a quote earns ``p * present_weight * expected_overlap``.
    """
    return 1.0 / (1.0 + present_weight * expected_overlap)
