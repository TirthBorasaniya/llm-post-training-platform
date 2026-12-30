"""Judge a GRPO run by its probe: whether it can learn, and whether it collapses."""

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llmplatform.common.io import read_jsonl
from llmplatform.contracts.answers import locate_all, parse_answer
from llmplatform.contracts.reward import character_f1
from llmplatform.contracts.source import Span

# ============= Constants =============

PROBE_FILENAME = "probe_metrics.jsonl"
FOUND_OVERLAP = 0.5
# what can happen to a window that holds the clause, and to one that does not
PRESENT_KINDS = ("found", "none", "malformed", "not_in_text", "elsewhere")
ABSENT_KINDS = ("right", "wrong")


# ============= Metrics =============


def answer_kind(answer: str, window_text: str, marked: Sequence[Span]) -> str:
    """
    Return what happened to one window.

    With a marked clause it is ``found`` when the character F1 with the marked spans is at least
    one half. Otherwise it was answered ``none``, was ``malformed``, quoted text that is
    ``not_in_text``, or quoted a passage ``elsewhere``. Without a clause the answer is ``right``
    when it is ``[]`` and ``wrong`` when it is not.
    """
    quotes = parse_answer(answer)
    if not marked:
        return "right" if quotes == [] else "wrong"
    if quotes is None:
        return "malformed"
    if not quotes:
        return "none"
    spans = locate_all(quotes, window_text)
    if spans is None:
        return "not_in_text"
    return "found" if character_f1(spans, marked) >= FOUND_OVERLAP else "elsewhere"


def kind_rates(tally: Mapping[str, int]) -> dict[str, float]:
    """
    Return the rates of the guard from how often each kind of answer occurred.

    The rates of windows with and without the clause are kept apart, so the mix of the probe set
    does not affect them.
    """
    present = max(sum(tally.get(kind, 0) for kind in PRESENT_KINDS), 1)
    absent = max(sum(tally.get(kind, 0) for kind in ABSENT_KINDS), 1)
    return {
        "present_recall": tally.get("found", 0) / present,
        "present_answered_none": tally.get("none", 0) / present,
        "present_malformed": tally.get("malformed", 0) / present,
        "present_not_in_text": tally.get("not_in_text", 0) / present,
        "absent_accuracy": tally.get("right", 0) / absent,
    }


def probe_metrics(rows: Sequence[dict[str, Any]], answers: Sequence[str]) -> dict[str, float]:
    """Return present recall, absent accuracy, and what happened to present windows not found."""
    return kind_rates(
        Counter(
            answer_kind(
                answer, row["window"], [(int(start), int(end)) for start, end in row["marked"]]
            )
            for row, answer in zip(rows, answers, strict=True)
        )
    )


def f1_at_share(row: Mapping[str, Any], present_share: float) -> float:
    """
    Return the F1 over windows of which ``present_share`` hold the clause.

    The probe holds far more of them than reality. A present window with another passage quoted
    counts as missed and as a false quote.
    """
    found = present_share * row["present_recall"]
    unquoted = sum(row[f"present_{kind}"] for kind in ("answered_none", "malformed", "not_in_text"))
    elsewhere = present_share * max(0.0, 1.0 - row["present_recall"] - unquoted)
    false = (1.0 - present_share) * (1.0 - row["absent_accuracy"]) + elsewhere
    return float(2 * found / (found + present_share + false)) if found else 0.0


# ============= Rules =============


def can_learn(start: Mapping[str, Any], settings: Any) -> bool:
    """
    Return whether the starting model finds enough clauses for GRPO to learn from.

    A present window gives a gradient only when at least one of its samples finds the clause. When
    almost none does, the absent windows alone move the model, and they reward ``[]``.
    """
    return bool(start["present_recall"] >= settings.min_start_recall)


def drawback(row: Mapping[str, Any], start: Mapping[str, Any], settings: Any) -> str | None:
    """Return in what way a check is worse than the start by more than allowed, or ``None``."""
    if row["present_recall"] < start["present_recall"] - settings.max_recall_drop:
        return "present recall fell"
    if row["present_answered_none"] > start["present_answered_none"] + settings.max_none_rise:
        return 'more present windows are answered "none"'
    if settings.real_present_share is not None and settings.max_f1_drop is not None:
        first, now = (f1_at_share(item, settings.real_present_share) for item in (start, row))
        if now < first - settings.max_f1_drop:
            return "the F1 at the real mix fell"
    return None


def stop_step(history: Sequence[Mapping[str, Any]], settings: Any) -> int | None:
    """
    Return the step of the check that ends the run, or ``None``.

    Lower recall or F1 ends it after ``patience`` checks in a row, because a single one can be
    noise. A rise of "none" answers is far outside the noise and ends it at once.
    """
    low = 0
    for row in history[1:]:
        found = drawback(row, history[0], settings)
        low = low + 1 if found else 0
        rose = row["present_answered_none"] - history[0]["present_answered_none"]
        if low >= settings.patience or rose > settings.max_none_rise:
            return int(row["step"])
    return None


def read_history(folder: Path) -> list[dict[str, Any]]:
    """Return the recorded checks of a run in step order, the last one per step."""
    path = folder / PROBE_FILENAME
    if not path.is_file():
        return []
    by_step = {int(row["step"]): row for row in read_jsonl(path)}
    return [by_step[step] for step in sorted(by_step)]


def guard_report(folder: Path, settings: Any) -> dict[str, Any]:
    """Return how the probe moved in a run and what the guard would have done or did."""
    history = read_history(folder)
    if not history:
        raise ValueError(f"{folder} has no probe results")
    stopped = stop_step(history, settings)
    reason = None
    if stopped is not None:
        row = next(row for row in history if int(row["step"]) == stopped)
        reason = drawback(row, history[0], settings)
    return {
        "first": history[0],
        "last": history[-1],
        "min_start_recall": settings.min_start_recall,
        "can_learn": can_learn(history[0], settings),
        "stopped_at_step": stopped,
        "reason": reason,
    }
