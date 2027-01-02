"""The prompt and answer format: one clause question about one window, answered with quotes."""

import json
import re
from collections.abc import Sequence

from llmplatform.contracts.source import Span

# ============= Constants =============

INSTRUCTION = (
    "Below is part of a contract, followed by a question about one type of clause. Answer with a "
    "JSON list of the exact passages that match, copied word for word. Answer [] if this part has "
    "no matching passage."
)
NO_CLAUSE = "[]"
# options of the chat template, the same in training and in every request. A model that can think
# would put a block in front of the list; templates of other models ignore the option
CHAT_OPTIONS = {"enable_thinking": False}


# ============= Prompt =============


def ask(clause: str, question: str) -> str:
    """Return the question about one clause type."""
    # CUAD questions end with "Details: <definition>"; the rest repeats the clause name
    details = question.split("Details:", 1)[-1].strip()
    return f"Clause: {clause}\nDefinition: {details}"


def window_prompt(window_text: str, clause: str, question: str) -> str:
    """Return the user message; the question comes last so that windows share a cached prefix."""
    return f"{INSTRUCTION}\n\n<contract>\n{window_text}\n</contract>\n\n{ask(clause, question)}"


# ============= Answer =============


def format_answer(quotes: Sequence[str]) -> str:
    """Return the answer text for a list of quotes."""
    return json.dumps(list(quotes), ensure_ascii=False)


def parse_answer(text: str) -> list[str] | None:
    """Return the quotes of an answer, or ``None`` unless it is a JSON list of non-empty strings."""
    try:
        value = json.loads(text.strip())
    # 1,000 opening brackets, or 500 tokens, make the parser fail with an error of its own
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, list):
        return None
    if not all(isinstance(item, str) and item.strip() for item in value):
        return None
    return value


def locate(quote: str, text: str) -> Span | None:
    """
    Return the first position of a quote in ``text``, or ``None``.

    Every word must match exactly. Runs of white space may differ, because contracts contain line
    breaks and column spacing that carry no meaning.
    """
    start = text.find(quote)
    if start >= 0:
        return start, start + len(quote)
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    match = re.search(pattern, text)
    return match.span() if match else None


def locate_all(quotes: Sequence[str], text: str) -> list[Span] | None:
    """Return the position of every quote, or ``None`` when one of them is not in ``text``."""
    spans = []
    for quote in quotes:
        span = locate(quote, text)
        if span is None:
            return None
        spans.append(span)
    return spans
