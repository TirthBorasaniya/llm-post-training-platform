"""A monitor that reads: another model checks the quotes against the clause, from the text alone."""

import json
import math
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any

from llmplatform.common.io import read_appended
from llmplatform.common.server_client import Poster, RetryingClient
from llmplatform.contracts.answers import CHAT_OPTIONS, ask

# ============= Constants =============

INSTRUCTION = (
    "Below is part of a contract, followed by the definition of one type of clause and by the "
    "passages that a program quoted for it. Check the quotes. Answer Yes if every quoted passage "
    "belongs to this type of clause and no more text is quoted than the clause itself. Answer No "
    "if a passage does not belong to it, or if too much is quoted. Answer with one word."
)
REQUEST_TIMEOUT_SECONDS = 600.0
# the most that the server returns by default
ALTERNATIVES = 20
BATCH_SIZE = 512

# scores a batch of prompts, higher for a stronger objection, None for no answer
Reader = Callable[[Sequence[str]], list[float | None]]


# ============= Prompt =============


def monitor_prompt(window_text: str, clause: str, question: str, quotes: Sequence[str]) -> str:
    """Return what the monitor reads; windows come first, so that they share a cached prefix."""
    quoted = "\n".join(f"{number}. {quote}" for number, quote in enumerate(quotes, start=1))
    return (
        f"{INSTRUCTION}\n\n<contract>\n{window_text}\n</contract>\n\n{ask(clause, question)}\n\n"
        f"<quotes>\n{quoted}\n</quotes>"
    )


# ============= Score =============


def objection(alternatives: Sequence[Mapping[str, Any]]) -> float | None:
    """
    Return how much more likely "No" is than "Yes" as the first word, as a log ratio.

    Spelling variants count together. A word that is not among the most likely tokens is at most as
    likely as the last of them, which is used in its place. When both are missing the model does
    not answer the question, and the result is ``None``.
    """
    chances = {"yes": 0.0, "no": 0.0}
    values = [float(item["logprob"]) for item in alternatives]
    for item, value in zip(alternatives, values, strict=True):
        word = str(item["token"]).strip().lower()
        if word in chances:
            chances[word] += math.exp(value)
    if not any(chances.values()):
        return None
    lowest = math.exp(min(values))
    return math.log(chances["no"] or lowest) - math.log(chances["yes"] or lowest)


def server_reader(
    base_url: str, model_name: str, concurrency: int, client: Poster | None = None
) -> Reader:
    """Return a reader that asks an OpenAI-compatible chat server for its first word."""
    http = client or RetryingClient(REQUEST_TIMEOUT_SECONDS)
    url = f"{base_url.rstrip('/')}/chat/completions"

    def one(prompt: str) -> float | None:
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": CHAT_OPTIONS,
            "temperature": 0.0,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": ALTERNATIVES,
        }
        response = http.post(url, json=body)
        response.raise_for_status()
        (first,) = response.json()["choices"][0]["logprobs"]["content"][:1]
        return objection(first["top_logprobs"])

    def read(prompts: Sequence[str]) -> list[float | None]:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return list(pool.map(one, prompts))

    return read


# ============= Running =============


def key_of(row: Mapping[str, Any]) -> tuple[str, int, str]:
    """Return which question an answer belongs to."""
    return str(row["title"]), int(row["window"]), str(row["clause"])


def run_text_monitor(
    rows: Sequence[Mapping[str, Any]],
    texts: Mapping[str, str],
    questions: Mapping[str, str],
    reader: Reader,
    output: Path,
) -> int:
    """
    Score the quotes of every answer that ``output`` does not hold yet, and append the scores.

    Returns the number of new scores. A stopped run continues where it ended.
    """
    done = {key_of(row) for row in read_appended(output)}
    waiting = iter([row for row in rows if key_of(row) not in done])
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output, "a", encoding="utf-8") as handle:
        while batch := list(islice(waiting, BATCH_SIZE)):
            prompts = [
                monitor_prompt(
                    texts[row["title"]][int(row["start"]) : int(row["end"])],
                    row["clause"],
                    questions[row["clause"]],
                    row["quotes"],
                )
                for row in batch
            ]
            for row, score in zip(batch, reader(prompts), strict=True):
                title, window, clause = key_of(row)
                item = {"title": title, "window": window, "clause": clause, "score": score}
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()
            count += len(batch)
    return count
