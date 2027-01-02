"""
Ask a hosted large model every clause question about a contract, within a provider's limits.

One request holds all questions and the whole contract. A contract that does not fit is split into
equal parts that overlap, and the scorer merges the answers of the parts.
"""

import json
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict

from llmplatform.common.chat_api import post_chat
from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.hashing import sha256_json
from llmplatform.common.io import iter_jsonl, read_json, write_json
from llmplatform.common.loopback import http_client
from llmplatform.common.paths import repo_root
from llmplatform.common.rate_limit import RateLimiter, RateLimits
from llmplatform.contracts.answers import ask
from llmplatform.contracts.predict import covers
from llmplatform.contracts.source import Contract, Span

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/large_model.yaml"
INSTRUCTION = (
    "Below are types of contract clauses, each with a definition and an example passage from "
    "another contract, followed by a contract. For every type, list the exact passages of the "
    "contract that match, copied word for word. Several places can match. Use an empty list when "
    "the contract has no matching passage. Answer with a JSON object with one list per type."
)
# room for the chat template and small differences between this count and the provider's
MARGIN_TOKENS = 1000
# a part this short is not split again when its answer is cut off
SHORTEST_PART_TOKENS = 1000
CUT_OFF = "length"
NO_RESPONSE = "no_response"

# returns the character range of every token
TokenOffsets = Callable[[str], Sequence[Span]]
# first and last token of a part, half open
TokenRange = tuple[int, int]


# ============= Config =============


class ApiPricing(BaseModel):
    """USD per million tokens from the provider's model page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_million_usd: float
    cached_input_per_million_usd: float
    output_per_million_usd: float
    source: str
    retrieved: str


class ProviderSection(BaseModel):
    """Where the model is hosted, and what one account may use and spend there."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    base_url: str
    key_variable: str
    model: str
    concurrency: int
    max_retries: int
    request_timeout_seconds: float
    limits: RateLimits
    max_total_usd: float
    pricing: ApiPricing


class LargeModelConfig(ConfigModel):
    """Contents of ``configs/contracts/large_model.yaml``."""

    name: str
    temperature: float
    extra_body: dict[str, Any]
    min_completion_tokens: int
    max_completion_tokens: int
    part_overlap_tokens: int
    tokenizer: str
    tokenizer_revision: str
    provider: ProviderSection


def load_large_model_config(path: str | Path | None = None) -> LargeModelConfig:
    """Load the large model settings."""
    return load_config(path or repo_root() / CONFIG_RELPATH, LargeModelConfig)


# ============= Prompt =============


def example_passages(contracts: Sequence[Contract]) -> dict[str, str]:
    """Return the marked passage of median length for every clause that has one."""
    passages: dict[str, set[str]] = {}
    for contract in contracts:
        for clause, spans in contract.clauses.items():
            passages.setdefault(clause, set()).update(
                contract.text[start:end].strip() for start, end in spans
            )
    ordered = {
        clause: sorted(items, key=lambda text: (len(text), text))
        for clause, items in passages.items()
        if items
    }
    return {clause: items[(len(items) - 1) // 2] for clause, items in ordered.items()}


def build_prompt(text: str, questions: Mapping[str, str], examples: Mapping[str, str]) -> str:
    """Return the user message; everything before the contract is the same for all contracts."""
    parts = [
        ask(clause, question)
        + (f"\nExample: {' '.join(examples[clause].split())}" if clause in examples else "")
        for clause, question in questions.items()
    ]
    clauses = "\n\n".join(parts)
    return f"{INSTRUCTION}\n\n{clauses}\n\n<contract>\n{text}\n</contract>"


def answer_schema(clauses: Sequence[str]) -> dict[str, Any]:
    """Return the response format: one list of quotes for every clause type."""
    quotes = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "clauses",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {clause: quotes for clause in clauses},
                "required": list(clauses),
                "additionalProperties": False,
            },
        },
    }


# ============= Cost =============


def cost_usd(usage: Mapping[str, Any], pricing: ApiPricing) -> float:
    """Return the price of one response from its token counts."""
    cached = _cached(usage)
    return (
        (int(usage.get("prompt_tokens", 0)) - cached) * pricing.input_per_million_usd
        + cached * pricing.cached_input_per_million_usd
        + int(usage.get("completion_tokens", 0)) * pricing.output_per_million_usd
    ) / 1e6


def _cached(usage: Mapping[str, Any]) -> int:
    return int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


def projected_usd(usd: float, answered: Sequence[Contract], contracts: Sequence[Contract]) -> float:
    """Return the price of all contracts, scaled by text length from the answered ones."""
    return (
        usd * sum(len(item.text) for item in contracts) / sum(len(item.text) for item in answered)
    )


class BudgetExceededError(RuntimeError):
    """A request was not sent because it could pass the spending limit."""


class Budget:
    """
    Spending limit over every request to one provider in a ledger file.

    Requests in flight are reserved at their upper bound, so parallel requests cannot pass the
    limit together. The ledger holds token counts and prices, no text.
    """

    def __init__(self, ledger: Path, provider: str, limit_usd: float) -> None:
        self.ledger = ledger
        self.provider = provider
        self.limit_usd = limit_usd
        self.spent = sum(float(row["usd"]) for row in self.rows())
        self._reserved = 0.0
        self._lock = threading.Lock()

    def rows(self) -> list[dict[str, Any]]:
        """Return the recorded requests to this provider."""
        if not self.ledger.is_file():
            return []
        return [row for row in iter_jsonl(self.ledger) if row["provider"] == self.provider]

    def reserve(self, usd: float) -> None:
        """Set aside the upper bound of a request, or raise ``BudgetExceededError``."""
        with self._lock:
            self._check(usd)
            self._reserved += usd

    def settle(self, reserved: float, row: Mapping[str, Any]) -> None:
        """Replace a reservation by the actual price in ``row``."""
        with self._lock:
            self._reserved -= reserved
            self._record(row)

    def release(self, reserved: float) -> None:
        """Drop the reservation of a request that is not sent again."""
        with self._lock:
            self._reserved -= reserved

    def lose(self, row: Mapping[str, Any]) -> None:
        """Charge a request without a response, and stop unless its retry still fits."""
        with self._lock:
            self._record(row)
            self._check(0.0)

    def _check(self, usd: float) -> None:
        if self.spent + self._reserved + usd > self.limit_usd:
            raise BudgetExceededError(
                f"spending limit: ${self.spent:.2f} spent, ${self._reserved + usd:.2f} possible in "
                f"open requests, limit ${self.limit_usd:.2f}"
            )

    def _record(self, row: Mapping[str, Any]) -> None:
        self.spent += float(row["usd"])
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"provider": self.provider, **row}) + "\n")


# ============= Parts =============


def equal_ranges(first: int, last: int, count: int, overlap: int) -> list[TokenRange]:
    """Cut a token range into ``count`` ranges of about equal length that share ``overlap``."""
    size = -(-(last - first + (count - 1) * overlap) // count)
    starts = [first + index * (size - overlap) for index in range(count)]
    return [(start, min(start + size, last)) for start in starts]


def split_to_fit(length: int, room: int, overlap: int) -> list[TokenRange]:
    """Return the fewest equal parts of a contract of ``length`` tokens that fit in ``room``."""
    if room <= overlap:
        raise ValueError(f"the limits leave {room} tokens for contract text")
    count = 1 if length <= room else -(-(length - overlap) // (room - overlap))
    return equal_ranges(0, length, count, overlap)


# ============= Running =============


@dataclass(frozen=True)
class Outputs:
    """Files of one run: answers, the settings that made them, and the ledger of requests."""

    answers: Path
    budget: Budget
    split: str

    @property
    def settings(self) -> Path:
        """Return the file that records the settings next to the answers."""
        return self.answers.with_suffix(".settings.json")

    def recorded_settings(self) -> str | None:
        """Return the fingerprint of the settings that made the answers, if there are any."""
        return str(read_json(self.settings)["sha256"]) if self.settings.is_file() else None


def answer_rows(contract: Contract, span: Span, content: str) -> list[dict[str, Any]]:
    """
    Split one response into the row per clause that ``predict.collect`` reads.

    The part of the contract is the window. A response that is not the requested object gives rows
    that count as malformed.
    """
    try:
        data = json.loads(content)
    except (ValueError, RecursionError):  # the second one is for lists that are nested too deeply
        data = None
    answers = data if isinstance(data, dict) else {}
    return [
        {
            "title": contract.title,
            "window": span[0],
            "start": span[0],
            "end": span[1],
            "clause": clause,
            "answer": json.dumps(answers[clause], ensure_ascii=False) if clause in answers else "",
        }
        for clause in sorted(contract.clauses)
    ]


class LargeModelRun:
    """
    Answers contracts and appends the rows, one request per part.

    A stopped run continues where it ended: parts that have an answer are not asked again. The
    ledger also holds the time and tokens of each request, so the daily limit holds across runs.
    """

    def __init__(
        self,
        config: LargeModelConfig,
        questions: Mapping[str, str],
        examples: Mapping[str, str],
        offsets: TokenOffsets,
        api_key: str,
        outputs: Outputs,
        client: httpx.Client | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        provider = config.provider
        self.config = config
        self.questions = questions
        self.examples = examples
        self.offsets = offsets
        self.outputs = outputs
        self.schema = answer_schema(list(questions))
        self.shared_tokens = self.shared_size(questions, examples, offsets)
        self.largest_request = provider.limits.largest_request - MARGIN_TOKENS
        self.room = self.largest_request - self.shared_tokens - config.min_completion_tokens
        self.fingerprint = sha256_json(
            {
                "provider": provider.label,
                "model": provider.model,
                "config": config.model_dump(exclude={"provider"}),
                "largest_request": self.largest_request,
                "prompt": build_prompt("", questions, examples),
                "schema": self.schema,
            }
        )
        self._api_key = api_key
        self._client = client or http_client(timeout=provider.request_timeout_seconds)
        self._clock = clock
        self._sleep = sleep
        history = [(float(row["at"]), int(row["tokens"])) for row in outputs.budget.rows()]
        self._pace = RateLimiter(provider.limits, history, clock, sleep)
        self._lock = threading.Lock()

    @staticmethod
    def shared_size(
        questions: Mapping[str, str], examples: Mapping[str, str], offsets: TokenOffsets
    ) -> int:
        """Return the tokens that every request holds besides contract text."""
        schema = json.dumps(answer_schema(list(questions)))
        return len(offsets(build_prompt("", questions, examples))) + len(offsets(schema))

    def run(self, contracts: Sequence[Contract]) -> None:
        """
        Answer every part that has no answer yet.

        The first error ends the run, such as a reached limit. Paid answers are kept.
        """
        done = self._start()
        with ThreadPoolExecutor(max_workers=self.config.provider.concurrency) as pool:
            futures = [pool.submit(self._contract, item, done[item.title]) for item in contracts]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def _start(self) -> dict[str, list[Span]]:
        """Return the answered ranges by title, and tie the answers to these settings."""
        recorded = self.outputs.recorded_settings()
        if recorded is None:
            if self.outputs.answers.is_file():
                raise RuntimeError(f"{self.outputs.answers} has no record of its settings")
            write_json(self.outputs.settings, {"sha256": self.fingerprint})
        elif recorded != self.fingerprint:
            raise RuntimeError(
                f"{self.outputs.answers} was made with another provider, prompt, or limits; "
                "move it and its settings file away to start again"
            )
        done: dict[str, list[Span]] = defaultdict(list)
        if self.outputs.answers.is_file():
            for row in iter_jsonl(self.outputs.answers):
                done[row["title"]].append((int(row["start"]), int(row["end"])))
        return done

    def _contract(self, contract: Contract, done: Sequence[Span]) -> None:
        offsets = self.offsets(contract.text)
        overlap = self.config.part_overlap_tokens
        waiting = split_to_fit(len(offsets), self.room, overlap)
        while waiting:
            first, last = waiting.pop(0)
            # the outer parts also take text the tokenizer skipped at either end
            start = offsets[first][0] if first else 0
            end = offsets[last - 1][1] if last < len(offsets) else len(contract.text)
            if covers([(a - start, b - start) for a, b in done], end - start):
                continue
            content, finish = self._ask(contract, (start, end), last - first)
            if finish == CUT_OFF and last - first > SHORTEST_PART_TOKENS:
                waiting = [*equal_ranges(first, last, 2, overlap), *waiting]
                continue
            rows = answer_rows(contract, (start, end), content)
            text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
            with self._lock, open(self.outputs.answers, "a", encoding="utf-8") as handle:
                handle.write(text)

    def _ask(self, contract: Contract, span: Span, tokens: int) -> tuple[str, str | None]:
        """Send one request within all limits; return its text and why it ended."""
        config, provider, budget = self.config, self.config.provider, self.outputs.budget
        prompt_tokens = self.shared_tokens + tokens
        completion = min(config.max_completion_tokens, self.largest_request - prompt_tokens)
        reserved = prompt_tokens + completion + MARGIN_TOKENS
        worst = cost_usd(
            {"prompt_tokens": reserved - completion, "completion_tokens": completion},
            provider.pricing,
        )
        entry = {
            "system": config.name,
            "split": self.outputs.split,
            "title": contract.title,
            "start": span[0],
            "end": span[1],
        }
        prompt = build_prompt(contract.text[span[0] : span[1]], self.questions, self.examples)
        body = {
            "model": provider.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.temperature,
            "max_completion_tokens": completion,
            "response_format": self.schema,
            **config.extra_body,
        }

        def lost() -> None:
            row = {"at": self._clock(), "tokens": reserved, "usd": worst}
            budget.lose({**entry, **row, "finish_reason": NO_RESPONSE})

        used = reserved
        self._pace.acquire(reserved)
        try:
            budget.reserve(worst)
            try:
                data = post_chat(
                    self._client,
                    provider.base_url,
                    self._api_key,
                    body,
                    provider.max_retries,
                    self._sleep,
                    lost,
                )
            except BaseException:
                budget.release(worst)
                raise
            usage, choice = data.get("usage") or {}, data["choices"][0]
            reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
            used = int(usage["prompt_tokens"]) + int(usage["completion_tokens"])
            budget.settle(
                worst,
                {
                    **entry,
                    "at": self._clock(),
                    "tokens": used,
                    "usd": cost_usd(usage, provider.pricing),
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": int(usage["prompt_tokens"]),
                    "cached_tokens": _cached(usage),
                    "completion_tokens": int(usage["completion_tokens"]),
                    "reasoning_tokens": int(reasoning or 0),
                    "model_seconds": (data.get("time_info") or usage).get("total_time"),
                },
            )
        finally:
            self._pace.finish(reserved, used)
        return choice["message"].get("content") or "", choice.get("finish_reason")


# ============= Report =============


def finished(
    contracts: Sequence[Contract], rows: Iterable[Mapping[str, Any]]
) -> tuple[list[Contract], int]:
    """Return the contracts whose whole text has answers, and how many of them were split."""
    ranges: dict[str, set[Span]] = defaultdict(set)
    for row in rows:
        ranges[row["title"]].add((int(row["start"]), int(row["end"])))
    whole = [item for item in contracts if covers(list(ranges[item.title]), len(item.text))]
    return whole, sum((0, len(item.text)) not in ranges[item.title] for item in whole)


def api_usage(
    calls: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    contracts: Sequence[Contract],
    split: str,
    config: LargeModelConfig,
) -> dict[str, Any]:
    """Summarize the requests of one split: parts, tokens, price, and time per request."""
    provider = config.provider
    used = [
        row
        for row in calls
        if (row["split"], row["system"], row["provider"]) == (split, config.name, provider.label)
    ]
    usd = sum(float(row["usd"]) for row in used)
    seconds = [float(row["model_seconds"]) for row in used if row.get("model_seconds") is not None]
    whole, split_count = finished(contracts, rows)
    return {
        "provider": provider.label,
        "model": provider.model,
        "settings": {
            "temperature": config.temperature,
            "min_completion_tokens": config.min_completion_tokens,
            "max_completion_tokens": config.max_completion_tokens,
            "part_overlap_tokens": config.part_overlap_tokens,
            "limits": provider.limits.model_dump(),
            **config.extra_body,
        },
        "contracts": len(whole),
        "contracts_split": split_count,
        "requests": len(used),
        "requests_without_response": sum(row["finish_reason"] == NO_RESPONSE for row in used),
        "requests_cut_off": sum(row["finish_reason"] == CUT_OFF for row in used),
        **{
            name: sum(int(row.get(name, 0)) for row in used)
            for name in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")
        },
        "usd": usd,
        "usd_per_contract": usd / len(whole) if whole else None,
        "model_seconds_mean": statistics.fmean(seconds) if seconds else None,
        "model_seconds_p95": float(np.percentile(seconds, 95)) if seconds else None,
        "pricing": provider.pricing.model_dump(),
    }
