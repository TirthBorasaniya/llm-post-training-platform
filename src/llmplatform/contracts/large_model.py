"""Ask a hosted large model every clause question about a contract, within a spending limit."""

import json
import logging
import statistics
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict

from llmplatform.common.chat_api import post_chat
from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.io import iter_jsonl
from llmplatform.common.paths import repo_root
from llmplatform.contracts.answers import ask
from llmplatform.contracts.source import Contract

logger = logging.getLogger(__name__)

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/large_model.yaml"
INSTRUCTION = (
    "Below are types of contract clauses, each with a definition and an example passage from "
    "another contract, followed by a contract. For every type, list the exact passages of the "
    "contract that match, copied word for word. Several places can match. Use an empty list when "
    "the contract has no matching passage. Answer with a JSON object with one list per type."
)
# price bounds of a request before it is sent; CUAD contracts have over 3 characters per token
MIN_CHARACTERS_PER_TOKEN = 2.0
TEMPLATE_TOKENS = 2000
NO_RESPONSE = "no_response"


# ============= Config =============


class ApiPricing(BaseModel):
    """USD per million tokens from the provider's model page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_per_million_usd: float
    cached_input_per_million_usd: float
    output_per_million_usd: float
    source: str
    retrieved: str


class LargeModelConfig(ConfigModel):
    """Contents of ``configs/contracts/large_model.yaml``."""

    name: str
    model: str
    base_url: str
    temperature: float
    max_completion_tokens: int
    extra_body: dict[str, Any]
    concurrency: int
    max_retries: int
    request_timeout_seconds: float
    max_total_usd: float
    pricing: ApiPricing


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


def worst_case_usd(prompt: str, config: LargeModelConfig) -> float:
    """Return an upper bound of the price of one request."""
    usage = {
        "prompt_tokens": len(prompt) / MIN_CHARACTERS_PER_TOKEN + TEMPLATE_TOKENS,
        "completion_tokens": config.max_completion_tokens,
    }
    return cost_usd(usage, config.pricing)


def projected_usd(usd: float, answered: Sequence[Contract], contracts: Sequence[Contract]) -> float:
    """Return the price of all contracts, scaled by text length from the answered ones."""
    return (
        usd * sum(len(item.text) for item in contracts) / sum(len(item.text) for item in answered)
    )


class BudgetExceededError(RuntimeError):
    """A request was not sent because it could pass the spending limit."""


class Budget:
    """
    Spending limit over every request recorded in a ledger file.

    Requests in flight are reserved at their upper bound, so parallel requests cannot pass the
    limit together. The ledger holds token counts and prices, no text.
    """

    def __init__(self, ledger: Path, limit_usd: float) -> None:
        self.ledger = ledger
        self.limit_usd = limit_usd
        self.spent = (
            sum(float(row["usd"]) for row in iter_jsonl(ledger)) if ledger.is_file() else 0.0
        )
        self._reserved = 0.0
        self._lock = threading.Lock()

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
            handle.write(json.dumps(row) + "\n")


# ============= Running =============


def answer_rows(contract: Contract, content: str) -> list[dict[str, Any]]:
    """
    Split one response into the row per clause that ``predict.collect`` reads.

    The whole contract is one window. A response that is not the requested object, such as one cut
    off by the token limit, gives rows that count as malformed.
    """
    try:
        data = json.loads(content)
    except ValueError:
        data = None
    answers = data if isinstance(data, dict) else {}
    return [
        {
            "title": contract.title,
            "window": 0,
            "start": 0,
            "end": len(contract.text),
            "clause": clause,
            "answer": json.dumps(answers[clause], ensure_ascii=False) if clause in answers else "",
        }
        for clause in sorted(contract.clauses)
    ]


def answer_contracts(
    contracts: Sequence[Contract],
    questions: Mapping[str, str],
    examples: Mapping[str, str],
    config: LargeModelConfig,
    api_key: str,
    output: Path,
    budget: Budget,
    split: str,
    client: httpx.Client | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """
    Answer every contract that ``output`` does not hold yet, one request per contract.

    Returns the number of contracts answered. The first error ends the run; answers that were
    already paid for are kept, and the next run continues with the rest.
    """
    done = {row["title"] for row in iter_jsonl(output)} if output.is_file() else set()
    todo = [contract for contract in contracts if contract.title not in done]
    http = client or httpx.Client(timeout=config.request_timeout_seconds)
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def one(contract: Contract) -> None:
        prompt = build_prompt(contract.text, questions, examples)
        worst = worst_case_usd(prompt, config)
        entry = {"system": config.name, "split": split, "title": contract.title}
        body = {
            "model": config.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": config.temperature,
            "max_completion_tokens": config.max_completion_tokens,
            "response_format": answer_schema(list(questions)),
            **config.extra_body,
        }
        budget.reserve(worst)
        try:
            data = post_chat(
                http,
                config.base_url,
                api_key,
                body,
                config.max_retries,
                sleep,
                lambda: budget.lose({**entry, "usd": worst, "finish_reason": NO_RESPONSE}),
            )
        except BaseException:
            budget.release(worst)
            raise
        usage, choice = data.get("usage") or {}, data["choices"][0]
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        budget.settle(
            worst,
            {
                **entry,
                "usd": cost_usd(usage, config.pricing),
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "cached_tokens": _cached(usage),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int(reasoning or 0),
                "model_seconds": usage.get("total_time"),
            },
        )
        rows = answer_rows(contract, choice["message"].get("content") or "")
        with lock, open(output, "a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))

    with ThreadPoolExecutor(max_workers=config.concurrency) as pool:
        futures = [pool.submit(one, contract) for contract in todo]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return len(todo)


# ============= Report =============


def api_usage(
    rows: Sequence[Mapping[str, Any]], split: str, contracts: int, config: LargeModelConfig
) -> dict[str, Any]:
    """Summarize the requests of one split: tokens, price, and time per contract."""
    used = [row for row in rows if row["split"] == split and row.get("system") == config.name]
    usd = sum(float(row["usd"]) for row in used)
    seconds = [float(row["model_seconds"]) for row in used if row.get("model_seconds") is not None]
    return {
        "model": config.model,
        "settings": {
            "temperature": config.temperature,
            "max_completion_tokens": config.max_completion_tokens,
            **config.extra_body,
        },
        "requests": len(used),
        "requests_without_response": sum(row["finish_reason"] == NO_RESPONSE for row in used),
        "cut_off_answers": sum(row["finish_reason"] == "length" for row in used),
        **{
            name: sum(int(row.get(name, 0)) for row in used)
            for name in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")
        },
        "usd": usd,
        "usd_per_contract": usd / contracts,
        "model_seconds_mean": statistics.fmean(seconds) if seconds else None,
        "model_seconds_p95": float(np.percentile(seconds, 95)) if seconds else None,
        "pricing": config.pricing.model_dump(),
    }
