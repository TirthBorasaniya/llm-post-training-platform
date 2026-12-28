"""Ask a model every clause question about every window and collect the answers."""

import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from typing import Any

from llmplatform.common.io import read_appended
from llmplatform.common.server_client import Poster, RetryingClient
from llmplatform.contracts.answers import CHAT_OPTIONS, locate, parse_answer, window_prompt
from llmplatform.contracts.finder import ClauseModel
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import Window, merge_spans

# ============= Constants =============

REQUEST_TIMEOUT_SECONDS = 600.0
FIRST_TOKEN_ALTERNATIVES = 5

# answers a batch of prompts: one dict per prompt with ``answer`` and optional token statistics
Answerer = Callable[[Sequence[str]], list[dict[str, Any]]]


# ============= Backends =============


def hf_answerer(model_path: str, max_new_tokens: int, o_cpu: bool = False) -> Answerer:
    """Return a greedy batch answerer that loads a model with Transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(model_path)
    tokenizer.padding_side = "left"
    dtype = torch.float32 if o_cpu else torch.bfloat16
    model: Any = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype)
    model.to("cpu" if o_cpu else "cuda").eval()

    def answer(prompts: Sequence[str]) -> list[dict[str, Any]]:
        return [
            {"answer": text} for text in generate_greedy(model, tokenizer, prompts, max_new_tokens)
        ]

    return answer


def chat_texts(tokenizer: Any, prompts: Sequence[str]) -> list[str]:
    """Return every prompt as the user turn of the chat template, ready for an answer."""
    return [
        str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
                **CHAT_OPTIONS,
            )
        )
        for prompt in prompts
    ]


def generate_greedy(
    model: Any, tokenizer: Any, prompts: Sequence[str], max_new_tokens: int
) -> list[str]:
    """
    Greedy-decode one answer per prompt with the chat template.

    The repetition penalty is set to 1 explicitly. Qwen 2.5 ships a higher default, which
    penalizes words of the prompt and so works against quoting them.
    """
    import torch

    texts = chat_texts(tokenizer, prompts)
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    batch = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
    tokenizer.padding_side = side
    batch = batch.to(model.device)
    with torch.no_grad():
        output = model.generate(
            **batch,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            use_cache=True,
        )
    new_tokens = output[:, batch["input_ids"].shape[1] :]
    return [str(text) for text in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def token_statistics(tokens: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """
    Reduce token log probabilities to what the confidence model needs.

    The first token separates ``[]`` from the start of a quote, so its alternatives are kept.
    """
    if not tokens:
        return {}
    values = [float(token["logprob"]) for token in tokens]
    return {
        "tokens": len(values),
        "mean_logprob": sum(values) / len(values),
        "min_logprob": min(values),
        "first": {
            item["token"]: round(float(item["logprob"]), 6)
            for item in tokens[0].get("top_logprobs", [])
            if math.isfinite(float(item["logprob"]))
        },
    }


def server_answerer(
    base_url: str,
    model_name: str,
    max_new_tokens: int,
    concurrency: int,
    client: Poster | None = None,
) -> Answerer:
    """
    Return an answerer that queries an OpenAI-compatible chat server in parallel.

    The default client repeats requests that get no answer.
    """
    http = client or RetryingClient(REQUEST_TIMEOUT_SECONDS)
    url = f"{base_url.rstrip('/')}/chat/completions"

    def one(prompt: str) -> dict[str, Any]:
        body = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": CHAT_OPTIONS,
            "temperature": 0.0,
            "repetition_penalty": 1.0,
            "max_tokens": max_new_tokens,
            "logprobs": True,
            "top_logprobs": FIRST_TOKEN_ALTERNATIVES,
        }
        response = http.post(url, json=body)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        tokens = (choice.get("logprobs") or {}).get("content") or []
        return {"answer": choice["message"]["content"] or "", **token_statistics(tokens)}

    def answer(prompts: Sequence[str]) -> list[dict[str, Any]]:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            return list(pool.map(one, prompts))

    return answer


def copies_answerer(models: Sequence[ClauseModel], group: int) -> Answerer:
    """
    Return an answerer that divides the questions among copies of a model on a CPU.

    A copy gets ``group`` questions in a row, those about one window, and reads the window once.
    llama.cpp computes outside the interpreter, so copies in threads work at the same time.
    """
    free = list(models)

    def ask(prompts: Sequence[str]) -> list[dict[str, Any]]:
        model = free.pop()
        try:
            with model.turns:
                return [{"answer": model.answer(prompt)} for prompt in prompts]
        finally:
            free.append(model)

    def answer(prompts: Sequence[str]) -> list[dict[str, Any]]:
        groups = [prompts[start : start + group] for start in range(0, len(prompts), group)]
        with ThreadPoolExecutor(len(models)) as pool:
            return [row for rows in pool.map(ask, groups) for row in rows]

    return answer


# ============= Running =============


def questions_of(
    contracts: Sequence[Contract],
    windows: Mapping[str, list[Window]],
    questions: Mapping[str, str],
) -> Iterator[tuple[Window, str, str]]:
    """Yield window, clause, and prompt; questions on one window are adjacent for prefix caching."""
    for contract in contracts:
        for window in windows[contract.title]:
            text = window.text(contract)
            for clause in sorted(contract.clauses):
                yield window, clause, window_prompt(text, clause, questions[clause])


def _key(row: Mapping[str, Any]) -> tuple[str, int, str]:
    return row["title"], int(row["window"]), row["clause"]


def run_predictions(
    contracts: Sequence[Contract],
    windows: Mapping[str, list[Window]],
    questions: Mapping[str, str],
    answerer: Answerer,
    output: Path,
    batch_size: int,
) -> int:
    """
    Answer every question that ``output`` does not hold yet and append the rows.

    Returns the number of new answers. A stopped run continues where it ended, with the rows in
    the order of an uninterrupted one.
    """
    done = {_key(row) for row in read_appended(output)}
    output.parent.mkdir(parents=True, exist_ok=True)
    todo = (
        item
        for item in questions_of(contracts, windows, questions)
        if (item[0].title, item[0].index, item[1]) not in done
    )
    count = 0
    with open(output, "a", encoding="utf-8") as handle:
        while batch := list(islice(todo, batch_size)):
            answers = answerer([prompt for _, _, prompt in batch])
            for (window, clause, _), answer in zip(batch, answers, strict=True):
                row = {
                    "title": window.title,
                    "window": window.index,
                    "start": window.start,
                    "end": window.end,
                    "clause": clause,
                    **answer,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            count += len(batch)
    return count


# ============= Reading back =============


def covers(ranges: Sequence[Span], length: int) -> bool:
    """Return whether the ranges together cover ``length`` characters without a gap."""
    position = 0
    for start, end in sorted(ranges):
        if start > position:
            return False
        position = max(position, end)
    return position >= length


def collect(
    contracts: Sequence[Contract], rows: Sequence[Mapping[str, Any]]
) -> tuple[dict[tuple[str, str], list[Span]], dict[str, Any]]:
    """
    Combine window answers into one list of spans per contract and clause.

    Returns
    -------
    predictions : dict
        Spans in contract offsets for every question that has an answer for all of its windows.
        A question with a missing window gets no entry, so the scorer refuses the set.
    quality : dict
        Answers, malformed answers, and quotes that are in the window or not.
    """
    texts = {contract.title: contract.text for contract in contracts}
    spans: dict[tuple[str, str], list[Span]] = defaultdict(list)
    reached: dict[tuple[str, str], list[Span]] = defaultdict(list)
    tally: Counter[str] = Counter()
    for row in {_key(row): row for row in rows if row["title"] in texts}.values():
        question = (row["title"], row["clause"])
        reached[question].append((int(row["start"]), int(row["end"])))
        tally["answers"] += 1
        quotes = parse_answer(row["answer"])
        if quotes is None:
            tally["malformed"] += 1
            continue
        window = texts[row["title"]][int(row["start"]) : int(row["end"])]
        for quote in quotes:
            found = locate(quote, window)
            tally["quotes" if found else "quotes_not_in_text"] += 1
            if found:
                offset = int(row["start"])
                spans[question].append((offset + found[0], offset + found[1]))
    predictions = {
        question: merge_spans(spans[question])
        for question, parts in reached.items()
        if covers(parts, len(texts[question[0]]))
    }
    quality = {
        name: tally[name] for name in ("answers", "malformed", "quotes", "quotes_not_in_text")
    }
    return predictions, quality
