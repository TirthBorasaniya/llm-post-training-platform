"""Measure how many contracts a GPU answers with a model, without a server in between."""

import statistics
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmplatform.common.hardware import BYTES_PER_GIB
from llmplatform.contracts.predict import FIRST_TOKEN_ALTERNATIVES, chat_texts, questions_of
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import Window

# ============= Constants =============

# as the server that answers for the scores
MAX_MODEL_TOKENS, MEMORY_SHARE = 4096, 0.85
# prompts that are answered before the clock starts
WARM_UP_PROMPTS = 256
SECONDS_PER_HOUR = 3600.0


# ============= Engine =============


def open_engine(model: str) -> Any:
    """Load a model into vLLM in this program."""
    from vllm import LLM

    return LLM(
        model=model,
        max_model_len=MAX_MODEL_TOKENS,
        gpu_memory_utilization=MEMORY_SHARE,
        enable_prefix_caching=True,
        seed=0,
    )


def sampling(max_new_tokens: int) -> Any:
    """Return the settings of the requests that the scores come from."""
    from vllm import SamplingParams

    return SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=max_new_tokens,
        logprobs=FIRST_TOKEN_ALTERNATIVES,
    )


def prompt_tokens(
    contracts: Sequence[Contract],
    windows: Mapping[str, list[Window]],
    questions: Mapping[str, str],
    tokenizer: Any,
) -> list[list[int]]:
    """Return the prompt of every question as tokens; questions about one window are adjacent."""
    prompts = [prompt for _, _, prompt in questions_of(contracts, windows, questions)]
    encoded = tokenizer(chat_texts(tokenizer, prompts), add_special_tokens=False)["input_ids"]
    return [list(tokens) for tokens in encoded]


# ============= Measurement =============


@dataclass(frozen=True)
class Timed:
    """One pass over all questions: tokens read by the model, taken from the cache, and written."""

    seconds: float
    read: int
    cached: int
    written: int


def answer_all(engine: Any, prompts: Sequence[list[int]], options: Any) -> tuple[Timed, list[str]]:
    """Answer all prompts from an empty cache and return the time, the tokens, and the answers."""
    engine.reset_prefix_cache()
    started = time.perf_counter()
    outputs = engine.generate(
        [{"prompt_token_ids": tokens} for tokens in prompts],
        sampling_params=options,
        use_tqdm=False,
    )
    seconds = time.perf_counter() - started
    cached = sum(output.num_cached_tokens or 0 for output in outputs)
    timed = Timed(
        seconds,
        read=sum(map(len, prompts)) - cached,
        cached=cached,
        written=sum(len(output.outputs[0].token_ids) for output in outputs),
    )
    return timed, [output.outputs[0].text for output in outputs]


def measure(
    engine: Any, prompts: Sequence[list[int]], options: Any, repeats: int
) -> tuple[list[Timed], list[str]]:
    """Answer all prompts several times after a warm-up; the answers are those of the last pass."""
    answer_all(engine, prompts[:WARM_UP_PROMPTS], options)
    passes = [answer_all(engine, prompts, options) for _ in range(repeats)]
    return [timed for timed, _ in passes], passes[-1][1]


def share_equal(
    questions: Iterable[tuple[Window, str, str]],
    answers: Sequence[str],
    scored: Sequence[Mapping[str, Any]],
) -> float | None:
    """
    Return the share of answers that are the same as those behind the score.

    Other batches are rounded differently, so a few differ. Many would mean that the time belongs
    to other work than the score. Without a common question there is no share.
    """
    known = {(row["title"], int(row["window"]), row["clause"]): row["answer"] for row in scored}
    keys = [(window.title, window.index, clause) for window, clause, _ in questions]
    same = [known[key] == text for key, text in zip(keys, answers, strict=True) if key in known]
    return sum(same) / len(same) if same else None


def weights_gib(model: Path) -> float:
    """Return the size of a model's weights, which is what they take on the GPU."""
    return sum(file.stat().st_size for file in model.glob("*.safetensors")) / BYTES_PER_GIB


def throughput_report(
    passes: Sequence[Timed], contracts: int, usd_per_hour: float | None
) -> dict[str, Any]:
    """Return speed and cost at the median time; the GPU does nothing else in the meantime."""
    seconds = statistics.median(timed.seconds for timed in passes)
    middle = min(passes, key=lambda timed: abs(timed.seconds - seconds))
    per_contract = seconds / contracts
    return {
        "contracts": contracts,
        "seconds": seconds,
        "seconds_of_every_pass": [timed.seconds for timed in passes],
        "tokens_read": middle.read,
        "tokens_cached": middle.cached,
        "tokens_written": middle.written,
        "tokens_per_second": (middle.read + middle.written) / seconds,
        "seconds_per_contract": per_contract,
        "usd_per_contract": None
        if usd_per_hour is None
        else per_contract / SECONDS_PER_HOUR * usd_per_hour,
    }
