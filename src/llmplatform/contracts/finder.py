"""Find the clauses of one contract with a GGUF model on a CPU, one question at a time."""

import ctypes
import functools
import os
import threading
import time
from collections.abc import Callable, Generator, Mapping
from dataclasses import dataclass
from itertools import pairwise, takewhile
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from llmplatform.common.hashing import sha256_text
from llmplatform.contracts.answers import locate, parse_answer, window_prompt
from llmplatform.contracts.confidence import (
    FIRST_TOKEN_ALTERNATIVES,
    AbstainRule,
    token_statistics,
)
from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import cut_contract, merge_spans

# ============= Constants =============

# the longest token of the Qwen 2.5 vocabulary has 128 bytes
LONGEST_TOKEN_BYTES = 1024
# tokens of the trial that measures the speed of a host; the clock starts after the first ones,
# because a model that was just loaded is slower
WARM_UP_TOKENS, TRIAL_READ_TOKENS, TRIAL_WRITE_TOKENS = 16, 128, 8

# tells a search that its answer is not needed any more
Stop = Callable[[], bool]
# an answer as the evaluation saves it: ``answer`` and its ``confidence.token_statistics``
Reply = dict[str, Any]


# ============= Model =============


class SearchStoppedError(Exception):
    """Raised instead of an answer when the search was stopped."""


def never() -> bool:
    """Return that a search goes on, for callers that do not stop one."""
    return False


class Turns:
    """
    A lock that is given out in the order in which it was asked for.

    With an ordinary lock, a search that starts its next part at once would take the turn again
    before the search that waits for it.
    """

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._asked = self._served = 0

    def __enter__(self) -> None:
        with self._changed:
            number = self._asked
            self._asked += 1
            self._changed.wait_for(lambda: self._served == number)

    def __exit__(self, *_: object) -> None:
        with self._changed:
            self._served += 1
            self._changed.notify_all()

    def locked(self) -> bool:
        """Return whether somebody has the turn."""
        return self._served < self._asked


@dataclass(frozen=True)
class Speed:
    """Seconds per token that a host needs to read a prompt and to write an answer."""

    read: float
    write: float


class ClauseModel(Protocol):
    """What a search needs from a model; ``turns`` belongs to whoever is asking questions."""

    turns: Turns

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token."""

    def answer(self, prompt: str, stop: Stop = never) -> Reply:
        """Return the answer to one user message, or raise ``SearchStoppedError``."""

    def rate(self, prompt: str, answer: str) -> Reply:
        """Return an answer that is already known, with its token statistics."""


class GgufModel:
    """
    A GGUF model in llama.cpp, with greedy answers and the chat template stored in the file.

    A prompt is read from the first token that differs from the prompt before it, so all questions
    about a window need one reading of the window. Two searches at a time would lose this.
    """

    def __init__(
        self, path: str | Path, context_tokens: int, max_answer_tokens: int, threads: int
    ) -> None:
        # the macOS package would also use the graphics processor; read when the library is loaded
        os.environ.setdefault("GGML_METAL_DEVICES", "0")
        import llama_cpp
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        self.turns = Turns()
        self.max_answer_tokens = max_answer_tokens
        self.llama = llama_cpp.Llama(
            str(path),
            n_ctx=context_tokens,
            n_threads=threads,
            n_threads_batch=threads,
            # a mapped file stays in memory next to the copy that is rearranged for the CPU
            use_mmap=False,
            verbose=False,
        )
        self._api: Any = llama_cpp
        self._vocabulary = llama_cpp.llama_model_get_vocab(self.llama.model)
        self._chat = Jinja2ChatFormatter(
            template=self.llama.metadata["tokenizer.chat_template"], eos_token="", bos_token=""
        )
        self._piece = functools.lru_cache(maxsize=None)(self._read_piece)

    def _read_piece(self, token: int) -> bytes:
        """
        Return the bytes of a token.

        The library's ``detokenize`` returns nothing for tokens of more than 32 bytes, such as the
        long runs of spaces and underscores in contracts.
        """
        buffer = ctypes.create_string_buffer(LONGEST_TOKEN_BYTES)
        size = self._api.llama_token_to_piece(
            self._vocabulary, token, buffer, LONGEST_TOKEN_BYTES, 0, False
        )
        if size < 0:
            raise ValueError(f"token {token} has {-size} bytes")
        return buffer.raw[:size]

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token; tokens can share a character."""
        data = text.encode("utf-8")
        character, count = [], -1
        for byte in data:
            count += (byte & 0xC0) != 0x80
            character.append(count)
        ranges, position = [], 0
        for token in self.llama.tokenize(data, add_bos=False, special=False):
            end = position + len(self._piece(token))
            ranges.append((character[position], character[end - 1] + 1))
            position = end
        if position != len(data):
            raise ValueError("the tokens do not spell the text")
        return ranges

    def _prompt(self, prompt: str) -> list[int]:
        """Return the tokens of one user message in the chat template of the model."""
        text = self._chat(messages=[{"role": "user", "content": prompt}]).prompt
        return self.llama.tokenize(text.encode("utf-8"), add_bos=True, special=True)

    def _chance(self, token: int, alternatives: int = 0) -> dict[str, Any]:
        """Return the log probability of a token as the next one, and the most likely tokens."""
        pointer = self._api.llama_get_logits_ith(self.llama.ctx, -1)
        scores = np.ctypeslib.as_array(pointer, (self.llama.n_vocab(),)).astype(np.float64)
        scores -= scores.max()
        scores -= np.log(np.exp(scores).sum())
        chance: dict[str, Any] = {"logprob": scores[token]}
        if alternatives:
            best = np.argpartition(-scores, alternatives)[:alternatives].tolist()
            chance["top_logprobs"] = [
                {
                    "token": self._piece(item).decode("utf-8", errors="replace"),
                    "logprob": scores[item],
                }
                for item in sorted(best, key=lambda item: -scores[item])
            ]
        return chance

    def _read(self, tokens: list[int], stop: Stop) -> None:
        """
        Read a prompt except for its last batch, and look at ``stop`` before every batch.

        The batches are those that the library makes by itself, so the answer does not change.
        """
        known = self.llama.input_ids[: self.llama.n_tokens].tolist()
        pairs = zip(known, tokens, strict=False)
        shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], pairs))
        size = self.llama.n_batch
        for start in range(shared, len(tokens) - size, size):
            if stop():
                raise SearchStoppedError
            self.llama.n_tokens = start
            self.llama.eval(tokens[start : start + size])

    def answer(self, prompt: str, stop: Stop = never) -> Reply:
        """Return the greedy answer to one user message, or raise ``SearchStoppedError``."""
        tokens = self._prompt(prompt)
        self._read(tokens, stop)
        answer, chances = b"", list[dict[str, Any]]()
        # the penalty of 1 is explicit: quoting repeats words of the prompt
        generated = self.llama.generate(tokens, temp=0.0, repeat_penalty=1.0)
        for _, token in zip(range(self.max_answer_tokens), generated, strict=False):
            chances.append(self._chance(token, 0 if chances else FIRST_TOKEN_ALTERNATIVES))
            if self._api.llama_vocab_is_eog(self._vocabulary, token):
                break
            if stop():
                raise SearchStoppedError
            answer += self._piece(token)
        return {"answer": answer.decode("utf-8", errors="ignore"), **token_statistics(chances)}

    def rate(self, prompt: str, answer: str) -> Reply:
        """
        Return an answer that is already known, with its token statistics.

        For an answer that this model gave, they are those that ``answer`` returns with it. Only an
        answer that was cut at the length limit had no end, and that one is no list of quotes.
        """
        tokens = self._prompt(prompt)
        self._read(tokens, never)
        # reads the last batch; the token that would come next is not needed
        next(self.llama.generate(tokens, temp=0.0, repeat_penalty=1.0))
        text = self.llama.tokenize(answer.encode("utf-8"), add_bos=False, special=False)
        known = [*text, self.llama.token_eos()]
        chances = [self._chance(known[0], FIRST_TOKEN_ALTERNATIVES)]
        for token, following in pairwise(known):
            self.llama.eval([token])
            chances.append(self._chance(following))
        return {"answer": answer, **token_statistics(chances)}

    def size(self) -> tuple[int, int]:
        """Return the number of weights and the bytes that they take."""
        model = self.llama.model
        return self._api.llama_model_n_params(model), self._api.llama_model_size(model)

    def measure_speed(self) -> Speed:
        """Return how fast this host reads and writes, from a trial of a few seconds."""
        tokens = self.llama.tokenize(b"The parties agree as follows. " * 100, add_bos=False)
        start, middle = WARM_UP_TOKENS, WARM_UP_TOKENS + TRIAL_READ_TOKENS
        with self.turns:
            self.llama.reset()
            self.llama.eval(tokens[:start])
            times = [time.perf_counter()]
            self.llama.eval(tokens[start:middle])
            times.append(time.perf_counter())
            for token in tokens[middle : middle + TRIAL_WRITE_TOKENS]:
                self.llama.eval([token])
            times.append(time.perf_counter())
            self.llama.reset()
        return Speed(
            read=(times[1] - times[0]) / TRIAL_READ_TOKENS,
            write=(times[2] - times[1]) / TRIAL_WRITE_TOKENS,
        )


# ============= Search =============


@dataclass(frozen=True)
class Finding:
    """
    What is known about one clause type.

    ``unsure`` means that an answer was no list of quotes, quoted text that is not there, or was
    dropped because the model was not sure enough of it.
    """

    spans: tuple[Span, ...] = ()
    unsure: bool = False


@dataclass(frozen=True)
class Progress:
    """
    State of a search: the part being read, the questions answered so far, and the findings.

    ``end`` is the character up to which the contract is read in all, which is less than its length
    when the contract has more parts than allowed.
    """

    part: int
    parts: int
    done: int
    total: int
    end: int
    waiting: bool
    findings: Mapping[str, Finding]

    @property
    def finished(self) -> bool:
        """Return whether every question is answered."""
        return self.done == self.total


def prompt_key(prompt: str) -> str:
    """Return the key of a saved answer."""
    return sha256_text(prompt)


def find_clauses(
    text: str,
    questions: Mapping[str, str],
    model: ClauseModel,
    settings: WindowSection,
    max_parts: int,
    stop: Stop = never,
    rule: AbstainRule | None = None,
) -> Generator[Progress, None, None]:
    """
    Ask every question about every window of a contract, as the evaluation does.

    Parameters
    ----------
    questions : mapping
        Question text per clause type; the clauses are asked in this order.
    max_parts : int
        Windows to read at most, from the start of the contract.
    stop : callable, optional
        Ends the search in the middle of an answer once it returns true.
    rule : AbstainRule, optional
        Drops the quotes that the model is not sure enough of.

    Yields
    ------
    progress : Progress
        The state before every window and after every answer. Close the generator to end a search
        between two answers, so that the next one can start.
    """
    contract = Contract("", text, {})
    windows = cut_contract(contract, model.offsets(text), settings)[:max_parts]
    spans: dict[str, list[Span]] = {clause: [] for clause in questions}
    unsure: set[str] = set()
    done = 0

    def progress(part: int, waiting: bool = False) -> Progress:
        findings = {
            clause: Finding(tuple(merge_spans(found)), clause in unsure)
            for clause, found in spans.items()
        }
        total = len(windows) * len(questions)
        return Progress(part, len(windows), done, total, windows[-1].end, waiting, findings)

    for part, window in enumerate(windows, start=1):
        window_text = window.text(contract)
        if model.turns.locked():
            yield progress(part, waiting=True)
        with model.turns:
            yield progress(part)
            for clause, question in questions.items():
                try:
                    reply = model.answer(window_prompt(window_text, clause, question), stop)
                except SearchStoppedError:
                    return
                quotes = parse_answer(reply["answer"])
                places = [locate(quote, window_text) for quote in quotes or []]
                broken = quotes is None or None in places
                kept = not places or rule is None or rule.keeps(reply, broken)
                if broken or not kept:
                    unsure.add(clause)
                if kept:
                    spans[clause] += [
                        (window.start + a, window.start + b) for a, b in filter(None, places)
                    ]
                done += 1
                yield progress(part)
