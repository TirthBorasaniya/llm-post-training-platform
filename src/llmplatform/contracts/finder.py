"""Find the clauses of one contract with a GGUF model on a CPU, one question at a time."""

import ctypes
import functools
import os
import threading
from collections.abc import Generator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from llmplatform.common.hashing import sha256_text
from llmplatform.contracts.answers import locate, parse_answer, window_prompt
from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import cut_contract, merge_spans

# ============= Constants =============

# the longest token of the Qwen 2.5 vocabulary has 128 bytes
LONGEST_TOKEN_BYTES = 1024


# ============= Model =============


class ClauseModel(Protocol):
    """What a search needs from a model; ``lock`` belongs to whoever is asking questions."""

    lock: threading.Lock

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token."""

    def answer(self, prompt: str) -> str:
        """Return the answer to one user message."""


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

        self.lock = threading.Lock()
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

    def answer(self, prompt: str) -> str:
        """Return the greedy answer to one user message."""
        text = self._chat(messages=[{"role": "user", "content": prompt}]).prompt
        tokens = self.llama.tokenize(text.encode("utf-8"), add_bos=True, special=True)
        answer = b""
        # the penalty of 1 is explicit: quoting repeats words of the prompt
        generated = self.llama.generate(tokens, temp=0.0, repeat_penalty=1.0)
        for _, token in zip(range(self.max_answer_tokens), generated, strict=False):
            if self._api.llama_vocab_is_eog(self._vocabulary, token):
                break
            answer += self._piece(token)
        return answer.decode("utf-8", errors="ignore")


# ============= Search =============


@dataclass(frozen=True)
class Finding:
    """
    What is known about one clause type.

    ``unclear`` means that an answer was no list of quotes, or quoted text that is not there.
    """

    spans: tuple[Span, ...] = ()
    unclear: bool = False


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
    saved: Mapping[str, str] | None = None,
) -> Generator[Progress, None, None]:
    """
    Ask every question about every window of a contract, as the evaluation does.

    Parameters
    ----------
    questions : mapping
        Question text per clause type; the clauses are asked in this order.
    max_parts : int
        Windows to read at most, from the start of the contract.
    saved : mapping, optional
        Answers by ``prompt_key``, which are used instead of asking the model.

    Yields
    ------
    progress : Progress
        The state before every window and after every answer. Close the generator to stop early,
        so that the next search can start.
    """
    contract, known = Contract("", text, {}), saved or {}
    windows = cut_contract(contract, model.offsets(text), settings)[:max_parts]
    spans: dict[str, list[Span]] = {clause: [] for clause in questions}
    unclear: set[str] = set()
    done = 0

    def progress(part: int, waiting: bool = False) -> Progress:
        findings = {
            clause: Finding(tuple(merge_spans(found)), clause in unclear)
            for clause, found in spans.items()
        }
        total = len(windows) * len(questions)
        return Progress(part, len(windows), done, total, windows[-1].end, waiting, findings)

    for part, window in enumerate(windows, start=1):
        window_text = window.text(contract)
        prompts = {c: window_prompt(window_text, c, question) for c, question in questions.items()}
        answers = {clause: known.get(prompt_key(prompt)) for clause, prompt in prompts.items()}
        needs_model = None in answers.values()
        yield progress(part, waiting=needs_model and model.lock.locked())
        with model.lock if needs_model else nullcontext():
            for clause, prompt in prompts.items():
                answer = answers[clause]
                quotes = parse_answer(model.answer(prompt) if answer is None else answer)
                places = [locate(quote, window_text) for quote in quotes or []]
                if quotes is None or None in places:
                    unclear.add(clause)
                spans[clause] += [
                    (window.start + a, window.start + b) for a, b in filter(None, places)
                ]
                done += 1
                yield progress(part)
