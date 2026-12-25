"""Cut contracts into overlapping token windows and carry spans between contract and window."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.source import Contract, Span

# ============= Models =============


@dataclass(frozen=True)
class Window:
    """A slice of one contract as character offsets."""

    title: str
    index: int
    start: int
    end: int

    def text(self, contract: Contract) -> str:
        """Return the window's text."""
        return contract.text[self.start : self.end]


# ============= Cutting =============


def token_ranges(count: int, settings: WindowSection) -> list[tuple[int, int]]:
    """Return half-open token ranges that cover ``count`` tokens with the configured overlap."""
    ranges = []
    start = 0
    while True:
        end = min(start + settings.tokens, count)
        ranges.append((start, end))
        if end >= count:
            return ranges
        start += settings.tokens - settings.overlap


def cut_contract(
    contract: Contract, offsets: Sequence[tuple[int, int]], settings: WindowSection
) -> list[Window]:
    """
    Cut a contract at token boundaries.

    Parameters
    ----------
    contract : Contract
        The contract.
    offsets : sequence of (int, int)
        Character range of every token, in order.
    settings : WindowSection
        Window length and overlap in tokens.

    Returns
    -------
    window_list : list[Window]
        Windows that together cover the whole text.
    """
    if not offsets:
        return [Window(contract.title, 0, 0, len(contract.text))]
    ranges = token_ranges(len(offsets), settings)
    windows = []
    for index, (first, last) in enumerate(ranges):
        # the outer windows also take text the tokenizer skipped at either end
        start = 0 if index == 0 else offsets[first][0]
        end = len(contract.text) if index == len(ranges) - 1 else offsets[last - 1][1]
        windows.append(Window(contract.title, index, start, end))
    return windows


def cut_all(
    contracts: Sequence[Contract], tokenizer: Any, settings: WindowSection
) -> dict[str, list[Window]]:
    """Cut every contract with a fast tokenizer that reports character offsets."""
    encoded = tokenizer(
        [contract.text for contract in contracts],
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    return {
        contract.title: cut_contract(contract, offsets, settings)
        for contract, offsets in zip(contracts, encoded["offset_mapping"], strict=True)
    }


# ============= Spans =============


def spans_inside(spans: Sequence[Span], window: Window) -> list[Span]:
    """Return the spans that lie fully in a window, relative to its start."""
    return [
        (start - window.start, end - window.start)
        for start, end in spans
        if start >= window.start and end <= window.end
    ]


def is_cut(spans: Sequence[Span], window: Window) -> bool:
    """Return whether a window holds part of a span but not all of it."""
    return any(
        start < window.end
        and end > window.start
        and not (start >= window.start and end <= window.end)
        for start, end in spans
    )


def merge_spans(spans: Sequence[Span]) -> list[Span]:
    """Join spans that share text, such as one clause found in two overlapping windows."""
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged
