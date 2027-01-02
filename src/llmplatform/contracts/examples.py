"""Build SFT, GRPO, and probe examples from windows. Sampling here never applies to evaluation."""

import functools
import random
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

from llmplatform.contracts.answers import ask, format_answer, window_prompt
from llmplatform.contracts.config import TrainingSection
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import Window, is_cut, spans_inside

Messages = list[dict[str, str]]

# ============= Constants =============

# upper bounds on what the chat template adds: role markers per message, and a system message
MESSAGE_TOKENS = 8
SYSTEM_TOKENS = 32
# prompts of GRPO: half of them with the clause, and near the mix of real windows
GRPO_FILE, GRPO_REAL_FILE = "contracts_grpo.jsonl", "contracts_grpo_real.jsonl"


# ============= Cases =============


@dataclass(frozen=True)
class Case:
    """One question about one window; ``hard`` is an absent case whose contract has the clause."""

    window: Window
    clause: str
    marked: tuple[Span, ...]
    hard: bool = False

    def identity(self) -> str:
        """Return a stable id."""
        return f"{self.window.title}#{self.window.index}#{self.clause}"


def title_of(identity: str) -> str:
    """Return the contract that the id of a case names."""
    return identity.rsplit("#", 2)[0]


def list_cases(contracts: Sequence[Contract], windows: Mapping[str, list[Window]]) -> list[Case]:
    """
    Return every usable question and window pair.

    Pairs whose window cuts through a marked span are left out, because neither "present" nor
    "absent" would be right. The overlap puts nearly every such span whole into the next window.
    """
    cases = []
    for contract in contracts:
        for window in windows[contract.title]:
            for clause, spans in contract.clauses.items():
                if is_cut(spans, window):
                    continue
                inside = tuple(spans_inside(spans, window))
                cases.append(Case(window, clause, inside, hard=bool(spans) and not inside))
    return cases


def balance_cases(
    cases: Sequence[Case], absent_per_present: float, hard_share: float, seed: int
) -> list[Case]:
    """
    Keep all present cases and draw absent ones per clause.

    Every clause gets the same ratio, so the clause name alone says nothing about the answer. The
    configured share of absent cases comes from contracts that have the clause elsewhere; when one
    kind runs out the other fills the gap.
    """
    rng = random.Random(seed)
    by_clause: dict[str, dict[str, list[Case]]] = defaultdict(lambda: defaultdict(list))
    for case in cases:
        kind = "present" if case.marked else "hard" if case.hard else "easy"
        by_clause[case.clause][kind].append(case)
    chosen: list[Case] = []
    for clause in sorted(by_clause):
        kinds = by_clause[clause]
        chosen.extend(kinds["present"])
        wanted = round(len(kinds["present"]) * absent_per_present)
        hard, easy = list(kinds["hard"]), list(kinds["easy"])
        rng.shuffle(hard)
        rng.shuffle(easy)
        n_hard = max(min(round(wanted * hard_share), len(hard)), wanted - len(easy))
        chosen.extend(hard[:n_hard])
        chosen.extend(easy[: wanted - min(n_hard, len(hard))])
    rng.shuffle(chosen)
    return chosen


# ============= Rows =============


class RowBuilder:
    """Turns cases into dataset rows and drops those over the token limit."""

    def __init__(
        self,
        contracts: Sequence[Contract],
        questions: Mapping[str, str],
        count_tokens: Callable[[str], int],
        settings: TrainingSection,
    ) -> None:
        self.contracts = {contract.title: contract for contract in contracts}
        self.questions = questions
        # a window and a question occur in many examples, so each text is counted once
        self.count_tokens = functools.lru_cache(maxsize=None)(count_tokens)
        self.settings = settings
        self.dropped: dict[str, int] = defaultdict(int)

    def _window_text(self, case: Case) -> str:
        return case.window.text(self.contracts[case.window.title])

    def _user(self, case: Case) -> dict[str, str]:
        content = window_prompt(self._window_text(case), case.clause, self.questions[case.clause])
        return {"role": "user", "content": content}

    def _assistant(self, case: Case) -> dict[str, str]:
        text = self._window_text(case)
        return {
            "role": "assistant",
            "content": format_answer([text[start:end] for start, end in case.marked]),
        }

    def _turn_tokens(self, case: Case, o_window: bool) -> int:
        """Return the tokens of a question and its answer, counted by part and rounded up."""
        answer = self.count_tokens(self._assistant(case)["content"])
        question = self.questions[case.clause]
        if not o_window:
            return self.count_tokens(ask(case.clause, question)) + answer + 2 * MESSAGE_TOKENS
        frame = self.count_tokens(window_prompt("", case.clause, question))
        window = self.count_tokens(self._window_text(case))
        return SYSTEM_TOKENS + frame + window + answer + 2 * MESSAGE_TOKENS

    def single(self, cases: Sequence[Case]) -> list[dict[str, Any]]:
        """Return one prompt and completion per question."""
        rows = []
        for case in cases:
            if self._turn_tokens(case, True) > self.settings.max_example_tokens.single:
                self.dropped["single"] += 1
                continue
            rows.append(
                {
                    "id": case.identity(),
                    "prompt": [self._user(case)],
                    "completion": [self._assistant(case)],
                }
            )
        return rows

    def shared(self, cases: Sequence[Case]) -> list[dict[str, Any]]:
        """
        Return one conversation per window with several questions, covering the same cases.

        Only the first question repeats the window, so the same decisions need fewer tokens.
        """
        by_window: dict[tuple[str, int], list[Case]] = defaultdict(list)
        for case in cases:
            by_window[(case.window.title, case.window.index)].append(case)
        size = self.settings.questions_per_window
        rows = []
        for (title, index), group in by_window.items():
            for part in range(0, len(group), size):
                messages: Messages = []
                used = 0
                for case in group[part : part + size]:
                    tokens = self._turn_tokens(case, not messages)
                    if used + tokens > self.settings.max_example_tokens.shared:
                        self.dropped["shared"] += 1
                        continue
                    used += tokens
                    question = ask(case.clause, self.questions[case.clause])
                    first = self._user(case) if not messages else None
                    messages += [
                        first or {"role": "user", "content": question},
                        self._assistant(case),
                    ]
                if messages:
                    rows.append({"id": f"{title}#{index}#{part // size}", "messages": messages})
        return rows

    def reward_rows(self, cases: Sequence[Case]) -> list[dict[str, Any]]:
        """Return prompts with the window text and marked spans that the reward needs."""
        rows = []
        for case in cases:
            answer = self._assistant(case)["content"]
            if self.count_tokens(answer) >= self.settings.max_answer_tokens:
                self.dropped["reward"] += 1
                continue
            rows.append(
                {
                    "id": case.identity(),
                    "clause": case.clause,
                    "prompt": [self._user(case)],
                    "window": self._window_text(case),
                    "marked": [list(span) for span in case.marked],
                }
            )
        return rows


def draw_mix(cases: Sequence[Case], present: int, absent: int, seed: int) -> list[Case]:
    """Return a seeded sample with the given numbers of present and absent cases, shuffled."""
    rng = random.Random(seed)
    groups = ([c for c in cases if c.marked], [c for c in cases if not c.marked])
    chosen = [
        case
        for group, count in zip(groups, (present, absent), strict=True)
        for case in rng.sample(group, min(count, len(group)))
    ]
    rng.shuffle(chosen)
    return chosen


def build_rows(
    train: Sequence[Case], validation: Sequence[Case], builder: RowBuilder
) -> dict[str, list[dict[str, Any]]]:
    """
    Return the rows of every training file, keyed by file name.

    The files with ``real`` in their name take windows without a clause as they occur, instead of
    balancing them per clause.
    """
    settings = builder.settings
    sft = balance_cases(
        train, settings.absent_per_present, settings.hard_absent_share, settings.seed
    )
    even = balance_cases(train, 1.0, settings.hard_absent_share, settings.seed + 1)
    present = round(settings.grpo_prompts * settings.grpo_present_share)
    fewer = round(settings.grpo_prompts * settings.grpo_real_present_share)
    return {
        "contracts_sft.jsonl": builder.single(sft),
        "contracts_sft_shared.jsonl": builder.shared(sft),
        GRPO_FILE: builder.reward_rows(
            draw_mix(even, present, settings.grpo_prompts - present, settings.seed + 2)
        ),
        "contracts_probe.jsonl": builder.reward_rows(
            draw_mix(validation, settings.probe_present, settings.probe_absent, settings.seed + 3)
        ),
        GRPO_REAL_FILE: builder.reward_rows(
            draw_mix(train, fewer, settings.grpo_prompts - fewer, settings.seed + 4)
        ),
        "contracts_probe_real.jsonl": builder.reward_rows(
            draw_mix(
                validation, settings.probe_present, settings.probe_real_absent, settings.seed + 5
            )
        ),
    }


@dataclass(frozen=True)
class PromptMix:
    """
    How the prompts of a GRPO file are drawn.

    Without ``hard_share``, windows without the clause are drawn as they occur. With it, every
    clause type has as many of them as windows with the clause, and this share of them comes from
    contracts that have the clause elsewhere.
    """

    present_share: float
    hard_share: float | None


def prompt_mix(file: str, settings: TrainingSection) -> PromptMix:
    """Return how ``build_rows`` draws the prompts of a GRPO file."""
    return {
        GRPO_FILE: PromptMix(settings.grpo_present_share, settings.hard_absent_share),
        GRPO_REAL_FILE: PromptMix(settings.grpo_real_present_share, None),
    }[PurePath(file).name]
