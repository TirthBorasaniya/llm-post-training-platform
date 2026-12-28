"""Search a contract on a slow host: the time to expect, how much to read, and a way to stop."""

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from llmplatform.contracts.answers import ask
from llmplatform.contracts.bundle import Bundle, DemoConfig, fetch_model
from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.finder import ClauseModel, GgufModel, Progress, Speed, Stop
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import cut_contract, token_ranges

# ============= Constants =============

# what the chat template and the instruction add to the first question about a part, and what the
# template adds to each of the others
FRAME_TOKENS, TURN_TOKENS = 85, 5
# mean length of an answer of the 1.5B model on the validation contracts
ANSWER_TOKENS = 12
# every token compares itself with those in memory; with this many it takes twice as long as in the
# short trial that measures the speed of a host
DOUBLE_TIME_TOKENS = 3000
# in the validation contracts, with the tokenizer of the model
WORDS_PER_TOKEN = 0.7


# ============= Expected time =============


@dataclass(frozen=True)
class Plan:
    """
    What a search will read, and how long that should take.

    ``end`` is the character up to which the contract is read. ``reading`` and ``answering`` hold
    the seconds to read each part, and to answer all questions about it.
    """

    end: int
    reading: tuple[float, ...]
    answering: tuple[float, ...]

    @property
    def seconds(self) -> float:
        """Return the expected time of the whole search."""
        return sum(self.reading) + sum(self.answering)

    def seconds_until(self, progress: Progress) -> float:
        """Return the expected time up to a state of the search."""
        before, asked = progress.part - 1, progress.total // progress.parts
        answered = progress.done - before * asked
        seconds = sum(self.reading[:before]) + sum(self.answering[:before])
        if answered:
            seconds += self.reading[before] + self.answering[before] * answered / asked
        return seconds


class Clock:
    """Turns token counts into the seconds that one host needs for them."""

    def __init__(
        self,
        questions: Mapping[str, str],
        model: ClauseModel,
        speed: Speed,
        written: int | None = None,
    ) -> None:
        self.speed = speed
        self.written = ANSWER_TOKENS * len(questions) if written is None else written
        self.asked = sum(
            TURN_TOKENS + len(model.offsets(ask(clause, question)))
            for clause, question in questions.items()
        )

    def reading(self, tokens: int) -> float:
        """Return the time to read a part, during which the memory fills."""
        slower = 1 + tokens / 2 / DOUBLE_TIME_TOKENS
        return (FRAME_TOKENS + tokens) * self.speed.read * slower

    def answering(self, tokens: int) -> float:
        """Return the time to answer all questions about a part that is in memory."""
        slower = 1 + tokens / DOUBLE_TIME_TOKENS
        return (self.asked * self.speed.read + self.written * self.speed.write) * slower


def plan_search(
    text: str,
    questions: Mapping[str, str],
    model: ClauseModel,
    settings: WindowSection,
    max_parts: int,
    speed: Speed,
    written: int | None = None,
) -> Plan:
    """
    Return what ``finder.find_clauses`` will read with the same arguments, and the time.

    ``written`` is the number of tokens that the model writes about a part, if it is known.
    Without it, answers of average length are assumed.
    """
    offsets, clock = model.offsets(text), Clock(questions, model, speed, written)
    windows = cut_contract(Contract("", text, {}), offsets, settings)[:max_parts]
    sizes = [end - start for start, end in token_ranges(len(offsets), settings)[:max_parts]]
    return Plan(
        end=windows[-1].end,
        reading=tuple(map(clock.reading, sizes)),
        answering=tuple(map(clock.answering, sizes)),
    )


def parts_in_time(
    seconds: float,
    questions: Mapping[str, str],
    model: ClauseModel,
    settings: WindowSection,
    max_parts: int,
    speed: Speed,
) -> int:
    """Return how many full parts a host can search in a time, at least one."""
    clock = Clock(questions, model, speed)
    part = clock.reading(settings.tokens) + clock.answering(settings.tokens)
    return max(1, min(max_parts, int(seconds / part)))


class Countdown:
    """
    Turns the states of a search into the share that is done and the seconds that are left.

    The expected times are corrected by the pace of the search so far. The wait for another search
    does not count.
    """

    def __init__(self, plan: Plan, now: float) -> None:
        self.plan, self.last = plan, now
        self.worked = self.share = 0.0
        # expected and real seconds up to the newest state
        self.expected = self.real = 0.0

    def update(self, progress: Progress, now: float) -> tuple[float, float]:
        """Return the share, which never falls, and the seconds left at a point in time."""
        if not progress.waiting:
            self.worked += now - self.last
        self.last = now
        expected = self.plan.seconds_until(progress)
        if expected > self.expected:
            self.expected, self.real = expected, self.worked
        pace = self.real / self.expected if self.expected else 1.0
        after_next = replace(progress, done=min(progress.done + 1, progress.total))
        left = max(
            pace * (self.plan.seconds - self.expected) - (self.worked - self.real),
            # an answer that takes longer than expected does not use up the time of the others
            pace * (self.plan.seconds - self.plan.seconds_until(after_next)),
        )
        if self.worked:
            self.share = max(self.share, self.worked / (self.worked + left))
        return self.share, left


# ============= Host =============


@dataclass(frozen=True)
class Host:
    """The loaded model, its speed on this machine, and the parts of a contract it may read."""

    model: ClauseModel
    speed: Speed
    parts: int

    def plan(
        self,
        text: str,
        questions: Mapping[str, str],
        settings: WindowSection,
        written: int | None = None,
    ) -> Plan:
        """Return the plan of a search on this machine."""
        return plan_search(text, questions, self.model, settings, self.parts, self.speed, written)

    def words(self, settings: WindowSection) -> int:
        """Return about how many words of a contract this machine may read."""
        tokens = settings.tokens + (self.parts - 1) * (settings.tokens - settings.overlap)
        return round(tokens * WORDS_PER_TOKEN)


def load_host(source: str, bundle: Bundle, settings: DemoConfig, threads: int, cache: Path) -> Host:
    """Load the model and measure how fast it is here, which decides how much it may read."""
    path = fetch_model(source, bundle, cache)
    model = GgufModel(path, bundle.context_tokens, bundle.max_answer_tokens, threads)
    speed = model.measure_speed()
    common = {clause: bundle.questions[clause] for clause in bundle.common}
    seconds = 60 * settings.max_minutes
    parts = parts_in_time(seconds, common, model, bundle.windows, settings.max_parts, speed)
    return Host(model, speed, parts)


# ============= Search =============


class LiveSearch:
    """
    A search in a thread of its own, so that a page can redraw and be stopped while a model works.

    Parameters
    ----------
    search : callable
        Starts ``finder.find_clauses`` with the function that it asks whether to stop.
    """

    def __init__(self, search: Callable[[Stop], Iterable[Progress]]) -> None:
        self.progress: Progress | None = None
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, args=(search,), daemon=True)
        self._thread.start()

    def _run(self, search: Callable[[Stop], Iterable[Progress]]) -> None:
        try:
            for progress in search(self._stop.is_set):
                self.progress = progress
        except Exception as error:
            self.error = error

    def ended(self, timeout: float) -> bool:
        """Return whether the search has ended, after waiting for it for some seconds."""
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def stop(self) -> None:
        """End the search before its next batch or word; the turn of the model then passes on."""
        self._stop.set()
