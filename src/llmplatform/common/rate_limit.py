"""Pace requests under a provider's per-minute and per-day limits."""

import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

# ============= Constants =============

MINUTE_SECONDS = 60.0
DAY_SECONDS = 86_400.0
# a longer wait for the daily limit ends the run instead
LONGEST_WAIT_SECONDS = 900.0
POLL_SECONDS = 1.0


# ============= Models =============


class RateLimits(BaseModel):
    """Limits of one model at one provider. A request counts with its input and largest answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    context_tokens: int
    requests_per_minute: int
    tokens_per_minute: int
    tokens_per_day: int

    @property
    def largest_request(self) -> int:
        """Return the tokens one request may reserve; more than a minute's worth never passes."""
        return min(self.context_tokens, self.tokens_per_minute, self.tokens_per_day)


class DailyLimitReachedError(RuntimeError):
    """The daily limit leaves no room for the next request before ``ready_at``."""

    def __init__(self, ready_at: float) -> None:
        self.ready_at = ready_at
        moment = datetime.fromtimestamp(ready_at, UTC).astimezone()
        super().__init__(
            f"daily token limit reached; run the same command after {moment:%Y-%m-%d %H:%M %Z}"
        )


# ============= Limiter =============


class RateLimiter:
    """
    Delay requests until they fit.

    Usage is counted over the last 60 seconds and the last 24 hours. That is never looser than a
    provider's own count, whether it refills steadily or resets at fixed times.

    Parameters
    ----------
    history : iterable of (float, int)
        End time and tokens of earlier requests, so that a new process knows the day's usage.
    """

    def __init__(
        self,
        limits: RateLimits,
        history: Iterable[tuple[float, int]],
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.limits = limits
        self._used = sorted(history)
        self._open: list[int] = []
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()

    def acquire(self, tokens: int) -> None:
        """Wait until a request that reserves ``tokens`` fits, and reserve it."""
        if tokens > self.limits.largest_request:
            raise ValueError(
                f"a request of {tokens:,} tokens exceeds the limit of "
                f"{self.limits.largest_request:,}"
            )
        while True:
            with self._lock:
                wait = self._wait(tokens)
                if wait <= 0:
                    self._open.append(tokens)
                    return
            self._sleep(wait)

    def finish(self, reserved: int, used: int) -> None:
        """Replace a reservation by the tokens the request used."""
        with self._lock:
            self._open.remove(reserved)
            self._used.append((self._clock(), used))

    def _wait(self, tokens: int) -> float:
        now, limits = self._clock(), self.limits
        self._used = [item for item in self._used if item[0] > now - DAY_SECONDS]
        reserved = sum(self._open) + tokens
        day = self._until_fits(now, DAY_SECONDS, limits.tokens_per_day - reserved)
        if day > LONGEST_WAIT_SECONDS:
            raise DailyLimitReachedError(now + day)
        minute = self._until_fits(now, MINUTE_SECONDS, limits.tokens_per_minute - reserved)
        started = [when for when, _ in self._used if when > now - MINUTE_SECONDS]
        excess = len(started) + len(self._open) + 1 - limits.requests_per_minute
        requests = 0.0
        if excess > 0:
            requests = (
                started[excess - 1] + MINUTE_SECONDS - now
                if excess <= len(started)
                else POLL_SECONDS
            )
        return max(day, minute, requests)

    def _until_fits(self, now: float, window: float, room: int) -> float:
        """Return the seconds until the usage inside ``window`` is at most ``room``."""
        recent = [item for item in self._used if item[0] > now - window]
        total = sum(tokens for _, tokens in recent)
        if total <= room:
            return 0.0
        for when, tokens in recent:
            total -= tokens
            if total <= room:
                return when + window - now
        # requests in flight hold the rest
        return POLL_SECONDS
