"""Tests for request pacing under per-minute and per-day limits."""

import pytest

from llmplatform.common.rate_limit import DailyLimitReachedError, RateLimiter, RateLimits

pytestmark = pytest.mark.unit

LIMITS = RateLimits(
    context_tokens=65_000,
    requests_per_minute=5,
    tokens_per_minute=30_000,
    tokens_per_day=100_000,
)


class Clock:
    """A clock that only moves when something sleeps."""

    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def limiter(clock: Clock, history: list[tuple[float, int]] | None = None) -> RateLimiter:
    return RateLimiter(LIMITS, history or [], clock.time, clock.sleep)


def test_a_request_can_be_no_larger_than_the_smallest_limit() -> None:
    assert LIMITS.largest_request == 30_000
    assert LIMITS.model_copy(update={"context_tokens": 20_000}).largest_request == 20_000


def test_tokens_of_the_last_minute_are_waited_out() -> None:
    clock = Clock()
    pace = limiter(clock)
    pace.acquire(25_000)
    pace.finish(25_000, 14_000)
    pace.acquire(16_000)  # 14,000 used and 16,000 reserved fit exactly
    pace.finish(16_000, 16_000)
    assert clock.now == 1_000_000.0
    pace.acquire(20_000)
    assert clock.now == pytest.approx(1_000_060.0)


def test_only_five_requests_start_in_a_minute() -> None:
    clock = Clock()
    pace = limiter(clock)
    for _ in range(6):
        pace.acquire(100)
        pace.finish(100, 100)
    assert clock.now == pytest.approx(1_000_060.0)


def test_the_daily_limit_ends_the_run_and_names_the_time_to_continue() -> None:
    clock = Clock()
    history = [(clock.now - 80_000, 50_000), (clock.now - 70_000, 45_000)]
    with pytest.raises(DailyLimitReachedError) as caught:
        limiter(clock, history).acquire(10_000)
    # the oldest request leaves the 24-hour window first
    assert caught.value.ready_at == pytest.approx(clock.now - 80_000 + 86_400)
    assert clock.now == 1_000_000.0


def test_a_short_wait_for_the_daily_limit_is_slept() -> None:
    """The next day's run follows the pace of the day before, a minute at a time."""
    clock = Clock()
    pace = limiter(clock, [(clock.now - 86_400 + 60, 95_000)])
    pace.acquire(10_000)
    assert clock.now == pytest.approx(1_000_060.0)


def test_requests_older_than_a_day_do_not_count() -> None:
    clock = Clock()
    limiter(clock, [(clock.now - 86_401, 100_000)]).acquire(30_000)
    assert clock.now == 1_000_000.0


def test_a_request_over_the_limit_is_refused_at_once() -> None:
    with pytest.raises(ValueError, match="30,000"):
        limiter(Clock()).acquire(30_001)
