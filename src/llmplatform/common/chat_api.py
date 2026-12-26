"""Requests to a hosted OpenAI-compatible chat endpoint, with bounded retries."""

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# ============= Constants =============

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
MAX_BACKOFF_SECONDS = 60.0


# ============= Request =============


def post_chat(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    body: Mapping[str, Any],
    max_retries: int,
    sleep: Callable[[float], None] = time.sleep,
    on_no_response: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Send one chat request and return the decoded response.

    Rate limits, server errors, and connection failures are retried with exponential backoff, or
    after the time the server names. Any other status raises ``RuntimeError`` at once.

    Parameters
    ----------
    on_no_response : callable, optional
        Called when a request ends without a response. It may have been processed and billed.
    """
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(max_retries + 1):
        delay = min(2.0**attempt, MAX_BACKOFF_SECONDS)
        try:
            response = client.post(url, json=body, headers=headers)
        except httpx.TransportError as exc:
            logger.warning("chat request got no response", extra={"error": type(exc).__name__})
            if on_no_response:
                on_no_response()
        else:
            if response.status_code == 200:
                return dict(response.json())
            if response.status_code not in RETRYABLE_STATUS:
                raise RuntimeError(
                    f"chat request failed with status {response.status_code}: {response.text[:200]}"
                )
            retry_after = response.headers.get("retry-after")
            delay = float(retry_after) if retry_after else delay
            logger.warning("chat request is retried", extra={"status": response.status_code})
        if attempt < max_retries:
            sleep(delay)
    raise RuntimeError(f"chat request failed after {max_retries + 1} attempts")
