"""Send requests to a model server from many threads, and go on when a connection fails."""

import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from llmplatform.common.loopback import http_client

logger = logging.getLogger(__name__)

# ============= Constants =============

# servers close a connection after 5 idle seconds, and a request sent at that moment would be lost
IDLE_SECONDS = 2.0
FIRST_WAIT_SECONDS = 0.5
LONGEST_WAIT_SECONDS = 16.0
# a server that gives nobody an answer for this long is gone
PATIENCE_SECONDS = 120.0
# more failed requests than both of these mean that the server is not sound
FAILED_REQUESTS = 200
FAILED_SHARE = 0.05
# no answer arrived; other errors of httpx are mistakes in the request
NO_ANSWER = (httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException)


class Poster(Protocol):
    """The part of ``httpx.Client`` that sends a request with a JSON body."""

    def post(self, url: str, *, json: Any = None) -> httpx.Response:
        """Send ``json`` to ``url`` and return the response."""
        ...


class ServerFailureError(RuntimeError):
    """Raised when a job cannot go on because its server gives no answers."""


# ============= Clients =============


class ClientPool:
    """
    HTTP clients for requests from many threads, each used by one thread at a time.

    Threads must not share an ``httpx.Client``. Whenever one of them sends a request, the client
    closes connections that look idle, and a connection that it has just given to another thread
    still does. That thread then reads from a closed socket.
    """

    def __init__(self, timeout: float) -> None:
        self._timeout = timeout
        # loading the certificates takes longer than the rest of a client
        self._certificates = httpx.create_ssl_context()
        self._free: list[httpx.Client] = []

    def post(self, url: str, *, json: Any = None) -> httpx.Response:
        """Send a request with a client that no other thread is using."""
        try:
            client = self._free.pop()
        except IndexError:
            client = http_client(
                timeout=self._timeout,
                limits=httpx.Limits(keepalive_expiry=IDLE_SECONDS),
                verify=self._certificates,
            )
        try:
            return client.post(url, json=json)
        finally:
            self._free.append(client)


class RetryingClient:
    """
    Repeats requests that get no answer, for a job that needs all of them.

    A request is repeated when its connection fails, when it times out, or when the server reports
    an error of its own (5xx), after waits that double. Everything else is returned as it is. The
    server would only repeat a refusal (4xx), and an answer of the model counts even if it is wrong.

    ``ServerFailureError`` ends the job when no request got an answer for ``PATIENCE_SECONDS``, or
    when more than ``FAILED_REQUESTS`` and more than ``FAILED_SHARE`` of all requests failed. From
    then on every request raises it at once.

    Parameters
    ----------
    timeout : float
        Seconds until a request without an answer has failed.
    client : Poster, optional
        Sends the requests; by default a ``ClientPool``.
    """

    def __init__(
        self,
        timeout: float,
        client: Poster | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or ClientPool(timeout)
        self._sleep = sleep
        self._clock = clock
        self._lock = threading.Lock()
        self._requests = 0
        self._failed = 0
        self._last_answer = float("-inf")
        self._verdict: str | None = None

    def post(self, url: str, *, json: Any = None) -> httpx.Response:
        """Return the answer to a request, which is sent again as long as there is none."""
        with self._lock:
            self._requests += 1
        failing_since: float | None = None
        wait = FIRST_WAIT_SECONDS
        while self._verdict is None:
            try:
                response = self._client.post(url, json=json)
            except NO_ANSWER as error:
                problem = f"{type(error).__name__}: {error}"
            else:
                if not response.is_server_error:
                    with self._lock:
                        self._last_answer = self._clock()
                    return response
                problem = f"status {response.status_code}: {response.text[:200]}"
            if failing_since is None:
                failing_since = self._clock()
                logger.warning("request got no answer, repeating it", extra={"problem": problem})
                with self._lock:
                    self._failed += 1
            self._judge(failing_since, problem)
            if self._verdict is None:
                self._sleep(wait)
                wait = min(2 * wait, LONGEST_WAIT_SECONDS)
        raise ServerFailureError(self._verdict)

    def _judge(self, failing_since: float, problem: str) -> None:
        """Decide whether the job can go on; a request that others overtake is no reason to stop."""
        with self._lock:
            silence = self._clock() - max(failing_since, self._last_answer)
            if silence >= PATIENCE_SECONDS:
                self._verdict = f"no request got an answer for {silence:.0f} s; {problem}"
            elif self._failed > max(FAILED_REQUESTS, FAILED_SHARE * self._requests):
                self._verdict = f"{self._failed} of {self._requests} requests failed; {problem}"
