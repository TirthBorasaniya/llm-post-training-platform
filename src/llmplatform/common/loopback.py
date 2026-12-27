"""Reach servers on this machine directly when the environment sends HTTP through a proxy."""

import os
from collections.abc import MutableMapping
from typing import Any

import httpx

# ============= Constants =============

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
# programs differ in which of the two they read
NO_PROXY_VARIABLES = ("no_proxy", "NO_PROXY")


# ============= Clients =============


def http_client(**options: Any) -> httpx.Client:
    """
    Return a client that never uses a proxy for this machine.

    Other hosts go through the proxy of the environment, which downloads may need. For requests
    from many threads, use ``server_client.ClientPool``.
    """
    return httpx.Client(mounts=dict.fromkeys(_loopback_patterns()), **options)


def async_http_client(**options: Any) -> httpx.AsyncClient:
    """Return the asynchronous form of ``http_client``."""
    return httpx.AsyncClient(mounts=dict.fromkeys(_loopback_patterns()), **options)


def _loopback_patterns() -> list[str]:
    return [f"all://[{host}]" if ":" in host else f"all://{host}" for host in LOOPBACK_HOSTS]


# ============= Environment =============


def exempt_loopback(environment: MutableMapping[str, str] = os.environ) -> None:
    """
    Add this machine to the proxy exceptions of an environment, for programs that are started.

    A variable that is not set takes over the exceptions of the other one, because it would hide
    them from programs that read both.
    """
    values = {name: environment.get(name, "") for name in NO_PROXY_VARIABLES}
    for name, other in zip(NO_PROXY_VARIABLES, reversed(NO_PROXY_VARIABLES), strict=True):
        hosts = [host.strip() for host in (values[name] or values[other]).split(",")]
        hosts = [host for host in hosts if host]
        environment[name] = ",".join(
            [*hosts, *(host for host in LOOPBACK_HOSTS if host not in hosts)]
        )
