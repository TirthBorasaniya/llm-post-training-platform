"""Measure contracts per minute, and switch and roll back the release while contracts are served."""

import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from llmplatform.bench.agent_bench import flush_cache
from llmplatform.bench.client import percentile
from llmplatform.common.loopback import http_client
from llmplatform.common.server_client import ClientPool, Poster
from llmplatform.contracts.confidence import read_answers
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.predict import (
    REQUEST_TIMEOUT_SECONDS,
    questions_of,
    server_answerer,
)
from llmplatform.contracts.release_config import LoadSection
from llmplatform.contracts.releases import Release, ReleaseError, ReleaseStore
from llmplatform.contracts.source import Contract

# ============= Constants =============

SECONDS_PER_MINUTE = 60.0
OK = 200


# ============= Adapters on a server =============


class AdapterServer:
    """
    Loads the adapters of releases into a running vLLM server.

    Every release has its own adapter name. A new release is loaded next to the old one, then the
    store switches, so requests that are under way finish on the release they started with.
    """

    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.client = client or http_client(timeout=REQUEST_TIMEOUT_SECONDS)

    def loaded(self) -> dict[str, str]:
        """Return the path of every loaded model by name."""
        response = self.client.get(f"{self.base_url}/models")
        response.raise_for_status()
        return {card["id"]: card["root"] for card in response.json()["data"]}

    def _post(self, route: str, body: Mapping[str, Any]) -> None:
        response = self.client.post(f"{self.base_url}/{route}", json=body)
        if response.status_code != OK:
            raise RuntimeError(f"{route} of {body['lora_name']} failed: {response.text}")

    def ensure(self, release: Release) -> None:
        """Load the adapter of a release unless the server has it."""
        path = self.loaded().get(release.name)
        if path is None:
            body = {"lora_name": release.name, "lora_path": str(release.adapter)}
            self._post("load_lora_adapter", body)
        elif path != str(release.adapter):
            raise RuntimeError(f"the server has another adapter as {release.name}: {path}")

    def restore(self, store: ReleaseStore) -> None:
        """Load the release in use and the one before it, for a server that has just started."""
        for release in (store.current(), store.previous()):
            if release is not None:
                self.ensure(release)

    def switch(self, store: ReleaseStore, name: str) -> Release:
        """Load a release, put it in use, and unload releases that no rollback can reach."""
        self.ensure(store.load(name))
        release = store.activate(name)
        self._unload_unreachable(store)
        return release

    def rollback(self, store: ReleaseStore) -> Release:
        """Return to the earlier release, which is still loaded."""
        previous = store.previous()
        if previous is None:
            raise ReleaseError("there is no earlier release to roll back to")
        return self.switch(store, previous.name)

    def _unload_unreachable(self, store: ReleaseStore) -> None:
        keep = {item.name for item in (store.current(), store.previous()) if item is not None}
        for name in set(self.loaded()) & set(store.names()) - keep:
            self._post("unload_lora_adapter", {"lora_name": name})


# ============= Service =============


@dataclass
class ContractAnswer:
    """Outcome of one contract: which release answered, how long it took, and the answers."""

    release: str
    started: float
    seconds: float
    answers: int = 0
    handed_off: int = 0
    texts: list[str] = field(default_factory=list)
    error: str | None = None


class ContractService:
    """
    Answers all clause questions of a contract with the release in use.

    The release is read once per contract, so adapter, confidence, and threshold always belong
    together. Uncertain answers are counted; the large model is not called. A request without an
    answer is not repeated, because the load test counts it as a failure.
    """

    def __init__(
        self,
        data: EvaluationSet,
        store: ReleaseStore,
        base_url: str,
        max_new_tokens: int,
        concurrency: int,
        client: Poster | None = None,
    ) -> None:
        self.data = data
        self.store = store
        self.base_url = base_url.rstrip("/")
        self.max_new_tokens = max_new_tokens
        self.concurrency = concurrency
        self.client = client or ClientPool(REQUEST_TIMEOUT_SECONDS)
        self._lock = threading.Lock()

    def flush(self) -> None:
        """Empty the prefix cache, so that a run does not profit from the one before."""
        flush_cache("vllm", self.base_url.removesuffix("/v1"), self.client)

    def answer(self, contract: Contract) -> ContractAnswer:
        """Answer one contract; an error is recorded and not raised."""
        with self._lock:
            release, started = self.store.current(), time.monotonic()
        if release is None:
            raise ReleaseError("no release is in use")
        result = ContractAnswer(release.name, started, 0.0)
        try:
            rows = self._ask(contract, release)
            answers = read_answers(replace(self.data, contracts=[contract]), rows)
            unsure = release.confidence.confidence(answers) < release.threshold
            result.answers, result.handed_off = len(rows), int(unsure.sum())
            result.texts = [row["answer"] for row in rows]
        except (httpx.HTTPError, RuntimeError) as error:
            result.error = str(error)
        result.seconds = time.monotonic() - started
        return result

    def _ask(self, contract: Contract, release: Release) -> list[dict[str, Any]]:
        items = list(questions_of([contract], self.data.windows, self.data.questions))
        answerer = server_answerer(
            self.base_url, release.name, self.max_new_tokens, self.concurrency, self.client
        )
        found = answerer([prompt for _, _, prompt in items])
        return [
            {
                "title": window.title,
                "window": window.index,
                "start": window.start,
                "end": window.end,
                "clause": clause,
                **answer,
            }
            for (window, clause, _), answer in zip(items, found, strict=True)
        ]


# ============= Load =============


def summarize_answers(rows: Sequence[ContractAnswer], elapsed: float) -> dict[str, Any]:
    """Return rate, latency, failures, and the hand-off share of served contracts."""
    good = [row for row in rows if row.error is None]
    seconds = [row.seconds for row in good]
    answers = sum(row.answers for row in good)
    return {
        "contracts": len(rows),
        "failed": len(rows) - len(good),
        "seconds": elapsed,
        "contracts_per_minute": len(good) / elapsed * SECONDS_PER_MINUTE,
        "answers_per_second": answers / elapsed,
        "p50_seconds": percentile(seconds, 50),
        "p95_seconds": percentile(seconds, 95),
        "handed_off": sum(row.handed_off for row in good) / answers if answers else None,
    }


def run_level(service: ContractService, workers: int) -> dict[str, Any]:
    """Serve every contract once, ``workers`` at a time, from an empty prefix cache."""
    service.flush()
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(service.answer, service.data.contracts))
    elapsed = time.monotonic() - started
    return {"concurrent_contracts": workers, **summarize_answers(rows, elapsed)}


def rate_within(levels: Sequence[Mapping[str, Any]], limit_seconds: float) -> float | None:
    """Return the highest rate of a level without failures whose p95 is within the limit."""
    rates = [
        float(level["contracts_per_minute"])
        for level in levels
        if not level["failed"]
        and level["p95_seconds"] is not None
        and level["p95_seconds"] <= limit_seconds
    ]
    return max(rates, default=None)


# ============= Switch under load =============


def run_switch_test(
    service: ContractService,
    serving: AdapterServer,
    next_name: str,
    workers: int,
    probe: Contract,
) -> dict[str, Any]:
    """
    Switch to another release and back while every contract is served once.

    The switch comes after a third of the contracts and the rollback after two thirds. ``probe``
    is answered before and after, which shows whether the rollback brings back the same answers.
    """
    store = service.store
    service.flush()
    before = service.answer(probe)
    contracts = service.data.contracts
    actions: dict[int, tuple[str, Callable[[], Release]]] = {
        len(contracts) // 3: ("switch", lambda: serving.switch(store, next_name)),
        2 * len(contracts) // 3: ("rollback", lambda: serving.rollback(store)),
    }
    timing: dict[str, float] = {}
    rows = []
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(service.answer, contract) for contract in contracts]
        for count, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if count in actions:
                name, action = actions[count]
                begun = time.monotonic()
                action()
                timing[f"{name}_seconds"] = time.monotonic() - begun
                timing[f"{name}_at"] = time.monotonic()
    elapsed = time.monotonic() - started
    after = service.answer(probe)
    rows.sort(key=lambda row: row.started)
    last_old = max(
        (
            row.started + row.seconds
            for row in rows
            if row.release == before.release and row.started < timing["switch_at"]
        ),
        default=timing["switch_at"],
    )
    pairs = list(zip(before.texts, after.texts, strict=False))
    return {
        "concurrent_contracts": workers,
        **summarize_answers(rows, elapsed),
        "contracts_by_release": dict(Counter(row.release for row in rows)),
        "switch_seconds": timing["switch_seconds"],
        "rollback_seconds": timing["rollback_seconds"],
        # how long contracts that started on the old release still ran after the switch
        "old_release_busy_seconds": max(0.0, last_old - timing["switch_at"]),
        "same_answers_after_rollback": (
            sum(a == b for a, b in pairs) / len(pairs) if pairs else None
        ),
        "timeline": [
            {
                "release": row.release,
                "started": row.started - started,
                "seconds": row.seconds,
                "failed": row.error is not None,
            }
            for row in rows
        ],
    }


def load_report(
    service: ContractService,
    serving: AdapterServer,
    release: str,
    next_name: str,
    settings: LoadSection,
) -> dict[str, Any]:
    """Run every load level on one release, then the switch to another one and back."""
    serving.switch(service.store, release)
    levels = [run_level(service, workers) for workers in settings.concurrent_contracts]
    probe = service.data.contracts[0]
    return {
        "release": release,
        "next_release": next_name,
        "requests_per_contract": service.concurrency,
        "levels": levels,
        "p95_limit_seconds": settings.p95_limit_seconds,
        "contracts_per_minute_within_limit": rate_within(levels, settings.p95_limit_seconds),
        "switch": run_switch_test(service, serving, next_name, settings.switch_contracts, probe),
    }
