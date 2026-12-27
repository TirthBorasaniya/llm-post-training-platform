"""Tests for release folders, the switch between releases, and the load test."""

import json
import os
import random
import signal
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, write_json
from llmplatform.contracts.confidence import ConfidenceModel
from llmplatform.contracts.config import load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.load_test import (
    AdapterServer,
    ContractService,
    rate_within,
    run_level,
    run_switch_test,
)
from llmplatform.contracts.releases import (
    Evidence,
    ReleaseError,
    ReleaseStore,
    build_release,
)
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import Window

pytestmark = pytest.mark.unit

SPLIT_SHA = "s" * 8


# ============= Release folders =============


def write_adapter(folder: Path, weights: str, base: str = "org/base", rank: int = 32) -> Path:
    settings = {"base_model_name_or_path": base, "r": rank, "lora_alpha": 2 * rank}
    write_json(folder / "adapter_config.json", settings)
    (folder / "adapter_model.safetensors").write_text(weights)
    return folder


def evidence(adapter: Path, system: str, threshold: float = 0.4, **gate: Any) -> Evidence:
    """Return what the gate and the hand-off recorded about the answers of an adapter."""
    model = ConfidenceModel.constant(0.7).to_dict()
    return Evidence(
        system=system,
        adapter_sha256=sha256_file(adapter / "adapter_model.safetensors"),
        gate={
            "candidate_sha256": "answers",
            "candidate_threshold": threshold,
            "released": "base_1_5b",
            "split_sha256": SPLIT_SHA,
            "verdict": "pass",
            "to_accept": [],
            **gate,
        },
        handoff={
            "answers_sha256": "answers",
            "split_sha256": SPLIT_SHA,
            "confidence": model,
            "chosen": {"threshold": threshold},
            "large_model": "large",
            "large_settings_sha256": "settings",
        },
    )


@pytest.fixture()
def store(tmp_path: Path) -> ReleaseStore:
    """Return a store with two releases on one base model, none of them in use."""
    store = ReleaseStore(tmp_path / "releases")
    for name, threshold in (("v1", 0.4), ("v2", 0.6)):
        adapter = write_adapter(tmp_path / f"adapter-{name}", f"weights of {name}")
        build_release(store, name, adapter, evidence(adapter, f"run-{name}", threshold), SPLIT_SHA)
    return store


def test_a_release_holds_everything_that_changes_together(store: ReleaseStore) -> None:
    release = store.load("v2")
    assert (release.system, release.base_model, release.rank) == ("run-v2", "org/base", 32)
    assert release.threshold == 0.6 and release.split_sha256 == SPLIT_SHA
    assert release.confidence == ConfidenceModel.constant(0.7)
    assert (release.adapter / "adapter_model.safetensors").read_text() == "weights of v2"
    assert store.names() == ["v1", "v2"] and store.current() is None
    with pytest.raises(ReleaseError, match="exists"):
        adapter = write_adapter(store.root / "../again", "x")
        build_release(store, "v2", adapter, evidence(adapter, "x"), SPLIT_SHA)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"verdict": "block", "blocks": ["clause Audit"]}, "clause Audit"),
        ({"to_accept": ["clause Escrow"]}, "clause Escrow"),
        ({"candidate_sha256": "other"}, "different answers"),
        ({"split_sha256": "old"}, "another split"),
    ],
)
def test_a_release_needs_matching_evidence(
    store: ReleaseStore, tmp_path: Path, change: dict[str, Any], reason: str
) -> None:
    adapter = write_adapter(tmp_path / "next", "new weights")
    with pytest.raises(ReleaseError, match=reason):
        build_release(store, "v3", adapter, evidence(adapter, "x", **change), SPLIT_SHA)
    assert store.names() == ["v1", "v2"]


def test_listed_drops_can_be_accepted_by_name(store: ReleaseStore, tmp_path: Path) -> None:
    adapter = write_adapter(tmp_path / "next", "new weights")
    proof = evidence(adapter, "x", to_accept=["clause Escrow", "type license"])
    with pytest.raises(ReleaseError, match="type license"):
        build_release(store, "v3", adapter, proof, SPLIT_SHA, accepted=["clause Escrow"])
    names = ["clause Escrow", "type license"]
    build_release(store, "v3", adapter, proof, SPLIT_SHA, accepted=names)
    assert read_json(store.root / "v3/release.json")["accepted_drops"] == names


def test_the_adapter_must_be_the_one_that_was_judged(store: ReleaseStore, tmp_path: Path) -> None:
    judged = write_adapter(tmp_path / "judged", "weights")
    other = write_adapter(tmp_path / "other", "other weights")
    with pytest.raises(ReleaseError, match="adapter"):
        build_release(store, "v3", other, evidence(judged, "x"), SPLIT_SHA)


def test_a_release_names_the_large_model_its_threshold_was_chosen_with(
    store: ReleaseStore, tmp_path: Path
) -> None:
    release = store.load("v2")
    assert (release.large_model, release.large_settings_sha256) == ("large", "settings")
    adapter = write_adapter(tmp_path / "next", "new weights")
    proof = evidence(adapter, "x", threshold=0.0)
    alone = {key: value for key, value in proof.handoff.items() if "large" not in key}
    build_release(store, "v3", adapter, replace(proof, handoff=alone), SPLIT_SHA)
    assert store.load("v3").large_model is None
    # without a large model there is nobody to hand an answer to
    alone["chosen"] = {"threshold": 0.4}
    with pytest.raises(ReleaseError, match="large model"):
        build_release(store, "v4", adapter, replace(proof, handoff=alone), SPLIT_SHA)


def test_the_gate_must_judge_the_threshold_of_the_release(
    store: ReleaseStore, tmp_path: Path
) -> None:
    adapter = write_adapter(tmp_path / "next", "new weights")
    # a gate that ran before the hand-off saw the answers without a threshold
    proof = evidence(adapter, "x", threshold=0.4, candidate_threshold=0.0)
    with pytest.raises(ReleaseError, match="run it after the hand-off"):
        build_release(store, "v3", adapter, proof, SPLIT_SHA)


def test_the_gate_must_compare_with_the_release_in_use(store: ReleaseStore, tmp_path: Path) -> None:
    store.activate("v1")
    adapter = write_adapter(tmp_path / "next", "new weights")
    with pytest.raises(ReleaseError, match="run-v1"):
        build_release(store, "v3", adapter, evidence(adapter, "x"), SPLIT_SHA)
    build_release(store, "v3", adapter, evidence(adapter, "x", released="run-v1"), SPLIT_SHA)


@pytest.mark.parametrize("name", ["../v3", "V3", "v3/x", "", ".v3", "v.3"])
def test_release_names_are_safe_in_paths(store: ReleaseStore, tmp_path: Path, name: str) -> None:
    adapter = write_adapter(tmp_path / "next", "new weights")
    with pytest.raises(ReleaseError, match="name"):
        build_release(store, name, adapter, evidence(adapter, "x"), SPLIT_SHA)


# ============= Switching =============


def test_switch_and_rollback_change_all_parts(store: ReleaseStore) -> None:
    with pytest.raises(ReleaseError, match="no earlier release"):
        store.rollback()
    store.activate("v1")
    with pytest.raises(ReleaseError, match="no earlier release"):
        store.rollback()
    store.activate("v2")
    current = store.current()
    assert current is not None and (current.name, current.threshold) == ("v2", 0.6)
    assert store.rollback().name == "v1"
    current = store.current()
    assert current is not None and (current.name, current.threshold) == ("v1", 0.4)
    assert store.rollback().name == "v2"  # the rolled back release can be taken again
    store.activate("v2")
    assert store.rollback().name == "v1"  # activating the current one again keeps the earlier one


def test_a_changed_or_foreign_release_is_not_activated(store: ReleaseStore, tmp_path: Path) -> None:
    store.activate("v1")
    (store.root / "v2/adapter/adapter_model.safetensors").write_text("edited")
    with pytest.raises(ReleaseError, match="checksum"):
        store.activate("v2")
    adapter = write_adapter(tmp_path / "next", "weights", base="org/other")
    build_release(store, "v3", adapter, evidence(adapter, "x", released="run-v1"), SPLIT_SHA)
    with pytest.raises(ReleaseError, match="base model"):
        store.activate("v3")
    current = store.current()
    assert current is not None and current.name == "v1"


SWITCH_FOREVER = """
import sys
from pathlib import Path
from llmplatform.contracts.releases import ReleaseStore
store = ReleaseStore(Path(sys.argv[1]))
print("ready", flush=True)
while True:
    store.activate("v2")
    store.rollback()
"""


def test_a_killed_switch_leaves_one_whole_release(store: ReleaseStore) -> None:
    store.activate("v1")
    rng = random.Random(0)
    seen = set()
    for _ in range(12):
        process = subprocess.Popen(
            [sys.executable, "-c", SWITCH_FOREVER, str(store.root)],
            stdout=subprocess.PIPE,
            env={**os.environ, "PYTHONPATH": "src"},
            cwd=Path(__file__).resolve().parents[2],
        )
        assert process.stdout is not None and process.stdout.readline() == b"ready\n"
        time.sleep(rng.uniform(0.0, 0.05))
        process.send_signal(signal.SIGKILL)
        process.wait()
        process.stdout.close()
        release = store.current()
        assert release is not None
        assert (release.name, release.threshold) in {("v1", 0.4), ("v2", 0.6)}
        assert (release.adapter / "adapter_model.safetensors").read_text().endswith(release.name)
        seen.add(release.name)
        # the next switch works from whatever state was left
        store.activate("v1")
    assert seen == {"v1", "v2"}


# ============= Adapters on a server =============


class FakeServer:
    """Answers as vLLM does, without a model: the answer names the adapter that gave it."""

    def __init__(self, base: str = "/hub/base") -> None:
        self.base = base
        self.adapters: dict[str, str] = {}
        self.asked: list[str] = []
        self.failing = False
        self.seconds = 0.0
        self.flushes = 0
        self.lock = threading.Lock()

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        with self.lock:
            if path == "/v1/models":
                cards = [{"id": self.base, "root": self.base}]
                cards += [{"id": name, "root": root} for name, root in self.adapters.items()]
                return httpx.Response(200, json={"data": cards})
            if path == "/v1/load_lora_adapter":
                if self.failing or body["lora_name"] in self.adapters:
                    return httpx.Response(400, json={"error": {"message": "refused"}})
                self.adapters[body["lora_name"]] = body["lora_path"]
                return httpx.Response(200)
            if path == "/v1/unload_lora_adapter":
                del self.adapters[body["lora_name"]]
                return httpx.Response(200)
            if path == "/reset_prefix_cache":
                self.flushes += 1
                return httpx.Response(200)
            if body["model"] not in self.adapters:
                return httpx.Response(404, json={"error": {"message": "no such model"}})
            self.asked.append(body["model"])
        time.sleep(self.seconds)
        first = {"token": "[]", "logprob": -0.1, "top_logprobs": [{"token": "[]", "logprob": -0.1}]}
        choice = {"message": {"content": "[]"}, "logprobs": {"content": [first]}}
        return httpx.Response(200, json={"choices": [choice]})


def test_an_adapter_is_loaded_before_the_switch_and_stays_for_the_rollback(
    store: ReleaseStore,
) -> None:
    server = FakeServer()
    serving = AdapterServer("http://h/v1", server.client())
    serving.switch(store, "v1")
    assert set(server.adapters) == {"v1"}
    serving.switch(store, "v2")
    assert set(server.adapters) == {"v1", "v2"}
    assert server.adapters["v2"] == str(store.root / "v2/adapter")
    serving.rollback(store)
    current = store.current()
    assert current is not None and current.name == "v1" and set(server.adapters) == {"v1", "v2"}


def test_a_failed_load_changes_nothing(store: ReleaseStore) -> None:
    server = FakeServer()
    serving = AdapterServer("http://h/v1", server.client())
    serving.switch(store, "v1")
    server.failing = True
    with pytest.raises(RuntimeError, match="refused"):
        serving.switch(store, "v2")
    current = store.current()
    assert current is not None and current.name == "v1"


def test_a_restarted_server_gets_the_release_in_use_and_the_one_before(store: ReleaseStore) -> None:
    server = FakeServer()
    serving = AdapterServer("http://h/v1", server.client())
    serving.switch(store, "v1")
    serving.switch(store, "v2")
    server.adapters.clear()
    serving.restore(store)
    assert set(server.adapters) == {"v1", "v2"}
    # a switch that was killed after loading is repeated without an error
    serving.switch(store, "v1")
    # an adapter of another release under the same name is not used silently
    server.adapters["v2"] = "/elsewhere"
    with pytest.raises(RuntimeError, match="elsewhere"):
        serving.switch(store, "v2")


# ============= Load test =============


def service(server: FakeServer, store: ReleaseStore, data: EvaluationSet) -> ContractService:
    return ContractService(data, store, "http://h/v1", 16, 4, server.client())


def test_every_contract_is_answered_by_one_release(store: ReleaseStore) -> None:
    data, server = small_split(36), FakeServer()
    server.seconds = 0.02  # contracts have to be under way during the switch
    serving = AdapterServer("http://h/v1", server.client())
    serving.switch(store, "v1")
    result = run_switch_test(
        service(server, store, data), serving, "v2", workers=4, probe=data.contracts[0]
    )
    assert result["contracts"] == 36 and result["failed"] == 0
    assert result["contracts_by_release"].keys() == {"v1", "v2"}
    assert sum(result["contracts_by_release"].values()) == 36
    # in the order in which the contracts started: v1, then v2, then v1 again
    order = [row["release"] for row in result["timeline"]]
    changes = [a for a, b in zip(order, [*order[1:], ""], strict=True) if a != b]
    assert changes == ["v1", "v2", "v1"]
    assert result["same_answers_after_rollback"] == 1.0
    assert result["switch_seconds"] > 0 and result["rollback_seconds"] > 0
    current = store.current()
    assert current is not None and current.name == "v1"
    json.dumps(result, allow_nan=False)


def test_a_contract_that_fails_is_counted(store: ReleaseStore) -> None:
    data, server = small_split(6), FakeServer()
    store.activate("v1")  # in use, but not loaded on the server
    row = service(server, store, data).answer(data.contracts[0])
    assert row.error is not None and "404" in row.error
    level = run_level(service(server, store, data), 2)
    assert level["failed"] == 6 and level["contracts"] == 6
    assert level["contracts_per_minute"] == 0.0 and level["p95_seconds"] is None
    assert server.flushes == 1  # contracts of an earlier level must not be in the prefix cache


def test_the_hand_off_share_uses_the_threshold_of_the_release(store: ReleaseStore) -> None:
    data, server = small_split(4), FakeServer()
    serving = AdapterServer("http://h/v1", server.client())
    # both releases have a constant confidence of 0.7
    serving.switch(store, "v2")
    assert service(server, store, data).answer(data.contracts[0]).handed_off == 0
    adapter = write_adapter(store.root.parent / "strict", "weights of v3")
    proof = evidence(adapter, "run-v3", threshold=0.8, released="run-v2")
    build_release(store, "v3", adapter, proof, SPLIT_SHA)
    serving.switch(store, "v3")
    row = service(server, store, data).answer(data.contracts[0])
    assert row.handed_off == row.answers == 2


def test_the_best_rate_within_the_limit_is_reported() -> None:
    def level(workers: int, rate: float, p95: float | None, failed: int = 0) -> dict[str, Any]:
        return {
            "concurrent_contracts": workers,
            "contracts_per_minute": rate,
            "p95_seconds": p95,
            "failed": failed,
        }

    levels = [level(1, 20.0, 3.0), level(2, 35.0, 4.9), level(4, 50.0, 7.0), level(8, 60.0, 4.0, 1)]
    assert rate_within(levels, 5.0) == 35.0
    assert rate_within(levels, 1.0) is None
    assert rate_within([level(1, 0.0, None, 6)], 5.0) is None


def small_split(count: int) -> EvaluationSet:
    """Return short contracts of one window with two clause types."""
    contracts = [
        Contract(f"C{i}", f"Contract {i} has no such clause.", {"Cap": (), "Law": ()})
        for i in range(count)
    ]
    return EvaluationSet(
        contracts,
        {c.title: [Window(c.title, 0, 0, len(c.text))] for c in contracts},
        {"Cap": "Details: Is there a cap?", "Law": "Details: Which law?"},
        {c.title: ContractInfo(i, "t") for i, c in enumerate(contracts)},
        load_contracts_config().scoring,
    )
