"""Tests for release folders, the switch between releases, and the load test."""

import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, write_json
from llmplatform.contracts.confidence import ConfidenceModel
from llmplatform.contracts.releases import (
    Evidence,
    ReleaseError,
    ReleaseStore,
    build_release,
)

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
