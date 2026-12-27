"""Released versions as folders, and the switch between them."""

import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_json, write_json
from llmplatform.contracts.adapters import (
    ADAPTER_CONFIG,
    ADAPTER_WEIGHTS,
    adapter_config,
    copy_adapter_files,
)
from llmplatform.contracts.confidence import ConfidenceModel
from llmplatform.contracts.gate import PASS

# ============= Constants =============

MANIFEST = "release.json"
ADAPTER = "adapter"
POINTER = "current.json"
NAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")


class ReleaseError(RuntimeError):
    """A release cannot be built or activated."""


# ============= Releases =============


@dataclass(frozen=True)
class Release:
    """
    One version: the adapter and everything that was fitted or decided for it.

    ``large_model`` and the checksum of its settings name the model whose answers the threshold was
    chosen with. Both are ``None`` for a release that answers "none" below its threshold instead.
    """

    name: str
    path: Path
    system: str
    base_model: str
    rank: int
    confidence: ConfidenceModel
    threshold: float
    large_model: str | None
    large_settings_sha256: str | None
    split_sha256: str

    @property
    def adapter(self) -> Path:
        """Return the directory of the adapter."""
        return self.path / ADAPTER


@dataclass(frozen=True)
class Evidence:
    """What is known about the answers of one adapter: its checksum, the gate, and the hand-off."""

    system: str
    adapter_sha256: str
    gate: Mapping[str, Any]
    handoff: Mapping[str, Any]


class ReleaseStore:
    """
    A directory of releases and the file that names the one in use.

    A release is complete or absent, because it is written elsewhere and renamed. The switch
    replaces one small file by a rename, so a reader sees the old release or the new one with its
    adapter, confidence, and threshold, and never a mix, also when the switch is killed.
    """

    def __init__(self, root: Path, pointer: str = POINTER) -> None:
        self.root = root
        self.pointer = root / pointer

    def names(self) -> list[str]:
        """Return the names of all complete releases."""
        return sorted(path.parent.name for path in self.root.glob(f"[!.]*/{MANIFEST}"))

    def load(self, name: str) -> Release:
        """Read a release."""
        path = self.root / name
        if not NAME_PATTERN.fullmatch(name) or not (path / MANIFEST).is_file():
            raise ReleaseError(f"there is no release {name!r} in {self.root}")
        data = read_json(path / MANIFEST)
        return Release(
            name=name,
            path=path,
            system=data["system"],
            base_model=data["base_model"],
            rank=int(data["rank"]),
            confidence=ConfidenceModel.from_dict(data["confidence"]),
            threshold=float(data["threshold"]),
            large_model=data["large_model"],
            large_settings_sha256=data["large_settings_sha256"],
            split_sha256=data["split_sha256"],
        )

    def verify(self, release: Release) -> None:
        """Compare the adapter files with the checksums from the time the release was built."""
        for file, checksum in read_json(release.path / MANIFEST)["adapter_files"].items():
            if sha256_file(release.adapter / file) != checksum:
                raise ReleaseError(f"{file} of release {release.name} does not match its checksum")

    def _pointer(self) -> dict[str, Any]:
        if not self.pointer.is_file():
            return {"current": None, "previous": None}
        return dict(read_json(self.pointer))

    def current(self) -> Release | None:
        """
        Return the release in use, or ``None`` before the first one.

        A service calls this for every contract, so it reads two small files and no weights.
        """
        name = self._pointer()["current"]
        return self.load(name) if name else None

    def previous(self) -> Release | None:
        """Return the release that a rollback goes to."""
        name = self._pointer()["previous"]
        return self.load(name) if name else None

    def activate(self, name: str) -> Release:
        """Put a release in use. The one before it stays available for a rollback."""
        release, pointer = self.load(name), self._pointer()
        self.verify(release)
        current = self.current()
        if current is not None:
            if current.name == name:
                return release
            if current.base_model != release.base_model:
                raise ReleaseError(
                    f"release {name} needs the base model {release.base_model}, and "
                    f"{current.base_model} is served"
                )
        write_json(self.pointer, {"current": name, "previous": pointer["current"]})
        return release

    def reset(self) -> None:
        """Forget which releases were in use; the releases stay."""
        write_json(self.pointer, {"current": None, "previous": None})

    def rollback(self) -> Release:
        """Put the earlier release back in use; the one it replaces becomes the earlier one."""
        previous = self.previous()
        if previous is None:
            raise ReleaseError("there is no earlier release to roll back to")
        return self.activate(previous.name)


# ============= Building =============


def check_evidence(
    proof: Evidence,
    adapter_sha256: str,
    split_sha256: str,
    in_use: Release | None,
    accepted: Sequence[str],
) -> None:
    """Raise ``ReleaseError`` unless gate and hand-off allow this adapter as the next release."""
    gate = proof.gate
    if proof.adapter_sha256 != adapter_sha256:
        raise ReleaseError(f"the answers of {proof.system} came from another adapter")
    if gate["candidate_sha256"] != proof.handoff["answers_sha256"]:
        raise ReleaseError("the gate and the confidence are based on different answers")
    if {gate["split_sha256"], proof.handoff["split_sha256"]} != {split_sha256}:
        raise ReleaseError("the gate or the confidence was made with another split file")
    # a report about abstaining has the scores after it, and needs no large model
    alone = not proof.handoff.get("large_model") and "after" not in proof.handoff
    if proof.handoff["chosen"]["threshold"] > 0 and alone:
        raise ReleaseError("the threshold hands off answers, but no large model is recorded")
    if gate["candidate_threshold"] != proof.handoff["chosen"]["threshold"]:
        raise ReleaseError("the gate judged another threshold; run it after the hand-off")
    if gate["verdict"] != PASS:
        raise ReleaseError(f"the gate blocks {proof.system}: {', '.join(gate['blocks'])}")
    if in_use is not None and gate["released"] != in_use.system:
        raise ReleaseError(
            f"the gate compared with {gate['released']}, but {in_use.system} is in use"
        )
    open_drops = [name for name in gate["to_accept"] if name not in accepted]
    if open_drops:
        raise ReleaseError(f"a person has to accept these drops: {', '.join(open_drops)}")


def build_release(
    store: ReleaseStore,
    name: str,
    adapter: Path,
    proof: Evidence,
    split_sha256: str,
    accepted: Sequence[str] = (),
) -> Release:
    """
    Write a release folder from an adapter and the evidence about it.

    Parameters
    ----------
    store : ReleaseStore
        Where the release goes. Nothing is put in use.
    name : str
        Name of the version, also its name on the server.
    adapter : Path
        Adapter for the served base model.
    proof : Evidence
        Results of the gate and the hand-off for the answers of this adapter.
    split_sha256 : str
        Checksum of the current split file.
    accepted : sequence of str
        Listed drops of the gate that a person accepts.
    """
    if not NAME_PATTERN.fullmatch(name):
        raise ReleaseError(f"{name!r} is not a release name: use a-z, 0-9, - and _")
    target = store.root / name
    if target.exists():
        raise ReleaseError(f"release {name} already exists")
    checksum = sha256_file(adapter / ADAPTER_WEIGHTS)
    check_evidence(proof, checksum, split_sha256, store.current(), accepted)
    partial = store.root / f".{name}.partial"
    copy_adapter_files(adapter, partial / ADAPTER)
    settings = adapter_config(adapter)
    write_json(
        partial / MANIFEST,
        {
            "name": name,
            "system": proof.system,
            "base_model": settings["base_model_name_or_path"],
            "rank": settings["r"],
            "adapter_files": {
                file: sha256_file(partial / ADAPTER / file)
                for file in (ADAPTER_CONFIG, ADAPTER_WEIGHTS)
            },
            "confidence": proof.handoff["confidence"],
            "threshold": proof.handoff["chosen"]["threshold"],
            "large_model": proof.handoff.get("large_model"),
            "large_settings_sha256": proof.handoff.get("large_settings_sha256"),
            "split_sha256": split_sha256,
            "compared_with": proof.gate["released"],
            "accepted_drops": [name for name in proof.gate["to_accept"] if name in accepted],
        },
    )
    os.replace(partial, target)
    return store.load(name)
