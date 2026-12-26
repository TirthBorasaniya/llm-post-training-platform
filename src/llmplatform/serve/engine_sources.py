"""Fetch the Python source of the pinned serving packages.

The launch tests check commands against the engines' own argument handling. Installing the engines
needs a GPU software stack, so only the source files are unpacked and nothing is installed.
"""

import argparse
import hashlib
import os
import re
import tarfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx

from llmplatform.common.loopback import http_client
from llmplatform.common.paths import repo_root

# ============= Constants =============

# package name -> (requirement source that pins it, top-level import directory)
PACKAGES = {
    "vllm": ("envs/serve-vllm.in", "vllm"),
    "sglang": ("envs/serve-sglang.in", "sglang"),
    "sglang-router": ("envs/serve-sglang.in", "sglang_router"),
    "llmcompressor": ("envs/quantize.in", "llmcompressor"),
}
INDEX_URL = "https://pypi.org/pypi/{name}/{version}/json"
DEFAULT_DESTINATION = ".cache/engine-sources"
TIMEOUT_SECONDS = 300.0


# ============= Pins and releases =============


def pinned_version(root: Path, name: str) -> str:
    """
    Return the version of ``name`` pinned in its requirement source.

    A build such as ``+cu129`` is left out, because all builds of a version have the same source.
    """
    source = PACKAGES[name][0]
    pattern = re.compile(rf"^{re.escape(name)}(?:\[[^\]]*\])?==(\S+)$", re.MULTILINE)
    match = pattern.search((root / source).read_text(encoding="utf-8"))
    if match is None:
        raise ValueError(f"{name} is not pinned in {source}")
    return match.group(1).partition("+")[0]


# ============= Unpacking =============


def iter_members(archive: Path) -> Iterator[tuple[str, bytes]]:
    """Yield the name and content of every Python file in a wheel or source archive."""
    if archive.name.endswith(".whl"):
        with zipfile.ZipFile(archive) as wheel:
            for name in wheel.namelist():
                if name.endswith(".py"):
                    yield name, wheel.read(name)
        return
    with tarfile.open(archive) as bundle:
        for member in bundle:
            handle = bundle.extractfile(member) if member.isfile() else None
            if handle is not None and member.name.endswith(".py"):
                yield member.name.split("/", 1)[-1], handle.read()


def unpack(archive: Path, package: str, destination: Path) -> int:
    """Write the Python files below ``package`` to ``destination`` and return their count."""
    count = 0
    base = destination.resolve()
    for name, content in iter_members(archive):
        name = name.removeprefix("src/")
        target = (base / name).resolve()
        if not name.startswith(f"{package}/") or not target.is_relative_to(base):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        count += 1
    return count


def fetch(client: httpx.Client, root: Path, name: str, destination: Path) -> int:
    """Fetch, verify, and unpack one pinned package; return the number of files written."""
    version = pinned_version(root, name)
    target = destination / f"{name}-{version}"
    if target.is_dir():
        return 0
    response = client.get(INDEX_URL.format(name=name, version=version))
    response.raise_for_status()
    archive_dir = destination / "archives"
    archive_dir.mkdir(parents=True, exist_ok=True)
    # every published file of a version holds the same Python source, so take the smallest
    item = min(response.json()["urls"], key=lambda entry: int(entry["size"]))
    archive = archive_dir / item["filename"]
    if not archive.is_file():
        with client.stream("GET", item["url"]) as stream:
            stream.raise_for_status()
            with open(archive, "wb") as handle:
                for chunk in stream.iter_bytes():
                    handle.write(chunk)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != item["digests"]["sha256"]:
        raise ValueError(f"checksum mismatch for {archive.name}")
    # renamed when complete, so an interrupted run is not taken for a finished one
    partial = destination / f"{target.name}.partial"
    count = unpack(archive, PACKAGES[name][1], partial)
    if count == 0:
        raise ValueError(f"no Python source found in {archive.name}")
    partial.rename(target)
    return count


def main(argv: list[str] | None = None) -> int:
    """Fetch every pinned package that is not unpacked yet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default=os.environ.get("ENGINE_SOURCE_DIR"))
    args = parser.parse_args(argv)
    root = repo_root()
    destination = Path(args.destination) if args.destination else root / DEFAULT_DESTINATION
    with http_client(timeout=TIMEOUT_SECONDS, follow_redirects=True) as client:
        for name in PACKAGES:
            count = fetch(client, root, name, destination)
            print(f"{name} {pinned_version(root, name)}: {count or 'already present'}")
    return 0
