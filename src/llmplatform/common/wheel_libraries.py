"""
Record the CUDA versions that pinned Linux wheels are built for, without installing them.

A version such as 1.0.0 does not say which CUDA release a wheel needs. The names of the CUDA
libraries inside its shared objects do. Wheels are read from the index in ranges and not stored.
"""

import argparse
import io
import re
import subprocess
import tempfile
import tomllib
import zipfile
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from llmplatform.common.io import atomic_write_text
from llmplatform.common.loopback import http_client
from llmplatform.common.paths import repo_root

# ============= Constants =============

RECORD_RELPATH = "envs/cuda-libraries.txt"
# environments that have to run on a driver for CUDA 12
CUDA_12_ENVIRONMENTS = ("train", "grpo", "monitor", "serve-vllm")
HEADER = """\
# CUDA versions of the libraries that each pinned package of the CUDA 12 environments loads.
# "-" is none. Several versions mean one variant each. Written by "make check-wheels".
"""
PIN_PATTERN = re.compile(r"^([A-Za-z0-9_.-]+==\S+)$", re.MULTILINE)
# nvidia-cublas-cu12==12.9.1 and torch==2.13.0+cu129 say it themselves
STATED_PATTERN = re.compile(r"[-+]cu(\d\d)")
SHARED_OBJECT_PATTERN = re.compile(r"\.so(\.\d+)*$")
# the libraries whose file name carries the CUDA version; names end with a zero byte or a dot
LIBRARY_PATTERN = re.compile(
    rb"lib(?:cudart|nvrtc|cublas|cublasLt|nvJitLink|cupti|nvjpeg)\.so\.(\d+)[.\x00]"
)
LONGEST_NAME = 64
CHUNK_BYTES = 1 << 20
RANGE_BYTES = 8 << 20
WORKERS = 6


# ============= Pins =============


def read_pins(text: str) -> list[str]:
    """Return the ``name==version`` lines of a requirement file."""
    return PIN_PATTERN.findall(text)


def stated_version(pin: str) -> int | None:
    """Return the CUDA major version in a package name or build tag, if there is one."""
    match = STATED_PATTERN.search(pin)
    return int(match.group(1)) if match else None


def unfit_pins(pins: Iterable[str], record: Mapping[str, set[int]], major: int) -> list[str]:
    """Return a line for every pin that has no libraries for a CUDA version or was not checked."""
    lines = []
    for pin in pins:
        if pin not in record:
            lines.append(f"{pin} was not checked; run: make check-wheels")
        elif record[pin] and major not in record[pin]:
            versions = " and ".join(map(str, sorted(record[pin])))
            lines.append(f"{pin} is built for CUDA {versions}, not {major}")
    return lines


# ============= Wheels =============


class RangeFile(io.RawIOBase):
    """Read-only file over HTTP that fetches only the parts that are read."""

    def __init__(self, url: str, client: httpx.Client) -> None:
        self.url, self.client, self.position = url, client, 0
        self.size = int(client.head(url).raise_for_status().headers["content-length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer: Any) -> int:
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        headers = {"Range": f"bytes={self.position}-{end - 1}"}
        response = self.client.get(self.url, headers=headers).raise_for_status()
        if response.status_code != httpx.codes.PARTIAL_CONTENT:
            raise ValueError(f"{self.url} cannot be read in parts")
        buffer[: len(response.content)] = response.content
        self.position += len(response.content)
        return len(response.content)


def library_versions(archive: zipfile.ZipFile) -> set[int]:
    """Return the CUDA major versions of the libraries that the shared objects of a wheel name."""
    found: set[int] = set()
    for item in archive.infolist():
        if not SHARED_OBJECT_PATTERN.search(item.filename):
            continue
        tail = b""
        with archive.open(item) as handle:
            while chunk := handle.read(CHUNK_BYTES):
                found |= {int(version) for version in LIBRARY_PATTERN.findall(tail + chunk)}
                tail = chunk[-LONGEST_NAME:]
    return found


def scan_wheel(url: str, client: httpx.Client) -> set[int]:
    """Return the CUDA major versions of the libraries that a wheel on an index loads."""
    with (
        io.BufferedReader(RangeFile(url, client), RANGE_BYTES) as handle,
        zipfile.ZipFile(handle) as archive,
    ):
        return library_versions(archive)


def wheel_urls(requirements: Path) -> dict[str, str]:
    """Return the wheel of every pin on the hosts; packages without one are left out."""
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "pylock.toml"
        command = ["uv", "pip", "compile", "-q", "--no-deps", "--format", "pylock.toml"]
        command += ["--python-version", "3.11", "--python-platform", "x86_64-manylinux_2_28"]
        subprocess.run([*command, str(requirements), "-o", str(output)], check=True)
        packages = tomllib.loads(output.read_text(encoding="utf-8"))["packages"]
    return {
        f"{package['name']}=={package['version']}": package["wheels"][0]["url"]
        for package in packages
        if package.get("wheels")
    }


# ============= Record =============


def read_record(path: Path) -> dict[str, set[int]]:
    """Return the CUDA versions of every recorded pin; an empty set needs no CUDA library."""
    record = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                pin, *versions = line.split()
                record[pin] = {int(version) for version in versions if version != "-"}
    return record


def write_record(path: Path, record: Mapping[str, set[int]]) -> None:
    """Write one line per pin."""
    lines = [
        f"{pin} {' '.join(map(str, sorted(versions))) or '-'}"
        for pin, versions in sorted(record.items())
    ]
    atomic_write_text(path, HEADER + "\n".join(lines) + "\n")


def update_record(root: Path, client: httpx.Client) -> dict[str, set[int]]:
    """Check the pins that the record does not hold yet and drop the ones that are gone."""
    known = read_record(root / RECORD_RELPATH)
    pins: set[str] = set()
    urls: dict[str, str] = {}
    for name in CUDA_12_ENVIRONMENTS:
        path = root / f"envs/{name}.txt"
        pins.update(read_pins(path.read_text(encoding="utf-8")))
        urls.update(wheel_urls(path))

    def check(pin: str) -> set[int]:
        stated = stated_version(pin)
        if stated is not None:
            return {stated}
        # a wheel for any platform holds no libraries, and a source package is built on the host
        url = urls.get(pin)
        return set() if url is None or url.endswith("-any.whl") else scan_wheel(url, client)

    new = sorted(pins - known.keys())
    with ThreadPoolExecutor(WORKERS) as pool:
        found = dict(zip(new, pool.map(check, new), strict=True))
    return {pin: versions for pin, versions in (known | found).items() if pin in pins}


def main(argv: list[str] | None = None) -> int:
    """Update the record and list the packages that do not fit; the status is then 1."""
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    root = repo_root()
    with http_client(follow_redirects=True, timeout=60.0) as client:
        record = update_record(root, client)
    write_record(root / RECORD_RELPATH, record)
    unfit = unfit_pins(sorted(record), record, 12)
    print("\n".join(unfit) or f"ok: {len(record)} packages, none for another CUDA version only")
    return int(bool(unfit))


if __name__ == "__main__":
    raise SystemExit(main())
