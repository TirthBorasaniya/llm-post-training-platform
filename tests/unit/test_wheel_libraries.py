"""Tests for the check of the CUDA libraries inside pinned wheels."""

import io
import zipfile
from pathlib import Path

import httpx
import pytest

from llmplatform.common import wheel_libraries
from llmplatform.common.wheel_libraries import (
    read_pins,
    read_record,
    scan_wheel,
    stated_version,
    unfit_pins,
    update_record,
    write_record,
)

pytestmark = pytest.mark.unit

URL = "https://index.test/package.whl"


def make_wheel(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def index(content: bytes, o_ranges: bool = True) -> httpx.Client:
    """Serve one file the way a package index does."""

    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(content))})
        first, last = request.headers["range"].removeprefix("bytes=").split("-")
        if not o_ranges:
            return httpx.Response(200, content=content)
        return httpx.Response(206, content=content[int(first) : int(last) + 1])

    return httpx.Client(transport=httpx.MockTransport(respond))


def test_versions_come_from_the_library_names_in_shared_objects() -> None:
    wheel = make_wheel(
        {
            "package/core.so": b"\x7fELF\x00libcudart.so.13\x00libnvrtc.so.13\x00",
            "package.libs/libnvjpeg-d8.so.12.4": b"\x7fELF\x00libnvjpeg.so.12.4\x00",
            "package/load.py": b'CDLL("libcudart.so.11")\x00',
        }
    )
    assert scan_wheel(URL, index(wheel)) == {12, 13}


def test_libraries_without_a_cuda_version_in_their_name_do_not_count() -> None:
    # the driver library, a name without a version, and NCCL, which has its own numbers
    names = b"\x00libcuda.so.1\x00libcudart.so\x00libnccl.so.2\x00"
    assert scan_wheel(URL, index(make_wheel({"package/core.so": names}))) == set()


def test_a_name_across_two_reads_is_found_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"\x7fELF" + b"\x00" * 100 + b"libcudart.so.13\x00" + b"\x00" * 100
    wheel = make_wheel({"package/core.so": content})
    for size in range(100, 124):
        monkeypatch.setattr(wheel_libraries, "CHUNK_BYTES", size)
        assert scan_wheel(URL, index(wheel)) == {13}, size


def test_an_index_without_ranges_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot be read in parts"):
        scan_wheel(URL, index(make_wheel({"package/core.so": b""}), o_ranges=False))


def test_names_and_build_tags_state_a_version() -> None:
    pins = ["nvidia-cublas-cu12==12.9.1", "torch==2.13.0+cu129", "nvidia-nccl-cu13==2.30.7"]
    assert [stated_version(pin) for pin in pins] == [12, 12, 13]
    assert stated_version("torchcodec==1.0.0") is None


def test_only_packages_without_the_wanted_version_are_unfit() -> None:
    record = {"a==1": {13}, "b==1": {11, 12, 13}, "c==1": set(), "d==1": {12}}
    assert unfit_pins(["a==1", "b==1", "c==1", "d==1"], record, 12) == [
        "a==1 is built for CUDA 13, not 12"
    ]
    (line,) = unfit_pins(["a==2"], record, 12)
    assert "a==2 was not checked" in line and "make check-wheels" in line


def test_the_record_checks_new_pins_and_drops_old_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "envs").mkdir()
    pins = "--find-links https://index.test/\nkept==1\nnew==2\npure==3\nsource==4\nx-cu12==5\n"
    for name in wheel_libraries.CUDA_12_ENVIRONMENTS:
        (tmp_path / f"envs/{name}.txt").write_text(pins)
    path = tmp_path / wheel_libraries.RECORD_RELPATH
    write_record(path, {"kept==1": {12}, "gone==1": {13}})
    urls = {pin: f"https://index.test/{pin}-py3-none-manylinux.whl" for pin in read_pins(pins)}
    urls["pure==3"] = "https://index.test/pure-3-py3-none-any.whl"
    del urls["source==4"]
    monkeypatch.setattr(wheel_libraries, "wheel_urls", lambda path: urls)
    scanned = []

    def scan(url: str, client: httpx.Client) -> set[int]:
        scanned.append(url)
        return {13}

    monkeypatch.setattr(wheel_libraries, "scan_wheel", scan)
    write_record(path, update_record(tmp_path, httpx.Client()))
    assert scanned == [urls["new==2"]]
    assert read_record(path) == {
        "kept==1": {12},
        "new==2": {13},
        "pure==3": set(),
        "source==4": set(),
        "x-cu12==5": {12},
    }
