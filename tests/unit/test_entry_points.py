"""Tests for the import check that ends the setup of an environment."""

import ast
from pathlib import Path

import pytest

from llmplatform.common import entry_points
from llmplatform.common.entry_points import ENTRY_POINTS, broken_entries, main
from llmplatform.serve.engines import ServerSpec, build_command

pytestmark = pytest.mark.unit

# packages that differ between environments; the rest is the platform package and its small needs
CHECKED = {
    "bitsandbytes",
    "datasets",
    "deepspeed",
    "gguf",
    "llama_cpp",
    "llmcompressor",
    "mlflow",
    "peft",
    "sglang",
    "transformers",
    "trl",
    "vllm",
}


def write_modules(folder: Path) -> None:
    """Write a package whose library is missing, one that hides the cause, and a good one."""
    (folder / "codec_x.py").write_text(
        'raise OSError("libnvrtc.so.13: cannot open shared object file")\n'
    )
    (folder / "trainer_x.py").write_text(
        "try:\n    import not_there_x\nexcept ImportError:\n    pass\n"
        "def __getattr__(name):\n"
        "    if name != 'Trainer':\n        raise AttributeError(name)\n"
        "    try:\n        import codec_x\n"
        "    except OSError as error:\n"
        "        raise RuntimeError('Failed to import trainer') from error\n"
    )
    (folder / "good_x.py").write_text("name = 1\n")


def test_a_library_that_cannot_be_opened_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_modules(tmp_path)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setitem(ENTRY_POINTS, "core", ("good_x:name", "trainer_x:Trainer", "trainer_x"))
    assert main(["core"]) == 1
    captured = capsys.readouterr()
    (line,) = captured.err.splitlines()
    # the lazy import reports its own error; the message has to lead to the package behind it
    assert line.startswith("problem: trainer_x:Trainer does not load: OSError: libnvrtc.so.13")
    assert "codec_x.py:1" in line and "ok" not in captured.out


def test_every_failure_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_modules(tmp_path)
    (tmp_path / "exits_x.py").write_text("raise SystemExit('no accelerator')\n")
    (tmp_path / "second_choice_x.py").write_text(
        "try:\n    import not_there_x\nexcept ImportError:\n    import codec_x\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    entries = ("codec_x", "exits_x", "good_x:other", "missing_x", "second_choice_x", "good_x")
    broken = broken_entries(entries)
    assert list(broken) == list(entries[:-1])
    assert "no accelerator" in broken["exits_x"]
    assert broken["missing_x"].startswith("ModuleNotFoundError: No module named 'missing_x'")
    # the missing first choice was handled; the second one is what is broken
    assert broken["second_choice_x"].startswith("OSError: libnvrtc.so.13")


def test_the_platform_modules_load_here(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["core"]) == 0
    assert f"{len(ENTRY_POINTS['core'])} entry points load" in capsys.readouterr().out


def test_every_environment_has_entry_points(root: Path) -> None:
    assert set(ENTRY_POINTS) == {path.stem for path in (root / "envs").glob("*.in")}


def test_every_import_of_the_platform_code_is_checked(root: Path) -> None:
    """A new import inside a function would otherwise show up only in the job that reaches it."""
    listed = {entry for entries in ENTRY_POINTS.values() for entry in entries}
    missing = set()
    for path in (root / "src/llmplatform").rglob("*.py"):
        if "smoke" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = {f"{node.module}:{alias.name}" for alias in node.names}
            elif isinstance(node, ast.Import):
                names = {alias.name for alias in node.names}
            else:
                continue
            missing |= {name for name in names if name.split(".")[0].split(":")[0] in CHECKED}
    assert missing and missing - listed == set()


def test_the_servers_are_checked(root: Path) -> None:
    vllm = build_command(ServerSpec(engine="vllm", model_path="model"))
    assert vllm[:2] == ["vllm", "serve"]
    assert {"vllm.entrypoints.cli.main", "vllm.entrypoints.cli.serve"} <= set(
        ENTRY_POINTS["serve-vllm"]
    )
    sglang = build_command(ServerSpec(engine="sglang", model_path="model"))
    assert sglang[2] in ENTRY_POINTS["serve-sglang"]
    assert ENTRY_POINTS["serve-vllm"] == entry_points.VLLM_SERVER
