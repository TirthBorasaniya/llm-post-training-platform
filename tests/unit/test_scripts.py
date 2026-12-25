"""Every command-line script runs its entry point."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from llmplatform.common.paths import repo_root

pytestmark = pytest.mark.unit

SCRIPTS = sorted(path.name for path in (repo_root() / "scripts").glob("*.py"))


@pytest.fixture(scope="module")
def help_output() -> dict[str, subprocess.CompletedProcess[str]]:
    """Return the outcome of ``--help`` for every script."""
    root = repo_root()

    def run(name: str) -> subprocess.CompletedProcess[str]:
        command = [sys.executable, str(root / "scripts" / name), "--help"]
        return subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=120)

    with ThreadPoolExecutor(4) as pool:
        return dict(zip(SCRIPTS, pool.map(run, SCRIPTS), strict=True))


@pytest.mark.parametrize("name", SCRIPTS)
def test_script_prints_its_usage(
    name: str, help_output: dict[str, subprocess.CompletedProcess[str]]
) -> None:
    """An empty or broken script would exit with 0 and do nothing, so the output is checked."""
    result = help_output[name]
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.startswith("usage: "), f"{name} printed no usage"
