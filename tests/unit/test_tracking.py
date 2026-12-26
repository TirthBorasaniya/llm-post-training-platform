"""Training runs are recorded in MLflow stores that the pinned version accepts."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common import entry_points
from llmplatform.common.tracking import STORE_FILENAME, check_tracking, start_tracking, store_uri

pytestmark = pytest.mark.unit

VARIABLES = (
    "MLFLOW_TRACKING_URI",
    "MLFLOW_EXPERIMENT_NAME",
    "MLFLOW_TAGS",
    "MLFLOW_ENABLE_ASYNC_LOGGING",
    "MLFLOW_DISABLE_TELEMETRY",
)


@pytest.fixture(autouse=True)
def no_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start without any MLflow variable, and take back what the code sets."""
    for name in VARIABLES:
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("MLFLOW_ALLOW_FILE_STORE", raising=False)


# ============= Address =============


def test_every_run_has_a_file_next_to_its_checkpoints(tmp_path: Path) -> None:
    start_tracking(tmp_path / "contracts_sft", "contracts", {"stage": "sft"})
    assert os.environ["MLFLOW_TRACKING_URI"] == f"sqlite:///{tmp_path}/contracts_sft/mlflow.db"
    assert os.environ["MLFLOW_EXPERIMENT_NAME"] == "contracts"
    assert os.environ["MLFLOW_TAGS"] == '{"stage": "sft"}'
    assert store_uri(tmp_path / "contracts_sft_s43") != store_uri(tmp_path / "contracts_sft")


def test_a_relative_folder_gives_an_absolute_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three slashes and a relative path would name a file below the working directory."""
    monkeypatch.chdir(tmp_path)
    assert store_uri(Path("run")) == f"sqlite:///{tmp_path.resolve()}/run/mlflow.db"


def test_a_server_in_the_environment_comes_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking:5000")
    start_tracking(tmp_path, "contracts")
    assert os.environ["MLFLOW_TRACKING_URI"] == "http://tracking:5000"
    assert os.environ["MLFLOW_EXPERIMENT_NAME"] == "contracts"


def test_no_job_or_example_names_a_file_store(root: Path) -> None:
    """MLflow refuses a folder as a store, whether it is given by a path or by a file address."""
    for path in [*sorted((root / "jobs").glob("*.sh")), root / ".env.example"]:
        text = path.read_text(encoding="utf-8")
        assert "mlruns" not in text and "MLFLOW_TRACKING_URI=file" not in text, path.name


# ============= Check =============


def test_a_run_is_stored_and_read_back(tmp_path: Path) -> None:
    check_tracking(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_store_that_mlflow_refuses_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlflow.exceptions import MlflowException

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path}/mlruns")
    with pytest.raises(MlflowException, match="maintenance mode"):
        check_tracking(tmp_path)


def test_a_value_that_gets_lost_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mlflow

    monkeypatch.setattr(mlflow, "log_metrics", lambda *_, **__: None)
    with pytest.raises(RuntimeError, match="kept {} instead of {'loss': 0.5}"):
        check_tracking(tmp_path)


def test_the_small_mlflow_package_alone_cannot_open_the_store(tmp_path: Path) -> None:
    """It comes without SQLAlchemy and says only that it does not know the address."""
    code = (
        "import sys; sys.modules['sqlalchemy'] = None\n"
        "from pathlib import Path\n"
        "from llmplatform.common.tracking import check_tracking\n"
        f"check_tracking(Path({str(tmp_path)!r}))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode != 0 and "unsupported URI 'sqlite:" in done.stderr


# ============= Environments =============


def pins(root: Path, name: str) -> set[str]:
    lines = (root / f"envs/{name}.txt").read_text(encoding="utf-8").splitlines()
    return {line.partition("==")[0] for line in lines if "==" in line}


def test_every_environment_with_mlflow_can_write_to_a_database(root: Path) -> None:
    tracked = [path.stem for path in (root / "envs").glob("*.in") if "mlflow" in path.read_text()]
    assert {"train", "grpo", "distill", "distill-vllm"} == set(tracked)
    for name in tracked:
        assert {"mlflow-skinny", "sqlalchemy", "alembic"} <= pins(root, name), name
        assert "mlflow" in entry_points.ENTRY_POINTS[name]


@pytest.mark.parametrize("address", ["", "file:{}/mlruns"])
def test_the_setup_check_records_a_run_where_jobs_train(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    address: str,
) -> None:
    monkeypatch.setitem(entry_points.ENTRY_POINTS, "train", ("mlflow",))
    monkeypatch.setenv("CKPT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", address.format(tmp_path))
    status = entry_points.main(["train"])
    captured = capsys.readouterr()
    if address:
        assert status == 1 and "ok:" not in captured.out
        assert "problem: training runs cannot be recorded: MlflowException" in captured.err
    else:
        assert status == 0 and "1 entry points load and a training run is recorded" in captured.out


def test_an_environment_without_mlflow_records_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(root: Any) -> None:
        raise AssertionError("not a training environment")

    monkeypatch.setattr(entry_points, "check_tracking", fail)
    monkeypatch.setitem(entry_points.ENTRY_POINTS, "eval", ("json",))
    assert entry_points.main(["eval"]) == 0
    assert "recorded" not in capsys.readouterr().out


def test_the_store_has_one_name(root: Path) -> None:
    assert STORE_FILENAME == "mlflow.db"
    assert STORE_FILENAME in (root / "docs/runbook.md").read_text(encoding="utf-8")
