"""Training jobs record their runs in MLflow with the committed settings, on tiny CPU models.

Everything runs through the command of the job scripts and with tracking as the configs have it.
Other tests switch tracking off, and a store that MLflow refuses stays unnoticed there.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.tracking import store_uri
from llmplatform.smoke.contracts import GRPO_OVERRIDES, SFT_OVERRIDES, prepare
from llmplatform.train.config import load_train_config
from tests.e2e import engine_stub

pytestmark = pytest.mark.slow

STEPS = 6
SETTINGS = {
    "contracts_sft": [*SFT_OVERRIDES, "checkpointing.save_steps=2"],
    "contracts_grpo": [*GRPO_OVERRIDES, "grpo.use_vllm=true"],
}


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Storage root with training files, and a tiny model as the result of a run named start."""
    folder = tmp_path_factory.mktemp("tracking")
    data = prepare(folder / "data")
    shutil.copytree(data.base, folder / "checkpoints/start/merged")
    engine_stub.install(folder / "engine")
    return folder


@pytest.fixture(scope="module")
def outputs(work: Path, root: Path) -> dict[str, Path]:
    """Train both stages as ``jobs/contracts_train.sh`` does, at the same time as on a cluster."""
    environment = {
        **{name: value for name, value in os.environ.items() if "MLFLOW" not in name},
        "PYTHONPATH": f"{work / 'engine'}:{root / 'src'}:{os.environ.get('PYTHONPATH', '')}",
        "ENGINE_STUB_LOG": str(work / "calls.jsonl"),
        "CKPT_ROOT": str(work / "checkpoints"),
        "DATA_ROOT": str(work / "data"),
    }
    folders, runs = {}, []
    for stage, overrides in SETTINGS.items():
        folders[stage] = work / "checkpoints/check" / stage
        changes = [item for item in overrides if not item.startswith("tracking")]
        changes += [f"optim.max_steps={STEPS}", "model.init=run:start"]
        command = [sys.executable, "scripts/train.py", "fit", "--cpu"]
        command += ["--config", f"configs/train/{stage}.yaml", "--output-dir", str(folders[stage])]
        command += [f"--set={item}" for item in changes]
        runs.append(
            subprocess.Popen(
                command, cwd=root, env=environment, stderr=subprocess.PIPE, stdout=subprocess.PIPE
            )
        )
    for run in runs:
        _, errors = run.communicate()
        assert run.returncode == 0, errors.decode()[-3000:]
    return folders


def stored_run(output: Path) -> tuple[Any, Any]:
    """Return the client of a run's store and the only run in it."""
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=store_uri(output))
    experiments = client.search_experiments()
    (run,) = client.search_runs([item.experiment_id for item in experiments])
    return client, run


def logged(output: Path, name: str) -> dict[int, float]:
    """Return a value by step as the trainer keeps it in its newest checkpoint."""
    state = json.loads((output / f"checkpoint-{STEPS}/trainer_state.json").read_text())
    return {row["step"]: row[name] for row in state["log_history"] if row.get(name) is not None}


@pytest.mark.parametrize(
    ("stage", "metric"),
    [("contracts_sft", "loss"), ("contracts_grpo", "extraction/present_reward")],
)
def test_a_run_is_recorded_with_the_committed_settings(
    root: Path, outputs: dict[str, Path], stage: str, metric: str
) -> None:
    config = load_train_config(root / f"configs/train/{stage}.yaml")
    assert config.tracking.enabled
    client, run = stored_run(outputs[stage])
    assert run.info.status == "FINISHED" and run.info.run_name == stage
    assert client.get_experiment(run.info.experiment_id).name == config.tracking.experiment
    assert run.data.tags["stage"] == config.stage and "gpu_model" in run.data.tags
    assert run.data.params["max_steps"] == str(STEPS)
    history = {item.step: item.value for item in client.get_metric_history(run.info.run_id, metric)}
    assert history == pytest.approx(logged(outputs[stage], metric)) and max(history) == STEPS
    # nothing is written outside the folder of the run
    assert not (root / "mlruns").exists() and not (root / "mlflow.db").exists()
