"""Record training runs with MLflow, each run in a database of its own."""

import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

# ============= Constants =============

STORE_FILENAME = "mlflow.db"
CHECK_EXPERIMENT = "setup-check"


# ============= Store =============


def store_uri(output_dir: Path) -> str:
    """Return the address of the SQLite file of a run, which lies next to its checkpoints."""
    return f"sqlite:///{output_dir.resolve() / STORE_FILENAME}"


def start_tracking(
    output_dir: Path, experiment: str, tags: Mapping[str, str] | None = None
) -> None:
    """
    Tell the trainer where to record a run, through the variables that it and MLflow read.

    Jobs on several nodes run at the same time, and two that open one new SQLite file together
    fail, so every run has its own. A value that the environment already has is kept, such as the
    address of an MLflow server.
    """
    values = {
        "MLFLOW_TRACKING_URI": store_uri(output_dir),
        "MLFLOW_EXPERIMENT_NAME": experiment,
        "MLFLOW_TAGS": json.dumps(dict(tags)) if tags else "",
        # TRL logs a time for every call of its GRPO methods, up to a hundred per step, and would
        # wait for each to be written; a late error in the store cannot end a run either
        "MLFLOW_ENABLE_ASYNC_LOGGING": "true",
        # compute nodes have no reason to report usage to a server outside
        "MLFLOW_DISABLE_TELEMETRY": "true",
    }
    for name, value in values.items():
        if value and not os.environ.get(name):
            os.environ[name] = value


# ============= Check =============


def check_tracking(root: Path) -> None:
    """
    Record a made-up run below ``root`` with the trainer's own code and read it back.

    Raises when the run cannot be stored. Values are sent in the background, where the trainer does
    not notice an error, so the stored value is compared.
    """
    import mlflow
    from transformers import TrainerControl, TrainerState, TrainingArguments
    from transformers.integrations import MLflowCallback

    logged = {"loss": 0.5}
    with tempfile.TemporaryDirectory(dir=root, prefix="tracking-check-") as folder:
        start_tracking(Path(folder), CHECK_EXPERIMENT)
        arguments = TrainingArguments(output_dir=folder, report_to=[])
        state, control, callback = TrainerState(), TrainerControl(), MLflowCallback()
        callback.on_train_begin(arguments, state, control)
        run = mlflow.active_run()
        assert run is not None
        callback.on_log(arguments, state, control, logs=logged)
        callback.on_train_end(arguments, state, control)
        mlflow.flush_async_logging()
        stored = mlflow.MlflowClient().get_run(run.info.run_id).data.metrics
    if stored != logged:
        raise RuntimeError(f"the tracking store kept {stored} instead of {logged}")
