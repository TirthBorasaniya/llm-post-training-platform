"""Record training runs with MLflow, each run in a database of its own."""

import json
import os
from collections.abc import Mapping
from pathlib import Path

# ============= Constants =============

STORE_FILENAME = "mlflow.db"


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
