"""Apply the DeepSpeed consistency check of the pinned libraries to real launch commands.

Reads a JSON list of ``accelerate launch`` argument lists from stdin and prints one result per
command: ``null`` when the Trainer accepts the settings, else the error text. It runs in its own
process because the check reads environment variables and keeps process-wide state.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from accelerate.commands.launch import _validate_launch_command, launch_command_parser
from accelerate.state import AcceleratorState
from accelerate.utils.launch import prepare_deepspeed_cmd_env
from transformers.integrations.deepspeed import propagate_args_to_deepspeed

from llmplatform.train.config import load_train_config
from llmplatform.train.stages import build_stage_args, trainer_classes


def check(arguments: list[str]) -> str | None:
    """Return the error raised when the Trainer compares its settings with DeepSpeed's."""
    launch, defaults, _ = _validate_launch_command(launch_command_parser().parse_args(arguments))
    assert launch.use_deepspeed
    launch.deepspeed_fields_from_accelerate_config = ",".join(defaults.deepspeed_config)
    for name in [name for name in os.environ if name.startswith("ACCELERATE_")]:
        del os.environ[name]
    _, environment = prepare_deepspeed_cmd_env(launch)
    os.environ.update({k: v for k, v in environment.items() if k.startswith("ACCELERATE_")})

    script = launch.training_script_args
    overrides = [script[i + 1] for i, item in enumerate(script) if item == "--set"]
    config = load_train_config(script[script.index("--config") + 1], overrides)
    values = build_stage_args(config, Path(tempfile.gettempdir()), o_cpu=True, o_report=False)
    # keep the bf16 value of a GPU run; autocast to bf16 is also valid on a CPU
    training = trainer_classes(config.stage)[0](**{**values, "bf16": True})
    plugin = training.deepspeed_plugin
    propagate_args_to_deepspeed(
        SimpleNamespace(state=SimpleNamespace(deepspeed_plugin=plugin)), training
    )
    try:
        plugin.hf_ds_config.trainer_config_finalize(training, None, 100)
    except ValueError as error:
        return str(error)
    finally:
        AcceleratorState._reset_state(reset_partial_state=True)
    settings = plugin.hf_ds_config.config
    assert settings["gradient_accumulation_steps"] == config.optim.gradient_accumulation_steps
    assert settings["gradient_clipping"] == config.optim.max_grad_norm
    return None


if __name__ == "__main__":
    json.dump([check(arguments) for arguments in json.load(sys.stdin)], sys.stdout)
