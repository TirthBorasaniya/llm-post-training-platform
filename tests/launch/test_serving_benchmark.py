"""The serving benchmark issues commands that the pinned engine clients accept."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from llmplatform.bench.config import load_bench
from tests.launch.conftest import JobRun
from tests.launch.engine_source import declared_flags, load_functions, used_flags

pytestmark = pytest.mark.unit

VLLM_RUNS = ["serve-bench-vllm", "serve-bench-slurm"]


class PlainTokenizer:
    """Tokenizer facts the length samplers read."""

    vocab_size = 1000

    def num_special_tokens_to_add(self) -> int:
        return 0


def option(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_grid_runs_every_cell(job_runs: dict[str, JobRun]) -> None:
    grid = load_bench().grid
    cells = len(grid.workloads) * len(grid.concurrency) * grid.repetitions
    models = len(load_bench().models)
    assert len(job_runs["serve-bench-vllm"].commands("vllm")) == cells * models
    assert (
        len(job_runs["serve-bench-sglang"].commands("sglang.benchmark.serving")) == cells * models
    )
    assert len(job_runs["serve-bench-slurm"].commands("vllm")) == cells


@pytest.mark.parametrize("name", VLLM_RUNS)
def test_vllm_client_samples_the_configured_lengths(
    name: str, job_runs: dict[str, JobRun], engine_source: Callable[[str], Path]
) -> None:
    path = engine_source("vllm") / "benchmarks/datasets/utils.py"
    sample = load_functions(path, "_resolve_range_ratios", "get_sampling_params")
    for command in job_runs[name].commands("vllm"):
        lengths = [int(option(command, f"--random-{side}-len")) for side in ("input", "output")]
        inputs, outputs, _ = sample["get_sampling_params"](
            np.random.default_rng(0),
            50,
            float(option(command, "--random-range-ratio")),
            *lengths,
            PlainTokenizer(),
        )
        assert set(inputs) == {lengths[0]} and set(outputs) == {lengths[1]}


def test_sglang_client_samples_the_configured_lengths(
    job_runs: dict[str, JobRun], engine_source: Callable[[str], Path]
) -> None:
    path = engine_source("sglang") / "benchmark/datasets/common.py"
    sample = load_functions(path, "compute_random_lens")["compute_random_lens"]
    for command in job_runs["serve-bench-sglang"].commands("sglang.benchmark.serving"):
        ratio = float(option(command, "--random-range-ratio"))
        for side in ("input", "output"):
            length = int(option(command, f"--random-{side}-len"))
            assert set(sample(length, ratio, 50)) == {length}


@pytest.mark.parametrize("name", VLLM_RUNS)
def test_vllm_client_gets_a_loadable_tokenizer(name: str, job_runs: dict[str, JobRun]) -> None:
    """The client uses ``--model`` as the tokenizer unless told otherwise, and that is an alias."""
    aliases = {entry.name for entry in load_bench().models}
    for command in job_runs[name].commands("vllm"):
        assert option(command, "--model") in aliases
        assert "--tokenizer" in command
        assert Path(option(command, "--tokenizer")).is_absolute()


def test_client_commands_use_declared_flags(
    job_runs: dict[str, JobRun], engine_source: Callable[[str], Path]
) -> None:
    vllm = engine_source("vllm") / "benchmarks"
    sglang = engine_source("sglang") / "benchmark"
    declared = {
        "vllm": declared_flags([vllm / "serve.py", vllm / "datasets/datasets.py"]),
        "sglang.benchmark.serving": declared_flags([sglang / "serving.py"]),
    }
    for tool, flags in declared.items():
        commands = [command for run in job_runs.values() for command in run.commands(tool)]
        assert commands
        for command in commands:
            assert used_flags(command) <= flags
