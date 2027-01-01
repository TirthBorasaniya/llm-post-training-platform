"""Every job script starts, and every command it issues is one its target accepts."""

import re
import runpy
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.launch.conftest import JOB_CASES, JobRun
from tests.launch.engine_source import declared_flags, used_flags

pytestmark = pytest.mark.unit

CASE_NAMES = [case.name for case in JOB_CASES]


# ============= Coverage =============


def test_every_job_script_has_a_launch_case(root: Path) -> None:
    scripts = {path.stem for path in (root / "jobs").glob("*.sh")} - {"common", "lib"}
    assert scripts == {case.job for case in JOB_CASES}


@pytest.mark.parametrize("name", CASE_NAMES)
def test_job_script_runs_to_the_end(name: str, job_runs: dict[str, JobRun]) -> None:
    assert job_runs[name].status == 0, job_runs[name].output[-3000:]


@pytest.mark.parametrize("name", ["quantize-helper-fails", "gguf-helper-fails"])
def test_job_stops_when_a_helper_fails(name: str, job_runs: dict[str, JobRun]) -> None:
    assert job_runs[name].status != 0


def test_setup_stops_before_installing_on_an_old_driver(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["setup-old-driver"]
    assert run.status != 0 and run.commands("uv") == []
    assert "driver 570.86.15 is too old" in run.output and "nothing was installed" in run.output
    assert "setup_envs -- core train demo serve-vllm grpo" in run.output
    installs = [argv for argv in job_runs["setup-envs"].commands("uv") if argv[0] == "pip"]
    assert [argv[-1].rsplit("/", 1)[-1] for argv in installs] == [
        f"{name}.txt" for name in ("core", "train", "grpo", "serve-vllm", "monitor-added")
    ]
    # a second copy of PyTorch would take several GB, so this one links to the training environment
    added = Path(installs[-1][-1])
    names = {line.split("==")[0] for line in added.read_text().splitlines()}
    assert names == {"greenlet", "nnsight", "websocket-client", "zstandard"}
    link = added.parent / "monitor/lib/python3.11/site-packages/train.pth"
    assert link.read_text() == f"{added.parent}/train/lib/python3.11/site-packages\n"
    kernels = [
        call["env"]
        for call in job_runs["setup-envs"].calls
        if call["kind"] == "python" and call["argv"][-1] == "download-kernels"
    ]
    assert kernels == ["grpo", "serve-vllm"]


def test_setup_fails_when_an_installed_environment_does_not_load(
    job_runs: dict[str, JobRun],
) -> None:
    run = job_runs["setup-broken-package"]
    assert run.status != 0
    assert "installed but do not load: grpo" in run.output
    assert "environment grpo ready" not in run.output
    calls = [(call["env"], call["argv"]) for call in run.calls if call["kind"] == "python"]
    checks = [env for env, argv in calls if "llmplatform.common.entry_points" in argv]
    # the ones after it are still checked, and its kernels are not fetched with a broken vLLM
    assert checks == ["core", "grpo", "serve-vllm"]
    assert [env for env, argv in calls if argv[-1] == "download-kernels"] == ["serve-vllm"]


def test_setup_checks_every_environment_it_installs(job_runs: dict[str, JobRun]) -> None:
    calls = [call for call in job_runs["setup-envs"].calls if call["kind"] == "python"]
    checks = [
        (call["env"], call["argv"][2])
        for call in calls
        if call["argv"][:2] == ["-m", "llmplatform.common.entry_points"]
    ]
    assert checks == [(name, name) for name in ("core", "train", "grpo", "serve-vllm", "monitor")]


def test_configuration_error_stops_the_submission(job_runs: dict[str, JobRun]) -> None:
    run = job_runs["submit-without-partition"]
    assert run.status != 0
    assert "set slurm.partition" in run.output
    assert run.commands("sbatch") == []


# ============= Platform commands =============


def script_calls(run: JobRun) -> list[list[str]]:
    """Return calls to the repository's Python entry points, including those under accelerate."""
    found = []
    for command in [*run.commands("python"), *run.commands("accelerate")]:
        if command[:2] == ["-m", "llmplatform.serve.launch"]:
            # the command it runs is recorded as well, with the port and the addresses filled in
            continue
        for index, argument in enumerate(command):
            if re.fullmatch(r"scripts/\w+\.py", argument):
                found.append(command[index:])
                break
    return found


@pytest.mark.parametrize("name", CASE_NAMES)
def test_script_arguments_are_accepted(
    name: str, root: Path, job_runs: dict[str, JobRun], monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("GROQ_API_KEY", "HF_TOKEN", "HF_NAMESPACE"):
        monkeypatch.setenv(variable, "unused")
    for command in script_calls(job_runs[name]):
        module = sys.modules[runpy.run_path(str(root / command[0]))["main"].__module__]
        reached: list[Any] = []

        def stop_here(*args: Any, _seen: list[Any] = reached, **kwargs: Any) -> int:
            _seen.append(args)
            raise SystemExit(0)

        for attribute in dir(module):
            # the first call after argument parsing: a subcommand, the data run, or the settings
            if attribute.startswith("cmd_") or attribute in {"run", "get_settings"}:
                monkeypatch.setattr(module, attribute, stop_here)
        monkeypatch.setattr(sys, "argv", command)
        with pytest.raises(SystemExit) as stop:
            runpy.run_path(str(root / command[0]), run_name="__main__")
        assert stop.value.code == 0, command
        assert reached, command


# ============= Server commands =============


def server_flags(engine: str, source: Callable[[str], Path]) -> set[str]:
    """Return the flags the pinned server of an engine declares."""
    if engine == "vllm":
        base = source("vllm")
        # the file with the options of the API server moves between versions
        (frontend,) = (
            path
            for path in (base / "entrypoints").rglob("cli_args.py")
            if "class BaseFrontendArgs" in path.read_text(encoding="utf-8")
        )
        flags = declared_flags([base / "engine/arg_utils.py", frontend])
        # vLLM pairs every --enable-x option with --disable-x
        return flags | {flag.replace("--enable-", "--disable-", 1) for flag in flags}
    base = source("sglang") / "srt"
    return declared_flags([base / "server_args.py", *(base / "arg_groups").rglob("*.py")])


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_server_commands_use_declared_flags(
    engine: str, job_runs: dict[str, JobRun], engine_source: Callable[[str], Path]
) -> None:
    marker = {"sglang": "sglang.launch_server", "vllm": "vllm"}[engine]
    commands = [
        command
        for run in job_runs.values()
        for command in run.commands("server")
        if marker in command[:3]
    ]
    assert commands
    declared = server_flags(engine, engine_source)
    for command in commands:
        assert used_flags(command) <= declared, command


def test_every_job_reaches_its_servers_around_a_proxy(job_runs: dict[str, JobRun]) -> None:
    """The jobs run with a proxy set and no exception, and start programs that send requests."""
    calls = [
        call
        for run in job_runs.values()
        for call in run.calls
        # the submission reads the compute config before a job body runs
        if call["env"] != "none" and call["argv"][:2] != ["-m", "llmplatform.common.compute"]
    ]
    clients = {"vllm", "sglang.benchmark.serving", "lm_eval"}
    assert clients <= {call["kind"] for call in calls}
    for call in calls:
        for value in call["no_proxy"]:
            assert {"127.0.0.1", "localhost", "::1"} <= set(value.split(",")), call
