"""Tests for running workflow jobs in a fresh clone."""

from pathlib import Path

import pytest

from llmplatform.common.ci_local import Job, clean_environment, load_jobs, run_job

pytestmark = pytest.mark.unit


def test_every_workflow_job_can_run_locally(root: Path) -> None:
    jobs = load_jobs(root)
    assert {"lint-and-test", "launch", "chart", "tiny-models"} <= set(jobs)
    assert all(job.steps for job in jobs.values())
    launch = jobs["launch"]
    commands = [command for _, command in launch.steps]
    fetch = next(i for i, text in enumerate(commands) if "fetch_engine_sources.py" in text)
    tests = next(i for i, text in enumerate(commands) if "pytest tests/launch" in text)
    assert fetch < tests and launch.env == {"LAUNCH_CHECKS_REQUIRED": "1"}


def test_local_caches_and_switches_do_not_reach_a_job(tmp_path: Path) -> None:
    current = {
        "PATH": "/bin",
        "HTTPS_PROXY": "http://proxy",
        "ENGINE_SOURCE_DIR": "/cache",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": "src",
        "LLMPLATFORM_TOKENIZER_DIR": "/tok",
    }
    env = clean_environment(current, Job("x", (), {"LAUNCH_CHECKS_REQUIRED": "1"}), tmp_path)
    assert env["PATH"] == "/bin" and env["HTTPS_PROXY"] == "http://proxy"
    assert env["LAUNCH_CHECKS_REQUIRED"] == "1" and env["HF_HOME"].startswith(str(tmp_path))
    dropped = {"ENGINE_SOURCE_DIR", "HF_HUB_OFFLINE", "PYTHONPATH", "LLMPLATFORM_TOKENIZER_DIR"}
    assert not dropped & set(env)


def test_a_job_stops_at_the_first_failing_step(tmp_path: Path) -> None:
    steps = (("one", "echo a > one\nfalse\necho b > two"), ("next", "touch three"))
    assert run_job(Job("x", steps, {}), tmp_path, {"PATH": "/usr/bin:/bin"}) is False
    assert sorted(path.name for path in tmp_path.iterdir()) == ["one"]
    assert run_job(Job("x", steps[1:], {}), tmp_path, {"PATH": "/usr/bin:/bin"}) is True
