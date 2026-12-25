"""Quantized variants are evaluated through the server that hosts them."""

import re
from pathlib import Path

import pytest

from tests.launch.conftest import JobRun

pytestmark = pytest.mark.unit

VARIANTS = {
    "eval-variant-fp8": ("teacher_fp8", 30000),
    "eval-variant-awq": ("distilled_1_5b_awq", 30000),
    "eval-variant-gguf": ("teacher_q4km", 8080),
}
# optional extras of lm-eval: what IFEval imports, and what every chat server model needs
IFEVAL_PACKAGES = {"langdetect", "immutabledict", "nltk"}
API_PACKAGES = {"aiohttp", "requests", "tenacity", "tqdm"}


@pytest.mark.parametrize("name", VARIANTS)
def test_harness_queries_the_running_server(name: str, job_runs: dict[str, JobRun]) -> None:
    served_name, port = VARIANTS[name]
    commands = job_runs[name].commands("lm_eval")
    assert len(commands) == 1, job_runs[name].output[-2000:]
    command = commands[0]
    assert command[command.index("--model") + 1] == "local-chat-completions"
    options = dict(
        item.split("=", 1) for item in command[command.index("--model_args") + 1].split(",")
    )
    assert options["base_url"] == f"http://127.0.0.1:{port}/v1/chat/completions"
    assert options["model"] == served_name
    assert command[command.index("--tasks") + 1] == "ifeval"


@pytest.mark.parametrize("name", VARIANTS)
def test_served_name_matches_the_evaluated_name(name: str, job_runs: dict[str, JobRun]) -> None:
    (server,) = job_runs[name].commands("server")
    if "--served-model-name" in server:
        assert server[server.index("--served-model-name") + 1] == VARIANTS[name][0]


@pytest.mark.parametrize("environment", ["eval", "eval-vllm"])
def test_evaluation_environments_hold_the_optional_packages(root: Path, environment: str) -> None:
    text = (root / "envs" / f"{environment}.txt").read_text()
    pinned = set(re.findall(r"^([a-z0-9-]+)==", text, flags=re.MULTILINE))
    assert pinned >= IFEVAL_PACKAGES | API_PACKAGES
