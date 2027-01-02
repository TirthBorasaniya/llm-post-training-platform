"""Run every job script on a CPU, with recorders in place of servers, trainers, and clients."""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from llmplatform.contracts.confidence import FEATURES

# ============= Constants =============

HERE = Path(__file__).resolve().parent
COPIED = ["src", "configs", "jobs", "scripts", "slurm", "local", "envs", "eval", "pyproject.toml"]
ENVIRONMENTS = [
    "core",
    "train",
    "demo",
    "distill",
    "distill-vllm",
    "eval",
    "eval-vllm",
    "grpo",
    "monitor",
    "quantize",
    "serve-sglang",
    "serve-vllm",
]
WORKERS = 4
JOB_TIMEOUT_SECONDS = 300
REQUIRE_VARIABLE = "LAUNCH_CHECKS_REQUIRED"


@dataclass(frozen=True)
class JobCase:
    """One launch: a job script, its GPU count, and its arguments."""

    name: str
    job: str
    gpus: int = 1
    arguments: tuple[str, ...] = ()
    backend: str = "local"
    quantization: str = "fp8"
    failing: str = ""  # a recorded command containing this text exits with an error
    partition: str | None = "gpu"
    finished: tuple[str, ...] = ()  # training parts that an earlier check job completed
    merged: bool = True  # whether it also left their merged models
    files: tuple[str, ...] = ()  # what an earlier job wrote, under the storage root
    disk_gb: int = 900  # free space on the disk of the node


@dataclass
class JobRun:
    """Outcome of a launch: exit status, output, and every recorded call."""

    status: int
    output: str
    calls: list[dict] = field(default_factory=list)
    node: Path = Path()  # the disk of the node, and what the job left on it
    left: list[str] = field(default_factory=list)

    def commands(self, kind: str) -> list[list[str]]:
        """Return the argument lists recorded for a tool."""
        return [call["argv"] for call in self.calls if call["kind"] == kind]


# the full run of the shared-window format, as the runbook gives it
SHARED_WINDOWS = (
    *("--stage", "contracts_sft", "--run", "contracts_sft_shared"),
    *("--set", "data.file=contracts/contracts_sft_shared.jsonl", "--set", "data.format=answers"),
    *("--set", "lengths.max_length=4096", "--set", "checkpointing.save_steps=25"),
)
# what the data job, the SFT run, and its scored checkpoints leave for the comparison of rewards
REWARD_START = (
    *(
        f"checkpoints/contracts_sft/merged/{name}"
        for name in ("tokenizer.json", "model.safetensors")
    ),
    *(f"data/contracts/contracts_{name}_real.jsonl" for name in ("grpo", "probe")),
    "data/contracts/predictions/validation/contracts_sft/checkpoint-1906.jsonl",
)
LEAKY_RUN = ("--run", "contracts_grpo_leaky")
PENALIZED_RUN = ("--run", "contracts_grpo_penalized")
# the contracts on which the plain check counts its words
CONTRACTS = "data/contracts/source/data.zip"
JOB_CASES = [
    *(JobCase(f"train-{s}", "train", 1, ("--stage", s)) for s in ("sft", "dpo", "orpo", "simpo")),
    JobCase("train-slurm", "train", 1, ("--stage", "sft"), backend="slurm"),
    JobCase("scaling", "scaling", 2),
    JobCase("merge", "merge", 1, ("--stage", "sft")),
    JobCase("eval", "eval", 1, ("--checkpoint", "base_7b")),
    JobCase("generate", "generate", 1, ("--checkpoint", "base_7b")),
    JobCase("eval-variant-fp8", "eval_variant", 1, ("--checkpoint", "teacher_fp8")),
    JobCase("eval-variant-awq", "eval_variant", 1, ("--checkpoint", "distilled_1_5b_awq")),
    JobCase("eval-variant-gguf", "eval_variant", 1, ("--checkpoint", "teacher_q4km")),
    JobCase("teacher-gen", "teacher_gen"),
    JobCase("distill", "distill"),
    JobCase("distill-two-gpus", "distill", 2),
    JobCase("sft-baseline", "sft_baseline"),
    JobCase("quantize", "quantize", quantization="awq"),
    JobCase("gguf", "gguf", 0),
    JobCase("serve-bench-sglang", "serve_bench", arguments=("--engines", "sglang,hf")),
    JobCase("serve-bench-vllm", "serve_bench", arguments=("--engines", "vllm")),
    JobCase(
        "serve-bench-slurm",
        "serve_bench",
        arguments=("--engines", "vllm", "--models", "teacher_quant"),
        backend="slurm",
        quantization="awq",
    ),
    JobCase("agent-bench", "agent_bench"),
    JobCase("speculative", "speculative"),
    JobCase("disagg", "disagg", 2),
    JobCase("judge", "judge", 0, ("--candidate", "sft")),
    JobCase("e3", "e3", 0),
    JobCase("publish", "publish", 0, ("--repo", "teacher")),
    JobCase("data", "data", 0),
    JobCase("env-info", "env_info", 0),
    JobCase("env-info-gpu", "env_info", 1),
    JobCase("setup-envs", "setup_envs", 0, ("core", "train", "grpo", "serve-vllm", "monitor")),
    JobCase("contracts-data", "contracts_data", 0),
    JobCase("contracts-check", "contracts_check"),
    JobCase(
        "contracts-check-again",
        "contracts_check",
        finished=("contracts_sft", "contracts_sft_shared"),
    ),
    JobCase(
        "contracts-check-merge",
        "contracts_check",
        finished=("contracts_sft", "contracts_sft_shared"),
        merged=False,
    ),
    JobCase("contracts-check-init", "contracts_check", 1, ("--init", "minicpm5_2b")),
    JobCase("contracts-check-init-node", "contracts_check", 1, ("--init", "minicpm5_2b"), "slurm"),
    JobCase("contracts-size", "contracts_size", 1, ("--init", "minicpm5_2b"), "slurm"),
    JobCase("contracts-size-local", "contracts_size", 1, ("--init", "minicpm5_2b")),
    JobCase("contracts-size-seed", "contracts_size", 1, ("--seed", "43"), "slurm"),
    JobCase("contracts-size-no-seed", "contracts_size", 1, ("--seed", "44"), "slurm"),
    JobCase("fetch-models", "fetch_models", 0, ("minicpm5_2b", "granite_4_2_8b"), backend="slurm"),
    JobCase("contracts-throughput", "contracts_throughput", 1, ("--run", "contracts_sft")),
    JobCase("contracts-sizes", "contracts_sizes", 0, backend="slurm"),
    JobCase("contracts-reward", "contracts_reward", 1, LEAKY_RUN, "slurm", files=REWARD_START),
    JobCase("contracts-reward-local", "contracts_reward", 1, LEAKY_RUN, files=REWARD_START),
    JobCase(
        "contracts-reward-penalized",
        "contracts_reward",
        1,
        PENALIZED_RUN,
        "slurm",
        files=(*REWARD_START, CONTRACTS),
    ),
    JobCase(
        "contracts-reward-no-result",
        "contracts_reward",
        1,
        PENALIZED_RUN,
        "slurm",
        failing="contracts_penalty.py report",
        files=(*REWARD_START, CONTRACTS),
    ),
    JobCase(
        "contracts-rounding", "contracts_rounding", 0, ("contracts_sft", "contracts_grpo"), "slurm"
    ),
    JobCase("contracts-monitors", "contracts_monitors", backend="slurm"),
    JobCase("contracts-sft", "contracts_train", 1, ("--stage", "contracts_sft")),
    JobCase("contracts-sft-shared", "contracts_train", 1, SHARED_WINDOWS),
    JobCase(
        "contracts-sft-seed",
        "contracts_train",
        2,
        ("--stage", "contracts_sft", "--run", "contracts_sft_s43", "--set", "seed=43"),
        backend="slurm",
    ),
    JobCase("contracts-grpo", "contracts_train", 1, ("--stage", "contracts_grpo")),
    JobCase("contracts-grpo-real", "contracts_train", 1, ("--stage", "contracts_grpo_real")),
    JobCase(
        "contracts-grpo-no-trial",
        "contracts_train",
        1,
        ("--stage", "contracts_grpo"),
        failing="train.py micro-batch",
    ),
    JobCase("contracts-predict", "contracts_predict", 1, ("--run", "contracts_sft")),
    JobCase(
        "contracts-predict-test",
        "contracts_predict",
        1,
        ("--run", "base_1_5b", "--split", "test", "--release", "v1"),
        backend="slurm",
    ),
    JobCase("contracts-checkpoints", "contracts_checkpoints", 1, ("--run", "contracts_sft")),
    JobCase("contracts-load", "contracts_load", 1, ("--release", "v1", "--next", "v2")),
    JobCase("contracts-test", "contracts_test", 1, ("--release", "v2"), backend="slurm"),
    JobCase("contracts-demo", "contracts_demo", 0, ("--run", "contracts_sft"), backend="slurm"),
    JobCase(
        "contracts-demo-again",
        "contracts_demo",
        0,
        ("--run", "contracts_sft"),
        files=("contracts-demo/contracts_sft/bundle.json",),
    ),
    JobCase(
        "contracts-demo-time",
        "contracts_demo_time",
        0,
        ("--run", "contracts_sft"),
        backend="slurm",
        files=("contracts-demo/contracts_sft/bundle.json",),
    ),
]
FAILURE_CASES = [
    JobCase(
        "monitors-no-runs",
        "contracts_monitors",
        backend="slurm",
        failing="contracts_monitors.py select",
    ),
    # without names it installs everything, and some environments need a newer driver
    JobCase("setup-old-driver", "setup_envs", 0),
    JobCase(
        "setup-broken-package",
        "setup_envs",
        0,
        ("core", "grpo", "serve-vllm"),
        failing="entry_points grpo",
    ),
    JobCase("quantize-helper-fails", "quantize", quantization="awq", failing="list gpu-models"),
    JobCase("gguf-helper-fails", "gguf", 0, failing="list gguf-models"),
    JobCase("submit-without-partition", "train", 1, ("--stage", "sft"), "slurm", partition=None),
    JobCase(
        "size-check-says-stop",
        "contracts_size",
        1,
        ("--init", "minicpm5_2b"),
        "slurm",
        failing="contracts.py plan",
    ),
    JobCase(
        "size-no-download",
        "contracts_size",
        1,
        ("--init", "minicpm5_2b"),
        "slurm",
        failing="fetch minicpm5_2b",
    ),
    JobCase("size-full-disk", "contracts_size", 1, ("--seed", "43"), "slurm", disk_gb=49),
    JobCase("reward-no-answers", "contracts_reward", 1, LEAKY_RUN, "slurm", files=REWARD_START[:2]),
    JobCase(
        "reward-no-contracts", "contracts_reward", 1, PENALIZED_RUN, "slurm", files=REWARD_START
    ),
    JobCase(
        "reward-training-fails",
        "contracts_reward",
        1,
        LEAKY_RUN,
        "slurm",
        failing="train.py fit",
        files=REWARD_START,
    ),
    JobCase(
        "size-training-fails",
        "contracts_size",
        1,
        ("--seed", "43"),
        "slurm",
        failing="train.py fit",
    ),
]


# ============= Machine =============


def write_script(path: Path, body: str) -> None:
    """Write an executable shell script."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def build_machine(root: Path, base: Path) -> None:
    """Create a copy of the repository, its environments, and the tools a GPU machine provides."""
    repo, platform, tools = base / "repo", base / "platform", base / "tools"
    for name in COPIED:
        source = root / name
        if source.is_dir():
            shutil.copytree(source, repo / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            repo.mkdir(parents=True, exist_ok=True)
            shutil.copy(source, repo / name)
    (repo / "eval/agent_traces/traces.jsonl").write_text("{}\n")

    shim = f'exec "{sys.executable}" "{HERE / "job_shim.py"}"'
    for name in ENVIRONMENTS:
        folder = platform / "envs" / name / "bin"
        write_script(folder / "python", f'{shim} python {name} "$@"')
        write_script(folder / "accelerate", f'{shim} accelerate {name} "$@"')
        (folder / "activate").write_text(f'export PATH="{folder}:$PATH"\n')
    write_script(platform / "llama.cpp/build/bin/llama", "exit 0")
    (platform / "llama.cpp/convert_hf_to_gguf.py").touch()

    # engine clients are found as a command (vllm) or as modules of the running interpreter
    modules = base / "modules"
    for name in ("sglang.benchmark.serving", "lm_eval.__main__"):
        path = modules / (name.replace(".", "/") + ".py")
        path.parent.mkdir(parents=True, exist_ok=True)
        tool = name.removesuffix(".__main__")
        path.write_text(f"from client_stub import main\n\nraise SystemExit(main({tool!r}))\n")
        for parent in path.relative_to(modules).parents:
            if parent != Path("."):
                (modules / parent / "__init__.py").touch()
    shutil.copy(HERE / "client_stub.py", modules / "client_stub.py")
    write_script(
        tools / "vllm",
        f'exec "{sys.executable}" -c "import client_stub; client_stub.main(\'vllm\')" "$@"',
    )
    write_script(
        tools / "nvidia-smi",
        'case "$*" in\n'
        "  *memory.used*) echo 1000 ;;\n"
        '  *--query-gpu*) echo "Test GPU, 570.86.15, 49152" ;;\n'
        '  *) printf "GPU 0: Test GPU\\nGPU 1: Test GPU\\n" ;;\n'
        "esac",
    )
    write_script(
        tools / "sbatch",
        "# runs the submitted script at once, with the variables passed through --export\n"
        f'{shim.removeprefix("exec ")} sbatch none "$@"\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  case "$1" in\n'
        '    --export=ALL,*) export "${1#--export=ALL,}" ;;\n'
        "    --*) ;;\n"
        "    *) break ;;\n"
        "  esac\n"
        "  shift\n"
        "done\n"
        'SLURM_SUBMIT_DIR="$PWD" bash "$@" >&2 || exit 1\n'
        "echo 1",
    )
    write_script(tools / "uv", f'{shim} uv none "$@"')
    write_script(
        tools / "df", 'echo "Filesystem 1024-blocks"; echo "disk 0 0 $((NODE_DISK_GB * 1000000))"'
    )
    write_script(tools / "sleep", "exit 0")


def write_trained_run(platform: Path) -> None:
    """Write the files that identify the checkpoints and releases of a run, without weights."""
    base, run = platform / "hub/base", platform / "checkpoints/contracts_sft"
    base.mkdir(parents=True)
    settings = json.dumps({"base_model_name_or_path": str(base), "r": 32, "lora_alpha": 64})
    for name in ("checkpoint-250", "checkpoint-500", "adapter"):
        (run / name).mkdir(parents=True)
        (run / name / "adapter_config.json").write_text(settings)
        (run / name / "adapter_model.safetensors").touch()
        (run / name / "trainer_state.json").write_text('{"epoch": 1.0}')
    size = len(FEATURES)
    confidence = {
        "features": list(FEATURES),
        "center": [0.0] * size,
        "scale": [1.0] * size,
        "weights": [0.0] * (size + 1),
    }
    for name, rank in (("v1", 32), ("v2", 64)):
        release = {"system": name, "base_model": str(base), "rank": rank, "threshold": 0.5}
        release |= {"confidence": confidence, "split_sha256": "s", "adapter_files": {}}
        release |= {"large_model": "large", "large_settings_sha256": "s"}
        folder = platform / "releases" / name
        (folder / "adapter").mkdir(parents=True)
        (folder / "release.json").write_text(json.dumps(release))
        (folder / "adapter/adapter_config.json").write_text(json.dumps({"r": rank}))


def run_case(base: Path, case: JobCase) -> JobRun:
    """Launch one job through ``scripts/run_job.sh`` and collect what it ran."""
    repo = base / f"repo-{case.backend}-{case.partition}"
    log = base / "calls" / f"{case.name}.jsonl"
    log.parent.mkdir(exist_ok=True)
    # every case has its own data and checkpoints; environments and tools are shared
    platform = base / "roots" / case.name
    platform.mkdir(parents=True)
    for shared in ("envs", "llama.cpp"):
        (platform / shared).symlink_to(base / "platform" / shared)
    (platform / "data/contracts").mkdir(parents=True)
    (platform / "data/contracts/manifest.json").write_text("{}")
    write_trained_run(platform)
    for file in case.files:
        (platform / file).parent.mkdir(parents=True, exist_ok=True)
        (platform / file).touch()
    for name in case.finished:
        folder = platform / "checkpoints/check" / name
        folder.mkdir(parents=True)
        (folder / "DONE").touch()
        if case.merged:
            (folder / "merged").mkdir()
            (folder / "merged/tokenizer.json").touch()
    node = base / "nodes" / case.name
    node.mkdir(parents=True)
    env = {
        "PATH": f"{base / 'tools'}:{os.environ['PATH']}",
        "HOME": str(base),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PYTHONPATH": str(base / "modules"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PLATFORM_ROOT": str(platform),
        "PLATFORM_ENV_FILE": str(base / "no-secrets"),
        "SHIM_LOG": str(log),
        "SHIM_JOB": case.name,
        "SHIM_QUANTIZATION": case.quantization,
        "SHIM_FAIL": case.failing,
        "SLURM_TMPDIR": str(node),
        "NODE_DISK_GB": str(case.disk_gb),
        # as on a cluster whose nodes reach the internet through a proxy, without any exception
        **dict.fromkeys(("http_proxy", "https_proxy"), "http://proxy.invalid:3128"),
        **dict.fromkeys(("GROQ_API_KEY", "HF_TOKEN", "HF_NAMESPACE"), "unused"),
    }
    command = ["bash", "scripts/run_job.sh", case.job, "--gpus", str(case.gpus)]
    completed = subprocess.run(
        [*command, "--", *case.arguments],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=JOB_TIMEOUT_SECONDS,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
    output = completed.stdout + completed.stderr
    left = sorted(path.name for path in node.iterdir())
    return JobRun(completed.returncode, output, calls, node, left)


# ============= Fixtures =============


@pytest.fixture(scope="session")
def job_runs(root: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, JobRun]:
    """Every launch case, run once per session."""
    base = tmp_path_factory.mktemp("machine")
    build_machine(root, base)
    cases = [*JOB_CASES, *FAILURE_CASES]
    for backend, partition in {(case.backend, case.partition) for case in cases}:
        repo = base / f"repo-{backend}-{partition}"
        shutil.copytree(base / "repo", repo)
        path = repo / "configs/compute.yaml"
        compute = yaml.safe_load(path.read_text())
        compute.update(
            backend=backend, gpu_hourly_usd=1.0, price_source="test", price_date="2026-01-01"
        )
        compute["local"]["max_restarts"] = 0
        compute["slurm"].update(partition=partition, cpu_partition="cpu", max_gpus_per_job=2)
        path.write_text(yaml.safe_dump(compute))
        # an earlier comparison of sizes that asks for one more seed
        (repo / "results").mkdir()
        asked = {"metrics": {"next_runs": ["contracts_sft_granite_4_2_8b_s43"]}}
        (repo / "results/contracts_sizes.json").write_text(json.dumps(asked))
        # the check that a run with a penalty is trained against
        saved = {"metrics": {"check": {"limit": 0.5}}}
        (repo / "results/contracts_penalty.json").write_text(json.dumps(saved))
    with ThreadPoolExecutor(WORKERS) as pool:
        runs = pool.map(lambda case: run_case(base, case), cases)
        return {case.name: run for case, run in zip(cases, runs, strict=True)}


@pytest.fixture(scope="session")
def require() -> Callable[[bool, str], None]:
    """Skip when an optional input is missing, or fail when CI declares that it must be there."""

    def check(available: bool, reason: str) -> None:
        if available:
            return
        if os.environ.get(REQUIRE_VARIABLE):
            pytest.fail(reason)
        pytest.skip(reason)

    return check


@pytest.fixture(scope="session")
def engine_source(root: Path, require: Callable[[bool, str], None]) -> Callable[[str], Path]:
    """Return a function that locates the unpacked source of a pinned engine package."""
    from llmplatform.serve.engine_sources import DEFAULT_DESTINATION, PACKAGES, pinned_version

    base = Path(os.environ.get("ENGINE_SOURCE_DIR") or root / DEFAULT_DESTINATION)

    def locate(name: str) -> Path:
        path = base / f"{name}-{pinned_version(root, name)}" / PACKAGES[name][1]
        require(path.is_dir(), f"{path} is missing; run scripts/fetch_engine_sources.py")
        return path

    return locate
