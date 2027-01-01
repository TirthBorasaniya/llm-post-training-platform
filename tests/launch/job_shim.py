"""Stand-in for the interpreters and tools of a GPU machine, used to run job scripts on a CPU.

Usage: job_shim.py TOOL ENVIRONMENT ARGUMENTS...

Every call is appended to ``$SHIM_LOG``. Commands that need no model run for real, so the job
scripts receive real launch arguments. Servers, training, and model loading are recorded only. A
merge leaves the folder that later steps look for, and so does a run of the comparison of rewards.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ============= Constants =============

HELPER_MODULES = {
    "llmplatform.common.compute",
    "llmplatform.common.models",
    "llmplatform.bench.models",
    "llmplatform.eval.variants",
}
# platform commands that need no model; engine clients that they run are replaced separately
REAL_COMMANDS = {
    ("scripts/contracts.py", "check-part"),
    ("scripts/contracts_release.py", "server-args"),
    ("scripts/contracts_release.py", "release-args"),
    ("scripts/contracts_release.py", "sizes-run"),
    ("scripts/contracts_rewards.py", "open"),
    ("scripts/contracts_rewards.py", "run-args"),
    ("scripts/contracts_rewards.py", "inputs"),
    ("scripts/contracts_monitors.py", "text-model"),
    ("scripts/bench.py", "grid"),
    ("scripts/eval.py", "benchmarks"),
    ("scripts/quantize.py", "list"),
}


# ============= Behavior =============


def record(kind: str, environment: str, command: list[str]) -> None:
    """Append one call to the log; the write is a single line, so parallel jobs do not mix."""
    row = {
        "job": os.environ.get("SHIM_JOB", ""),
        "kind": kind,
        "env": environment,
        "argv": command,
        "no_proxy": [os.environ.get(name, "") for name in ("no_proxy", "NO_PROXY")],
        "mlflow": {name: value for name, value in os.environ.items() if "MLFLOW" in name},
        "hf_home": os.environ.get("HF_HOME", ""),
        "node_dir": os.environ.get("LLMPLATFORM_NODE_DIR", ""),
        "vllm_cache": os.environ.get("VLLM_CACHE_ROOT", ""),
        "xet": "HF_HUB_DISABLE_XET" not in os.environ,
    }
    with open(os.environ["SHIM_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def run_with_server(arguments: list[str], environment: str) -> int:
    """Record the server command the launcher would start, then run the client command."""
    from llmplatform.serve.engines import build_command
    from llmplatform.serve.launch import build_parser, spec_from_args, substitute

    options = build_parser().parse_args(arguments)
    spec = spec_from_args(options)
    record("server", environment, build_command(spec))
    client = options.command[1:] if options.command[:1] == ["--"] else options.command
    return subprocess.run(substitute(client, spec), check=False).returncode


def main() -> int:
    tool, environment, *arguments = sys.argv[1:]
    record(tool, environment, arguments)
    failing = os.environ.get("SHIM_FAIL")
    if failing and failing in " ".join(arguments):
        return 1
    if tool != "python" or not arguments:
        return 0
    if arguments[:3] == ["-m", "llmplatform.common.models", "fetch"]:
        print(f"/hub/{arguments[3]}")
        return 0
    if arguments[:2] == ["scripts/train.py", "merge"] and "--merged-dir" in arguments:
        merged = Path(arguments[arguments.index("--merged-dir") + 1])
        merged.mkdir(parents=True, exist_ok=True)
        (merged / "tokenizer.json").touch()
    if arguments[:2] == ["scripts/train.py", "fit"] and "--model-copy" in arguments:
        # a checkpoint like those of the SFT run on this machine
        run = Path(arguments[arguments.index("--output-dir") + 1])
        shutil.copytree(run.with_name("contracts_sft") / "checkpoint-250", run / "checkpoint-50")
    if arguments[0] == "-m" and arguments[1] in HELPER_MODULES:
        os.execv(sys.executable, [sys.executable, *arguments])
    if arguments[:2] == ["-m", "llmplatform.serve.launch"]:
        return run_with_server(arguments[2:], environment)
    if arguments[:3] == ["scripts/quantize.py", "plan", "--method-only"]:
        print(os.environ["SHIM_QUANTIZATION"])
        return 0
    if tuple(arguments[:2]) in REAL_COMMANDS:
        os.execv(sys.executable, [sys.executable, *arguments])
    return 0


if __name__ == "__main__":
    sys.exit(main())
