"""Stand-in for the engine clients: records the command and writes a result file.

Installed as the ``vllm`` command and as the ``sglang.benchmark.serving`` and ``lm_eval`` modules.
"""

import json
import os
import sys
from pathlib import Path

LATENCY = {
    "completed": 500,
    "request_throughput": 10.0,
    "output_throughput": 2560.0,
    "median_ttft_ms": 80.0,
    "p95_ttft_ms": 150.0,
    "median_itl_ms": 12.0,
    "p95_itl_ms": 20.0,
    "p95_e2e_latency_ms": 3200.0,
    "p95_e2el_ms": 3200.0,
}

METRICS = [
    "prompt_level_strict_acc,none",
    "exact_match,strict-match",
    "acc,none",
    "acc_norm,none",
]


def value_of(arguments: list[str], flag: str) -> str:
    return arguments[arguments.index(flag) + 1]


def main(tool: str) -> int:
    arguments = sys.argv[1:]
    row = {
        "job": os.environ.get("SHIM_JOB", ""),
        "kind": tool,
        "env": "",
        "argv": arguments,
        "no_proxy": [os.environ.get(name, "") for name in ("no_proxy", "NO_PROXY")],
    }
    with open(os.environ["SHIM_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    if tool == "vllm":
        target = Path(value_of(arguments, "--result-dir"), value_of(arguments, "--result-filename"))
        target.write_text(json.dumps(LATENCY))
    elif tool == "sglang.benchmark.serving":
        Path(value_of(arguments, "--output-file")).write_text(json.dumps(LATENCY) + "\n")
    elif tool == "lm_eval":
        folder = Path(value_of(arguments, "--output_path"))
        folder.mkdir(parents=True, exist_ok=True)
        task = value_of(arguments, "--tasks")
        scores = {task: dict.fromkeys(METRICS, 0.5)}
        (folder / "results_stub.json").write_text(json.dumps({"results": scores}))
    return 0
