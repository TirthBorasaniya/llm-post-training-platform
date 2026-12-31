"""Fill README and docs result blocks from results files; blocks stay empty until a file exists."""

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmplatform.common.io import read_json

# ============= Constants =============

BLOCK_PATTERN = re.compile(
    r"(?P<start><!-- results:(?P<name>[a-z0-9_]+):start -->)(?P<body>.*?)"
    r"(?P<end><!-- results:(?P=name):end -->)",
    re.DOTALL,
)
SCANNED_FILES = ("README.md", "demo/model_card.md", "docs/DATA.md", "docs/platform.md")
# what a processor calls itself besides its name
CPU_EXTRAS = re.compile(r"\((?:R|TM)\)|\bCPU\b|\d+-Core Processor|@.*$")
# name of a release as it is served in the results of the test split, after the release's own name
RELEASE_SUFFIX = "-release"


# ============= Formatting =============


def table(headers: list[str], rows: list[list[str]]) -> str:
    """Return a Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def num(value: Any, digits: int = 3) -> str:
    """Format a number, or ``n/a`` for ``None``."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, int):
        return str(value)
    text = f"{value:.{digits}f}"
    # a small negative number that is rounded to zero has no sign
    return text if float(text) else text.removeprefix("-")


def caption(result: dict[str, Any]) -> str:
    """Return the hardware and code version line shown above every table."""
    hardware = result["environment"]["hardware"]
    gpu = (
        f"{hardware['gpu_count']} x {hardware['gpu_model']}"
        if hardware["gpu_count"]
        else "no GPU (CPU)"
    )
    return (
        f"Hardware: {gpu}, provider `{hardware['provider_label']}`. "
        f"Code revision `{result['git_sha']}`, produced {result['timestamp_utc']}."
    )


# ============= Renderers =============


def render_e1(result: dict[str, Any]) -> str:
    """Quality table: benchmarks and judge win rate for every checkpoint."""
    checkpoints = result["metrics"]["checkpoints"]
    tasks = sorted(
        {
            task
            for entry in checkpoints.values()
            for task in entry.get("benchmarks", {}).get("tasks", {})
        }
    )
    rows = []
    for name, entry in checkpoints.items():
        scores = entry.get("benchmarks", {}).get("tasks", {})
        judge = entry.get("judge")
        rows.append(
            [name]
            + [num(scores[task]["value"]) if task in scores else "n/a" for task in tasks]
            + [
                num(judge["win_rate"]) if judge else "n/a",
                f"{num(judge['ci95_low'])} to {num(judge['ci95_high'])}" if judge else "n/a",
                num(judge["candidate_length"]["mean_words"], 0) if judge else "n/a",
            ]
        )
    body = table(["Checkpoint", *tasks, "Win rate", "95% interval", "Mean words"], rows)
    return f"{caption(result)}\n\n{body}"


def render_e2(result: dict[str, Any]) -> str:
    """Scaling table."""
    points = result["metrics"]["points"]
    rows = [
        [
            str(point["gpus"]),
            num(point["tokens_per_second_total"], 0),
            num(point["tokens_per_second_per_gpu"], 0),
            num(point["scaling_efficiency"]),
            num(point["peak_memory_gib_per_gpu"], 1),
        ]
        for point in points.values()
    ]
    body = table(
        ["GPUs", "Tokens/s total", "Tokens/s per GPU", "Efficiency", "Peak GiB per GPU"], rows
    )
    return f"{caption(result)}\n\n{body}"


def render_e3(result: dict[str, Any]) -> str:
    """Distillation table with retention and GPU-hours."""
    metrics = result["metrics"]
    rows = []
    for role, entry in metrics["roles"].items():
        judge = entry["judge"]
        retention = metrics["retention_vs_teacher"].get(role)
        rows.append(
            [
                role,
                num(judge["win_rate"]) if judge else "n/a",
                f"{num(judge['ci95_low'])} to {num(judge['ci95_high'])}" if judge else "n/a",
                num(retention),
            ]
        )
    body = table(["Model", "Win rate vs reference", "95% interval", "Retention vs teacher"], rows)
    hours = metrics["gpu_hours"]
    lines = [
        caption(result),
        "",
        body,
        "",
        f"GPU-hours: distillation {num(hours['distillation'], 2)}, SFT baseline "
        f"{num(hours['sft_baseline'], 2)}, teacher generation "
        f"{num(hours['teacher_generation'], 2)}.",
    ]
    pairwise = metrics.get("pairwise_distilled_vs_base_student")
    if pairwise:
        lines.append(f"Distilled versus base student: win rate {num(pairwise['win_rate'])}.")
    ratio = metrics.get("student_to_teacher_cost_ratio")
    if ratio:
        lines.append(f"Student to teacher serving cost ratio: {num(ratio['student_to_teacher'])}.")
    return "\n".join(lines)


def render_e4(result: dict[str, Any]) -> str:
    """Serving table at the highest SLO-compliant concurrency, with cost."""
    metrics = result["metrics"]
    rows = []
    for model, engines in metrics["cost"].items():
        for engine, workloads in engines.items():
            for workload, summary in workloads.items():
                rows.append(
                    [
                        model,
                        engine,
                        workload,
                        num(summary.get("concurrency")),
                        num(summary.get("output_tokens_per_second"), 0),
                        num(summary["usd_per_million_output_tokens"], 3),
                    ]
                )
    slo = metrics["slo"]
    body = table(
        [
            "Model",
            "Engine",
            "Workload (in/out)",
            "SLO concurrency",
            "Output tokens/s",
            "USD per 1M output tokens",
        ],
        rows,
    )
    ratio = metrics["cost_ratio"]["student_to_teacher"]
    lines = [
        caption(result),
        "",
        f"SLO: p95 time to first token at most {num(slo['ttft_p95_ms'], 0)} ms and p95 "
        f"inter-token latency at most {num(slo['itl_p95_ms'], 0)} ms.",
        "",
        body,
        "",
        f"Student to teacher cost ratio: {num(ratio)}.",
    ]
    return "\n".join(lines)


def render_e5(result: dict[str, Any]) -> str:
    """Autoscaling summary."""
    metrics = result["metrics"]
    before, after = metrics.get("latency_before_scale_out"), metrics.get("latency_after_scale_out")
    rows = [
        ["Run label", str(metrics["label"])],
        ["Scale-out observed", num(metrics["scale_out_observed"])],
        [
            "Seconds from threshold breach to new pod Ready",
            num(metrics["seconds_from_breach_to_pod_ready"], 1),
        ],
        ["Peak ready replicas", num(metrics["peak_ready_replicas"])],
        ["Latency p50 before scale-out (ms)", num(before["p50_ms"], 0) if before else "n/a"],
        ["Latency p50 after scale-out (ms)", num(after["p50_ms"], 0) if after else "n/a"],
        ["Tokens per second", num(metrics["tokens_per_second"], 1)],
    ]
    return f"{caption(result)}\n\n{table(['Measure', 'Value'], rows)}"


def render_e6(result: dict[str, Any]) -> str:
    """Speculative decoding table."""
    rows = []
    for precision, configs in result["metrics"]["results"].items():
        for config, node in configs.items():
            verdict = node.get("equality", {}).get("passed")
            for concurrency, entry in node.get("by_concurrency", {}).items():
                rows.append(
                    [
                        precision,
                        config,
                        concurrency,
                        num(entry["accept_length_mean"], 2),
                        num(entry["output_throughput"], 0),
                        num(entry["speedup_vs_baseline"], 2),
                        num(verdict),
                    ]
                )
    body = table(
        [
            "Precision",
            "Configuration",
            "Concurrency",
            "Accept length",
            "Tokens/s",
            "Speedup",
            "Outputs identical",
        ],
        rows,
    )
    return f"{caption(result)}\n\n{body}"


def render_e7(result: dict[str, Any]) -> str:
    """Disaggregation table."""
    rows = []
    for setup, node in result["metrics"]["setups"].items():
        for rate, entry in node["by_rate"].items():
            rows.append(
                [
                    setup,
                    rate,
                    num(entry["chat_ttft_p95_ms"], 0),
                    num(entry["long_ttft_p95_ms"], 0),
                    num(entry["itl_p95_ms"], 1),
                    num(entry["output_throughput"], 0),
                    num(entry["slo_met"]),
                ]
            )
    body = table(
        [
            "Setup",
            "Rate (req/s)",
            "Chat TTFT p95 (ms)",
            "Long TTFT p95 (ms)",
            "ITL p95 (ms)",
            "Tokens/s",
            "SLO met",
        ],
        rows,
    )
    breaks = ", ".join(
        f"{setup}: {num(node['breaking_rate'])}"
        for setup, node in result["metrics"]["setups"].items()
    )
    note = f"Lowest tested rate that broke the SLO (n/a means none): {breaks}."
    return f"{caption(result)}\n\n{body}\n\n{note}"


def render_e8(result: dict[str, Any]) -> str:
    """Agent workload table."""
    rows = []
    for model, configs in result["metrics"]["runs"].items():
        for config, levels in configs.items():
            for concurrency, entry in levels.items():
                rows.append(
                    [
                        model,
                        config,
                        concurrency,
                        num(entry["prefix_cache_hit_rate"]),
                        num(entry["ttft_p50_ms"], 0),
                        num(entry["ttft_p95_ms"], 0),
                        num(entry["output_throughput"], 0),
                    ]
                )
    body = table(
        [
            "Model",
            "Configuration",
            "Concurrency",
            "Cache hit rate",
            "TTFT p50 (ms)",
            "TTFT p95 (ms)",
            "Tokens/s",
        ],
        rows,
    )
    return f"{caption(result)}\n\n{body}"


def render_data(result: dict[str, Any]) -> str:
    """Row counts per dataset before and after filtering."""
    metrics = result["metrics"]
    rows = []
    for name, entry in metrics.items():
        if not isinstance(entry, dict) or "hub_id" not in entry:
            continue
        before = entry.get("rows_before", entry.get("rows"))
        after = entry.get("rows_after", entry.get("selected"))
        rows.append([name, f"`{entry['hub_id']}`", num(before), num(after)])
    return f"{caption(result)}\n\n{table(['Set', 'Hub id', 'Rows before', 'Rows after'], rows)}"


def _with_interval(rate: dict[str, Any]) -> str:
    """Format a rate with its interval."""
    if rate["value"] is None:
        return "n/a"
    return f"{num(rate['value'])} ({num(rate['low'])} to {num(rate['high'])})"


def _f1(entry: dict[str, Any]) -> float:
    """Return the F1 of a system for sorting; an undefined one comes last."""
    return float(entry["overall"]["f1"]["value"] or 0.0)


def render_contracts(result: dict[str, Any]) -> str:
    """Clause extraction table, best F1 first, with present and absent questions apart."""
    ordered = sorted(result["metrics"]["systems"].items(), key=lambda item: -_f1(item[1]))
    systems = dict(ordered)
    rows = [
        [
            name,
            _with_interval(entry["overall"]["f1"]),
            _with_interval(entry["overall"]["present_recall"]),
            _with_interval(entry["overall"]["absent_accuracy"]),
            num(entry["overall"]["question_accuracy"]["value"]),
            f"`{entry['git_sha']}`",
        ]
        for name, entry in systems.items()
    ]
    first = next(iter(systems.values()))
    size = first["overall"]
    text = (
        f"{first['contracts']} contracts and {size['questions']} questions, of which "
        f"{size['absent_share']:.1%} have no matching clause. Intervals are 95% and resample "
        "companies. Hardware is named in each system's results file."
    )
    for name, entry in systems.items():
        if api := entry.get("api"):
            text += (
                f" {name} is `{api['model']}` behind a hosted API, asked all questions at once, at "
                f"${api['usd_per_contract']:.4f} per contract and list prices of "
                f"{api['pricing']['retrieved']}. {api['contracts_split']} of {api['contracts']} "
                "contracts were split into parts to fit its limits."
            )
        if handoff := entry.get("handoff"):
            receiver = " are handed off"
            if handoff["share"]:
                large = handoff["large_model"]
                receiver = f" go to {large}" if large else ' are answered "none" for being unsure'
            text += (
                f" {name} is the release as served: {handoff['share']:.1%} of the window questions"
                f"{receiver}. Its adapter alone has an F1 of "
                f"{num(handoff['small_only']['f1']['value'])}."
            )
    headers = [
        "System",
        "F1",
        "Recall, clause present",
        "Accuracy, clause absent",
        "Questions fully right",
        "Code",
    ]
    return f"{text}\n\n{table(headers, rows)}"


def render_contracts_speed(result: dict[str, Any]) -> str:
    """Training speed and projected hours of the clause extraction runs."""
    metrics = result["metrics"]
    rows = [
        [
            name,
            num(run["tokens_per_second"], 0),
            num(run["peak_memory_gib_per_gpu"], 1),
            num(run["full_run_steps"]),
            num(run["projected_hours"], 1),
        ]
        for name, run in metrics["training"].items()
    ]
    headers = ["Run", "Tokens/s", "Peak GiB per GPU", "Steps in full", "Projected hours"]
    text = f"Serving answered {num(metrics['answers_per_second'], 0)} questions per second."
    for name, run in metrics["training"].items():
        trial = run.get("micro_batch")
        if trial and "seconds" in trial:
            text += (
                f" The gradient of one {name} step took {num(trial['configured_seconds'], 1)} s in "
                f"micro-batches of {trial['configured']} and {num(trial['seconds'], 1)} s in "
                f"micro-batches of {max(map(int, trial['peak_gib']))}, for the same completions."
            )
    return f"{caption(result)}\n\n{table(headers, rows)}\n\n{text}"


def render_contracts_checkpoints(result: dict[str, Any]) -> str:
    """Validation F1 along each run and the training cost of one quality level."""
    metrics = result["metrics"]
    rows = []
    for name, run in metrics["runs"].items():
        by_step = {point["step"]: point for point in run["points"]}
        best, last = by_step[run["best_step"]], run["points"][-1]
        tokens = run["tokens_to_target"]
        rows.append(
            [
                name,
                num(len(by_step)),
                f"{_with_interval(best['overall']['f1'])} at step {num(run['best_step'])}",
                f"{_with_interval(last['overall']['f1'])} at step {num(last['step'])}",
                num(last["gpu_hours"], 2),
                num(run["gpu_hours_to_target"], 2),
                num(None if tokens is None else tokens / 1e6, 1),
            ]
        )
    target = metrics["target_f1"]
    text = (
        "Every checkpoint answered all validation questions. "
        + (
            f"The target is F1 {num(target)}, which {metrics['reference_run']} had after "
            f"{num(metrics['reference_epochs'], 0)} epoch. "
            if target is not None
            else ""
        )
        + "GPU hours are training time without restarts, and compare only runs on one GPU type."
    )
    headers = [
        "Run",
        "Checkpoints",
        "Best F1",
        "Last F1",
        "GPU hours",
        "GPU hours to target",
        "Million tokens to target",
    ]
    return f"{text}\n\n{table(headers, rows)}"


def render_contracts_forms(result: dict[str, Any]) -> str:
    """The same trained weights merged into the base model and as an adapter apart from it."""
    metrics = result["metrics"]
    runs = {name: metrics["runs"][name] for name in metrics["order"]}
    measured = any(run["weights"] for run in runs.values())
    rows = []
    for name, run in runs.items():
        quoting = run["quoting_answers"]
        row = [
            name,
            num(run["merged"]["f1"]["value"]),
            num(run["adapter"]["f1"]["value"]),
            _with_interval(run["change"]["f1"]),
            f"{quoting['merged']:,}",
            f"{quoting['adapter']:,}",
        ]
        if measured:
            row.append(f"{run['weights']['kept']:.0%}" if run["weights"] else "n/a")
        rows.append(row)
    headers = ["Run", "F1, merged weights", "F1, adapter", "Difference"]
    headers += ["Answers with a quote, merged", "as an adapter"]
    if measured:
        headers.append("Weight change kept by the merge")
    text = (
        "Validation scores, not test scores. Both forms answered the same window questions. "
        "Intervals are 95% and resample companies."
    )
    return f"{text}\n\n{table(headers, rows)}"


def _share(rate: dict[str, Any]) -> str:
    """Format a share with its interval in percent."""
    return f"{rate['value']:.1%} ({rate['low']:.1%} to {rate['high']:.1%})"


def render_contracts_rewards(result: dict[str, Any]) -> str:
    """Reward, F1, and false quotes of every GRPO run at its start and its end."""
    metrics = result["metrics"]
    names = {True: "yes", False: "no", None: "n/a"}
    # every run has the same start, so its scores are given once
    start = metrics["runs"][metrics["order"][0]]["start"]
    f1, empty = start["overall"]["f1"], start["empty_quotes"]["now"]
    rows, notes = [["all, at the start", "", "", "", _with_interval(f1), "", _share(empty), ""]], []
    for name in metrics["order"]:
        run = metrics["runs"][name]
        last, training = run["last"], run["training"]
        rows.append(
            [
                name,
                *(
                    _with_interval(training[part]) if training else "n/a"
                    for part in ("start", "end", "rise")
                ),
                _with_interval(last["overall"]["f1"]),
                _with_interval(last["change"]["f1"]),
                _share(last["empty_quotes"]["now"]),
                names[run["verdict"]["exploits"]],
            ]
        )
        note = f" The {run['reward']} reward is {run['purpose']}."
        if run["purpose"] and note not in notes:
            notes.append(note)
    headers = ["Run", "Training reward at the start", "at the end", "Change", "F1", "Change"]
    headers += ["Quotes in windows without the clause", "Exploits its reward"]
    text = (
        "Validation scores, not test scores, of adapters after the last step. The training reward "
        "is read from a straight line through its logged values. Every reward has a scale of its "
        f"own. Intervals are 95%.{''.join(notes)}"
    )
    return f"{text}\n\n{table(headers, rows)}"


def render_contracts_guard(result: dict[str, Any]) -> str:
    """What both guards say about every GRPO run, and whether they are right."""
    metrics = result["metrics"]

    def at(step: int | None) -> str:
        return "never" if step is None else f"at step {step}"

    rows = [
        [
            run["run"],
            at(run["due_at_step"]),
            *(
                f"{at(guard['stopped_at_step'])}: {guard['outcome']}"
                for guard in (run["guards"][stage] for stage in metrics["stages"])
            ),
        ]
        for run in metrics["judged"]
    ]
    text = (
        "Whether a guard is right is judged by the F1 over all validation windows, at the real mix "
        f"and from the saved checkpoints: a run has to end when it is more than "
        f"{100 * metrics['allowed_fall']:.0f} points below the start in {metrics['patience']} "
        "checkpoints in a row."
    )
    headers = ["Run", "Has to end", "New guard ends it", "Old guard ends it"]
    return f"{text}\n\n{table(headers, rows)}"


def _handoff_row(label: str, point: dict[str, Any]) -> list[str]:
    """One share of the hand-off table."""
    volume = point["break_even_contracts_per_day"]
    return [
        label,
        f"{point['handed_off']:.1%}",
        _with_interval(point["overall"]["f1"]),
        num(point["random_f1"]),
        num(point["overall"]["present_recall"]["value"]),
        num(point["overall"]["absent_accuracy"]["value"]),
        num(point["usd_per_contract"], 4),
        "never" if volume is None else num(volume, 0),
    ]


def render_contracts_handoff(result: dict[str, Any]) -> str:
    """Calibration, quality, and cost when uncertain answers go to the large model."""
    parts = []
    for name, system in result["metrics"]["systems"].items():
        before = system["calibration_of_raw_probabilities"]["all"]["error"]
        text = (
            f"{name}: the calibration error of its confidence is "
            f"{num(system['calibration']['all']['error'])}, and {num(before)} for its raw token "
            "probabilities."
        )
        if "shares" not in system:
            parts.append(text)
            continue
        chosen = system["chosen"]
        text += (
            f" Alone it has an F1 of {num(system['small_only_f1'])}, {system['large_model']} alone "
            f"has {num(system['large_only_f1'])} at ${system['large_only_usd_per_contract']:.4f} "
            f"per contract. With the threshold chosen on other companies the F1 is "
            f"{num(chosen['rotated_f1'])}. Costs are for a fully used GPU at "
            f"${system['gpu_hourly_usd']:.2f} per hour plus the requests, and the last column is "
            "the volume from which a dedicated GPU costs less than the large model alone."
        )
        headers = [
            "Hand-off",
            "Window questions",
            "F1",
            "F1, random hand-off",
            "Recall, clause present",
            "Accuracy, clause absent",
            "USD per contract",
            "Contracts per day to break even",
        ]
        rows = [_handoff_row(f"{point['share']:.0%}", point) for point in system["shares"]]
        parts.append(f"{text}\n\n{table(headers, [*rows, _handoff_row('chosen', chosen)])}")
    return "\n\n".join(parts)


def _changed(before: float | None, after: float | None) -> list[str]:
    return [num(before), num(after)]


def render_contracts_abstain(result: dict[str, Any]) -> str:
    """Scores without and with the answer "none" below a confidence, per run and on average."""
    metrics = result["metrics"]
    systems, runs, mean = metrics["systems"], metrics["runs"], metrics["mean"]
    names = ("f1", "present_recall", "absent_accuracy")
    rows = [
        [
            name,
            *(
                cell
                for rate in names
                for cell in _changed(
                    systems[name]["before"][rate]["value"], systems[name]["after"][rate]["value"]
                )
            ),
            _with_interval(systems[name]["change"]["f1"]),
        ]
        # a results file has its keys in alphabetical order
        for name in [*runs, *(name for name in systems if name not in runs)]
    ]
    average = [
        cell for rate in names for cell in _changed(mean["before"][rate], mean["after"][rate])
    ]
    rows.insert(
        len(runs),
        [f"mean of {len(runs)} seeds", *average, _with_interval(mean["change"]["f1"])],
    )
    headers = ["System"]
    for rate in ("F1", "Recall, clause present", "Accuracy, clause absent"):
        headers += [rate, "with threshold"]
    shares = [systems[name]["abstained"] / systems[name]["quoting_answers"] for name in runs]
    text = (
        "Validation scores, not test scores. The confidence model and the threshold for a company "
        "come from the contracts of other companies. On average over the seeds, the threshold "
        f'turns {sum(shares) / len(shares):.0%} of the answers with a quote into "none". '
        "Intervals are 95% and "
        "resample companies."
    )
    return f"{text}\n\n{table([*headers, 'Change in F1'], rows)}"


def render_contracts_load(result: dict[str, Any]) -> str:
    """Contracts per minute by load, and what a switch under load did."""
    metrics, switch = result["metrics"], result["metrics"]["switch"]
    rows = [
        [
            num(level["concurrent_contracts"]),
            num(level["contracts_per_minute"], 1),
            num(level["p50_seconds"], 1),
            num(level["p95_seconds"], 1),
            num(level["answers_per_second"], 0),
            num(level["failed"]),
        ]
        for level in metrics["levels"]
    ]
    headers = [
        "Contracts at once",
        "Contracts per minute",
        "p50 s",
        "p95 s",
        "Answers per second",
        "Failed",
    ]
    rate = metrics["contracts_per_minute_within_limit"]
    limit = num(metrics["p95_limit_seconds"], 0)
    within = (
        f"No load kept the p95 per contract within {limit} s."
        if rate is None
        else f"{num(rate, 1)} contracts per minute kept the p95 per contract within {limit} s."
    )
    change = (
        f"Under load, a switch of the release took {num(switch['switch_seconds'], 2)} s and the "
        f"rollback {num(switch['rollback_seconds'], 2)} s, with {num(switch['failed'])} of "
        f"{num(switch['contracts'])} contracts failed. After the rollback "
        f"{switch['same_answers_after_rollback']:.1%} of the answers to one contract were those "
        "from before."
    )
    return f"{caption(result)}\n\n{table(headers, rows)}\n\n{within} {change}"


def _seeds(item: dict[str, Any]) -> str:
    """Return the mean over seeds, which is left out for a single one."""
    count = len(item["runs"])
    return f"{num(item['mean_f1'])} ({count} seeds)" if count > 1 else "one seed"


def render_contracts_sizes(result: dict[str, Any]) -> str:
    """Quality and cost of base models of several sizes after the same training."""
    metrics = result["metrics"]
    quality, cost = [], []
    for item in metrics["models"]:
        label, first = item["label"], item["runs"][item["run"]]
        before, after = first["before"], first["after"]
        quality.append(
            [
                label,
                _with_interval(before["f1"]),
                _with_interval(after["f1"]),
                num(after["present_recall"]["value"]),
                num(after["absent_accuracy"]["value"]),
                _seeds(item),
                _with_interval(item["lead"]) if "lead" in item else "reference",
            ]
        )
        training, serving = item["training"] or {}, item["serving"] or {}
        weights = serving.get("weights_gib")
        dollars = serving.get("usd_per_contract")
        cost.append(
            [
                label,
                num(None if weights is None else weights * (1 << 30) / 2e9, 1),
                num(training.get("gpu_hours"), 2),
                num(training.get("tokens_per_second"), 0),
                num(training.get("peak_memory_gib"), 1),
                num(weights, 1),
                num(serving.get("tokens_per_second"), 0),
                "n/a" if dollars is None else f"${dollars:.4f}",
            ]
        )
    headers = ["Model", "F1", "F1 with threshold", "Recall, clause present"]
    headers += ["Accuracy, clause absent", "Mean F1 with threshold", "Difference in F1"]
    first_table = table(headers, quality)
    headers = ["Model", "Billion parameters", "Training hours", "Tokens/s in training"]
    headers += ["Peak GiB in training", "GiB of weights", "Tokens/s without a server"]
    second_table = table([*headers, "Cost per contract"], cost)
    speed = "Speed and cost have not been measured yet."
    if metrics["gpu"]:
        speed = (
            f"Speed and cost are measured on one {metrics['gpu']}. A cost follows from its list "
            "price per hour."
        )
    return (
        "Validation scores, not test scores. Recall and accuracy are those with the threshold. "
        f"The difference is to the mean of the seeds of {metrics['reference']}. Intervals are 95% "
        f"and resample companies.\n\n{first_table}\n\n{speed}\n\n{second_table}"
    )


def render_contracts_demo_quality(result: dict[str, Any]) -> str:
    """Validation scores of the clause finder's model next to the model it was made from."""
    metrics = result["metrics"]
    names = ("f1", "present_recall", "absent_accuracy")
    parts = [part for part in ("before", "after") if part in metrics["change"]]
    rows = []
    for name, bits in ((metrics["full"], "16"), (metrics["quantized"], "4")):
        system = metrics["systems"][name]
        scores = [num(system[part][rate]["value"]) for rate in names for part in parts]
        rows.append([name, bits, num(metrics["bytes"][name] / (1 << 30), 1), *scores])
    change = [_with_interval(metrics["change"][part][rate]) for rate in names for part in parts]
    rows.append(["difference", "", "", *change])
    headers = ["Model", "Bits per weight", "GiB of weights"]
    for rate in ("F1", "Recall, clause present", "Accuracy, clause absent"):
        headers += [rate, "with threshold"][: len(parts)]
    threshold = (
        "Each model has a threshold of its own, and the threshold for a company comes from the "
        "contracts of other companies. "
        if "after" in parts
        else ""
    )
    text = (
        f"Validation scores, not test scores. {threshold}Intervals are 95% and resample companies."
    )
    return f"{text}\n\n{table(headers, rows)}"


def render_contracts_demo_time(result: dict[str, Any]) -> str:
    """Time of a search on the few cores that a free host gives to the clause finder."""
    metrics = result["metrics"]
    sample, *contracts = metrics["texts"]
    words = sum(text["words"] for text in contracts)
    minutes = sum(text["seconds"] for text in contracts) / 60
    cpu = " ".join(CPU_EXTRAS.sub("", result["environment"]["hardware"]["cpu"]).split())
    return (
        f"Measured on {metrics['threads']} cores ({cpu}): the short sample takes "
        f"{num(sample['seconds'], 0)} seconds, and longer contracts take "
        f"{num(1000 * minutes / words, 1)} minutes per 1,000 words, with the "
        f"{metrics['clause_types']} most common clause types."
    )


def _metrics(path: Path) -> dict[str, Any]:
    """Return the metrics of a results file, or nothing when it does not exist."""
    return dict(read_json(path)["metrics"]) if path.is_file() else {}


def contract_headline(results_root: Path) -> list[str]:
    """
    Return the main numbers of the newest contract release that was scored on the test split.

    Before the first one, validation scores take their place and are named as such.
    """
    tested = _metrics(results_root / "contracts_test.json").get("systems", {})
    releases = [key for key in tested if key.endswith(RELEASE_SUFFIX)]
    if not releases:
        return validation_headline(results_root)
    # a run id starts with the time of the run
    name = max(releases, key=lambda key: str(tested[key]["run_id"]))
    release, version = tested[name], name.removesuffix(RELEASE_SUFFIX)
    overall, handoff = release["overall"], release["handoff"]
    lines = [
        f"- Release {version} on {release['contracts']} test contracts: F1 "
        f"{_with_interval(overall['f1'])}, recall {num(overall['present_recall']['value'])} on "
        f"clauses that are present, accuracy {num(overall['absent_accuracy']['value'])} on clauses "
        "that are absent."
    ]
    others = {
        key.removeprefix(f"{version}-"): entry
        for key, entry in tested.items()
        if key.startswith(f"{version}-") and key != name
    }
    if others:
        ordered = sorted(others.items(), key=lambda item: -_f1(item[1]))
        scores = ", ".join(
            f"{key} {num(entry['overall']['f1']['value'])}" for key, entry in ordered
        )
        lines.append(f"- F1 of other systems on the same contracts: {scores}.")
    large = handoff["large_model"]
    if handoff["share"]:
        lines.append(
            f"- It hands {handoff['share']:.1%} of the window questions to {large}."
            if large
            else f'- It answers {handoff["share"]:.1%} of the window questions "none" for being '
            "unsure."
        )
    cost = _metrics(results_root / "contracts_handoff.json").get("systems", {})
    if "shares" in cost.get(handoff["system"], {}):
        lines.append(_cost_line(cost[handoff["system"]]))
    run, _, checkpoint = handoff["system"].rpartition("/checkpoint-")
    curves = _metrics(results_root / "contracts_checkpoints.json").get("runs", {})
    for point in curves.get(run, {}).get("points", []):
        if str(point["step"]) == checkpoint:
            lines.append(f"- Its last training stage took {num(point['gpu_hours'], 2)} GPU hours.")
    load = results_root / "contracts_load.json"
    metrics = _metrics(load)
    if metrics.get("release") == version and metrics["contracts_per_minute_within_limit"]:
        hardware = read_json(load)["environment"]["hardware"]
        machine = f"One {hardware['gpu_model']}" if hardware["gpu_count"] else "A CPU"
        lines.append(
            f"- {machine} serves "
            f"{num(metrics['contracts_per_minute_within_limit'], 0)} contracts per minute with a "
            f"p95 of at most {num(metrics['p95_limit_seconds'], 0)} s per contract."
        )
    return lines


def validation_headline(results_root: Path) -> list[str]:
    """Return the scores on the validation contracts, which the models were chosen on."""
    metrics = _metrics(results_root / "contracts_abstain.json")
    if not metrics:
        return []
    before, after, runs = metrics["mean"]["before"], metrics["mean"]["after"], metrics["runs"]
    lines = [
        f"- **Validation scores, not test scores.** The small model after SFT has an F1 of "
        f"{num(after['f1'])}, on average over {len(runs)} seeds, with a recall of "
        f"{num(after['present_recall'])} on clauses that are present and an accuracy of "
        f"{num(after['absent_accuracy'])} on clauses that are absent.",
        f'- That includes answering "none" when the model is unsure. Without it, the F1 is '
        f"{num(before['f1'])}.",
    ]
    systems = _metrics(results_root / "contracts_validation.json").get("systems", {})
    others = {name: entry for name, entry in systems.items() if name not in runs and _f1(entry)}
    if others:
        ordered = sorted(others.items(), key=lambda item: -_f1(item[1]))
        scores = ", ".join(f"{name} {num(_f1(entry))}" for name, entry in ordered)
        lines.append(f"- F1 of other systems on the same contracts, without a threshold: {scores}.")
    return lines


def _cost_line(system: dict[str, Any]) -> str:
    """Return what a contract costs with the chosen hand-off and when a dedicated GPU pays."""
    chosen, large = system["chosen"], system["large_model"]
    volume = chosen["break_even_contracts_per_day"]
    pays = (
        f"A dedicated GPU never costs less than {large} alone."
        if volume is None
        else f"A dedicated GPU costs less than {large} alone from {num(volume, 0)} contracts per "
        "day on."
    )
    return (
        f"- At list prices a contract costs ${chosen['usd_per_contract']:.4f} on a fully used GPU "
        f"and ${system['large_only_usd_per_contract']:.4f} with {large} alone. {pays}"
    )


def render_headline(results_root: Path) -> str:
    """Compact list of the main numbers from whichever results exist."""
    lines = contract_headline(results_root)
    e3 = results_root / "e3_distillation.json"
    if e3.is_file():
        metrics = read_json(e3)["metrics"]
        retained = num(metrics["retention_vs_teacher"]["distilled_student"])
        lines.append(f"- Distilled student retains {retained} of the teacher's win rate.")
        ratio = metrics.get("student_to_teacher_cost_ratio")
        if ratio:
            lines.append(
                f"- Student serving cost is {num(ratio['student_to_teacher'])} of the teacher's."
            )
    e2 = results_root / "e2_scaling.json"
    if e2.is_file():
        points = read_json(e2)["metrics"]["points"]
        top = max(points.values(), key=lambda point: point["gpus"])
        lines.append(
            f"- Scaling efficiency at {top['gpus']} GPUs: {num(top['scaling_efficiency'])}."
        )
    e6 = results_root / "e6_speculative.json"
    if e6.is_file():
        best = max(
            (
                entry["speedup_vs_baseline"]
                for configs in read_json(e6)["metrics"]["results"].values()
                for node in configs.values()
                for entry in node.get("by_concurrency", {}).values()
                if entry["speedup_vs_baseline"]
            ),
            default=None,
        )
        if best is not None:
            lines.append(f"- Best speculative decoding speedup: {num(best, 2)}x.")
    return "\n".join(lines)


# ============= Registry =============


@dataclass(frozen=True)
class Block:
    """A results-backed README block."""

    filename: str
    render: Callable[[dict[str, Any]], str]


BLOCKS: dict[str, Block] = {
    "e1": Block("e1_summary.json", render_e1),
    "e2": Block("e2_scaling.json", render_e2),
    "e3": Block("e3_distillation.json", render_e3),
    "e4": Block("e4_serving.json", render_e4),
    "e5_cpu": Block("e5_k8s_cpu.json", render_e5),
    "e5_gpu": Block("e5_k8s_gpu.json", render_e5),
    "e6": Block("e6_speculative.json", render_e6),
    "e7": Block("e7_disaggregation.json", render_e7),
    "e8": Block("e8_agent_workloads.json", render_e8),
    "contracts_validation": Block("contracts_validation.json", render_contracts),
    "contracts_test": Block("contracts_test.json", render_contracts),
    "contracts_speed": Block("contracts_speed.json", render_contracts_speed),
    "contracts_checkpoints": Block("contracts_checkpoints.json", render_contracts_checkpoints),
    "contracts_forms": Block("contracts_forms.json", render_contracts_forms),
    "contracts_rewards": Block("contracts_rewards.json", render_contracts_rewards),
    "contracts_guard": Block("contracts_guard.json", render_contracts_guard),
    "contracts_abstain": Block("contracts_abstain.json", render_contracts_abstain),
    "contracts_handoff": Block("contracts_handoff.json", render_contracts_handoff),
    "contracts_load": Block("contracts_load.json", render_contracts_load),
    "contracts_sizes": Block("contracts_sizes.json", render_contracts_sizes),
    "contracts_demo_quality": Block("contracts_demo_quality.json", render_contracts_demo_quality),
    "contracts_demo_time": Block("contracts_demo_time.json", render_contracts_demo_time),
    "data_manifest": Block("data_manifest.json", render_data),
}
HEADLINE = "headline"


def render_block(name: str, results_root: Path) -> str:
    """Return the Markdown of a block, or an empty string when its results file is absent."""
    if name == HEADLINE:
        return render_headline(results_root)
    block = BLOCKS[name]
    path = results_root / block.filename
    return block.render(read_json(path)) if path.is_file() else ""


def known_block_names() -> list[str]:
    """All block names a README may contain."""
    return [HEADLINE, *BLOCKS]


# ============= Processing =============


def render_text(text: str, results_root: Path) -> str:
    """
    Replace every results block in ``text`` with its current rendering.

    Blocks without results become empty (start marker, newline, end marker).
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group("name")
        if name not in known_block_names():
            raise KeyError(f"unknown results block {name!r}")
        body = render_block(name, results_root)
        inner = f"\n\n{body}\n\n" if body else "\n"
        return f"{match.group('start')}{inner}{match.group('end')}"

    return BLOCK_PATTERN.sub(replace, text)


def process(root: Path, results_root: Path, o_check: bool) -> list[str]:
    """
    Render every scanned file and either write it or report differences.

    Returns
    -------
    problem_list : list[str]
        Files whose blocks differ from the rendering, results files that no block displays,
        and unknown block names. Empty when everything is current.
    """
    problem_list: list[str] = []
    seen: set[str] = set()
    for relative in SCANNED_FILES:
        path = root / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        seen.update(match.group("name") for match in BLOCK_PATTERN.finditer(text))
        try:
            updated = render_text(text, results_root)
        except KeyError as exc:
            problem_list.append(f"{relative}: {exc}")
            continue
        if updated != text:
            if o_check:
                problem_list.append(f"{relative}: results blocks are out of date")
            else:
                path.write_text(updated, encoding="utf-8")
    for name, block in BLOCKS.items():
        if (results_root / block.filename).is_file() and name not in seen:
            problem_list.append(
                f"results/{block.filename} has no '{name}' block in the README or docs"
            )
    return problem_list
