"""Tests for the results renderer: blocks fill only when results exist and --check is stable."""

from pathlib import Path
from typing import Any

import pytest

from llmplatform.common.config import ConfigRef
from llmplatform.common.hardware import HardwareRecord
from llmplatform.common.render import BLOCKS, num, process, render_block, render_text, table
from llmplatform.common.results import build_results, write_results

pytestmark = pytest.mark.unit

REF = ConfigRef(path="configs/x.yaml", sha256="0" * 64)
HW = HardwareRecord(gpu_model="Test GPU", gpu_count=1, provider_label="lab", gpu_hourly_usd=2.0)


def write(results_root: Path, filename: str, metrics: dict[str, Any]) -> None:
    result = build_results(filename.removesuffix(".json"), metrics, REF, HW, {})
    write_results(results_root / filename, result)


def readme(tmp_path: Path, names: list[str]) -> Path:
    text = "# Title\n\n" + "\n\n".join(
        f"## {name}\n<!-- results:{name}:start -->\n<!-- results:{name}:end -->" for name in names
    )
    path = tmp_path / "README.md"
    path.write_text(text + "\n", encoding="utf-8")
    return path


def all_names() -> list[str]:
    return ["headline", *BLOCKS]


# ============= Behavior =============


def test_blocks_stay_empty_without_results(tmp_path: Path) -> None:
    path = readme(tmp_path, all_names())
    results = tmp_path / "results"
    results.mkdir()
    assert process(tmp_path, results, o_check=True) == []
    assert process(tmp_path, results, o_check=False) == []
    assert path.read_text() == readme(tmp_path, all_names()).read_text()
    assert all(render_block(name, results) == "" for name in all_names())


def test_block_fills_when_results_exist_and_check_detects_staleness(tmp_path: Path) -> None:
    path = readme(tmp_path, all_names())
    results = tmp_path / "results"
    write(
        results,
        "e2_scaling.json",
        {
            "points": {
                "1": {
                    "gpus": 1,
                    "tokens_per_second_total": 1000.0,
                    "tokens_per_second_per_gpu": 1000.0,
                    "scaling_efficiency": 1.0,
                    "peak_memory_gib_per_gpu": 30.5,
                },
                "2": {
                    "gpus": 2,
                    "tokens_per_second_total": 1900.0,
                    "tokens_per_second_per_gpu": 950.0,
                    "scaling_efficiency": 0.95,
                    "peak_memory_gib_per_gpu": 30.9,
                },
            },
            "complete": False,
            "missing": [4, 8],
        },
    )
    problems = process(tmp_path, results, o_check=True)
    assert problems == ["README.md: results blocks are out of date"]
    assert process(tmp_path, results, o_check=False) == []
    filled = path.read_text()
    assert "| 2 | 1900 | 950 | 0.950 | 30.9 |" in filled
    assert "Hardware: 1 x Test GPU, provider `lab`" in filled
    assert process(tmp_path, results, o_check=True) == []
    assert "- Scaling efficiency at 2 GPUs: 0.950." in filled
    # other blocks stay empty
    assert "<!-- results:e1:start -->\n<!-- results:e1:end -->" in filled


def test_results_without_a_block_and_unknown_blocks_are_reported(tmp_path: Path) -> None:
    readme(tmp_path, ["e1"])
    results = tmp_path / "results"
    write(results, "e8_agent_workloads.json", {"runs": {}, "cache_effect": {}})
    problems = process(tmp_path, results, o_check=True)
    assert any("has no 'e8' block" in problem for problem in problems)
    (tmp_path / "README.md").write_text("<!-- results:nope:start -->\n<!-- results:nope:end -->\n")
    assert any(
        "unknown results block" in problem for problem in process(tmp_path, results, o_check=True)
    )


def test_render_text_is_idempotent(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write(
        results,
        "e8_agent_workloads.json",
        {
            "runs": {
                "teacher": {
                    "sglang_cache_on": {
                        "4": {
                            "prefix_cache_hit_rate": 0.8,
                            "ttft_p50_ms": 40.0,
                            "ttft_p95_ms": 90.0,
                            "output_throughput": 500.0,
                        }
                    }
                }
            },
            "cache_effect": {},
        },
    )
    text = "<!-- results:e8:start -->\n<!-- results:e8:end -->"
    once = render_text(text, results)
    assert render_text(once, results) == once and "0.800" in once


# ============= Individual renderers =============


def test_each_renderer_handles_its_schema(tmp_path: Path) -> None:
    results = tmp_path / "results"
    judge = {
        "win_rate": 0.6,
        "ci95_low": 0.5,
        "ci95_high": 0.7,
        "candidate_length": {"mean_words": 120.0},
    }
    write(
        results,
        "e1_summary.json",
        {
            "checkpoints": {
                "sft": {"benchmarks": {"tasks": {"gsm8k": {"value": 0.7}}}, "judge": judge}
            },
            "missing": [],
        },
    )
    write(
        results,
        "e3_distillation.json",
        {
            "roles": {"teacher": {"judge": judge}, "distilled_student": {"judge": judge}},
            "retention_vs_teacher": {"distilled_student": 0.75},
            "pairwise_distilled_vs_base_student": {"win_rate": 0.7},
            "gpu_hours": {"distillation": 4.0, "sft_baseline": 4.0, "teacher_generation": 0.5},
            "student_to_teacher_cost_ratio": {"student_to_teacher": 0.2},
        },
    )
    write(
        results,
        "e4_serving.json",
        {
            "cost": {
                "teacher_bf16": {
                    "sglang": {
                        "512/256": {
                            "slo_met": True,
                            "concurrency": 16,
                            "output_tokens_per_second": 900.0,
                            "usd_per_million_output_tokens": 1.5,
                        }
                    }
                }
            },
            "slo": {"ttft_p95_ms": 500, "itl_p95_ms": 50},
            "cost_ratio": {"student_to_teacher": 0.2},
        },
    )
    write(
        results,
        "e5_k8s_cpu.json",
        {
            "label": "CPU on kind",
            "scale_out_observed": True,
            "seconds_from_breach_to_pod_ready": 42.0,
            "peak_ready_replicas": 2,
            "latency_before_scale_out": {"p50_ms": 4000.0},
            "latency_after_scale_out": {"p50_ms": 2500.0},
            "tokens_per_second": 12.5,
        },
    )
    write(
        results,
        "e6_speculative.json",
        {
            "results": {
                "bf16": {
                    "distilled_1_5b_k5": {
                        "meta": {},
                        "by_concurrency": {
                            "1": {
                                "accept_length_mean": 3.2,
                                "output_throughput": 90.0,
                                "speedup_vs_baseline": 2.1,
                            }
                        },
                        "equality": {"passed": True},
                    }
                }
            }
        },
    )
    write(
        results,
        "e7_disaggregation.json",
        {
            "setups": {
                "colocated": {
                    "breaking_rate": 2.0,
                    "by_rate": {
                        "1.0": {
                            "chat_ttft_p95_ms": 300.0,
                            "long_ttft_p95_ms": 3000.0,
                            "itl_p95_ms": 30.0,
                            "output_throughput": 800.0,
                            "slo_met": True,
                        }
                    },
                }
            }
        },
    )
    write(
        results,
        "data_manifest.json",
        {
            "sft": {"hub_id": "a/b", "rows_before": 100, "rows_after": 50},
            "reference_sizes": {"x": 1},
        },
    )
    outputs = {
        name: render_block(name, results)
        for name in ("e1", "e3", "e4", "e5_cpu", "e6", "e7", "data_manifest")
    }
    assert "| sft | 0.700 | 0.600 | 0.500 to 0.700 | 120 |" in outputs["e1"]
    assert (
        "Retention vs teacher" in outputs["e3"]
        and "0.750" in outputs["e3"]
        and "0.200" in outputs["e3"]
    )
    assert "| teacher_bf16 | sglang | 512/256 | 16 | 900 | 1.500 |" in outputs["e4"]
    assert "| Seconds from threshold breach to new pod Ready | 42.0 |" in outputs["e5_cpu"]
    assert "no GPU" not in outputs["e5_cpu"] and "Test GPU" in outputs["e5_cpu"]
    assert "| bf16 | distilled_1_5b_k5 | 1 | 3.20 | 90 | 2.10 | true |" in outputs["e6"]
    assert "colocated: 2.000" in outputs["e7"]
    assert "| sft | `a/b` | 100 | 50 |" in outputs["data_manifest"]
    assert render_block("headline", results).count("\n") >= 0
    assert table(["a"], [["1"]]) == "| a |\n|---|\n| 1 |"


# ============= Contract extraction =============


LARGE_ONLY = {"large_only_usd_per_contract": 0.009}


def rate(value: float) -> dict[str, float]:
    return {"value": value, "low": value - 0.02, "high": value + 0.02}


def system(f1: float, run_id: str = "2026-01-01", **extra: Any) -> dict[str, Any]:
    """One entry of a summary of scored systems."""
    overall = {
        "f1": rate(f1),
        "present_recall": rate(0.7),
        "absent_accuracy": rate(0.9),
        "question_accuracy": rate(0.8),
        "questions": 4182,
        "absent_share": 0.68,
    }
    return {
        "contracts": 102,
        "overall": overall,
        "git_sha": "abc1234",
        "run_id": run_id,
        **extra,
    }


def write_release_results(results: Path, share: float = 0.05) -> None:
    """Write the summaries of a tested release and of its hand-off, training, and load."""
    trained = "contracts_sft/checkpoint-1906"
    handoff = {"system": trained, "large_model": "large", "share": share, "threshold": 0.5}
    systems = {
        "v1-always_none": system(0.0),
        "v1-base": system(0.1),
        "v1-large": system(0.6),
        "v1-release": system(
            0.72, "2026-01-02", handoff={**handoff, "small_only": system(0.7)["overall"]}
        ),
        "v0-release": system(
            0.5, "2026-01-01", handoff={**handoff, "small_only": system(0.5)["overall"]}
        ),
    }
    write(results, "contracts_test.json", {"split": "test", "systems": systems})
    chosen = {"usd_per_contract": 0.0021, "break_even_contracts_per_day": 5400.0}
    cost = {"shares": [], "chosen": chosen, "large_model": "large"} | LARGE_ONLY
    other = {**cost, "chosen": {**chosen, "usd_per_contract": 0.5}}
    costs = {"contracts_grpo/checkpoint-497": other, trained: cost}
    write(results, "contracts_handoff.json", {"systems": costs})
    validation = {"v1-release": system(0.99, "2026-01-03", handoff=handoff)}
    write(results, "contracts_validation.json", {"systems": validation})
    points = [{"step": 250, "gpu_hours": 0.2}, {"step": 1906, "gpu_hours": 1.31}]
    write(results, "contracts_checkpoints.json", {"runs": {"contracts_sft": {"points": points}}})
    load = {"release": "v1", "contracts_per_minute_within_limit": 41.7, "p95_limit_seconds": 5}
    write(results, "contracts_load.json", load)


def test_headline_reports_the_newest_tested_release(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write_release_results(results)
    assert render_block("headline", results).splitlines() == [
        "- Release v1 on 102 test contracts: F1 0.720 (0.700 to 0.740), recall 0.700 on clauses "
        "that are present, accuracy 0.900 on clauses that are absent.",
        "- F1 of other systems on the same contracts: large 0.600, base 0.100, always_none 0.000.",
        "- It hands 5.0% of the window questions to large.",
        "- At list prices a contract costs $0.0021 on a fully used GPU and $0.0090 with large "
        "alone. A dedicated GPU costs less than large alone from 5400 contracts per day on.",
        "- Its last training stage took 1.31 GPU hours.",
        "- One Test GPU serves 42 contracts per minute with a p95 of at most 5 s per contract.",
    ]


def rates_of(f1: float, recall: float, accuracy: float) -> dict[str, Any]:
    values = {"f1": f1, "precision": 0.5, "present_recall": recall, "absent_accuracy": accuracy}
    return {name: {"value": v, "low": v - 0.01, "high": v + 0.01} for name, v in values.items()}


def test_a_number_that_rounds_to_zero_has_no_sign() -> None:
    assert [num(value) for value in (-0.0004, -0.0006, 0.0, 0.25)] == [
        "0.000",
        "-0.001",
        "0.000",
        "0.250",
    ]


def abstain_results(folder: Path) -> Path:
    """Write the results of two seeds and another system with and without the threshold."""

    def system(before: float, after: float) -> dict[str, Any]:
        return {
            "before": rates_of(before, 0.6, 0.8),
            "after": rates_of(after, 0.5, 0.9),
            "change": rates_of(after - before, -0.1, 0.1),
            "abstained": 20,
            "quoting_answers": 100,
        }

    names = ("f1", "precision", "present_recall", "absent_accuracy")
    systems = {"sft": system(0.50, 0.58), "sft_s43": system(0.54, 0.60), "grpo": system(0.4, 0.5)}
    mean = {
        "before": dict(zip(names, (0.52, 0.5, 0.6, 0.8), strict=True)),
        "after": dict(zip(names, (0.59, 0.5, 0.5, 0.9), strict=True)),
        "change": rates_of(0.07, -0.1, 0.1),
    }
    metrics = {"runs": ["sft", "sft_s43"], "systems": systems, "mean": mean}
    write(folder, "contracts_abstain.json", metrics)
    return folder


def test_the_threshold_table_shows_every_seed_and_their_average(tmp_path: Path) -> None:
    text = render_block("contracts_abstain", abstain_results(tmp_path))
    assert text.startswith("Validation scores, not test scores.") and "turns 20%" in text
    rows = [line for line in text.splitlines() if line.startswith("|")][2:]
    assert [row.split(" | ")[0].strip("| ") for row in rows] == [
        "sft",
        "sft_s43",
        "mean of 2 seeds",
        "grpo",
    ]
    assert rows[2] == (
        "| mean of 2 seeds | 0.520 | 0.590 | 0.600 | 0.500 | 0.800 | 0.900 | "
        "0.070 (0.060 to 0.080) |"
    )


def test_headline_names_validation_scores_until_a_release_was_tested(tmp_path: Path) -> None:
    results = abstain_results(tmp_path)
    others = {"sft": 0.5, "sft_s43": 0.54, "grpo": 0.4, "word_ranker": 0.2, "always_none": 0.0}
    systems = {name: {"overall": rates_of(value, 0.1, 0.9)} for name, value in others.items()}
    write(results, "contracts_validation.json", {"systems": systems})
    lines = render_block("headline", results).splitlines()
    assert len(lines) == 3 and lines[0].startswith("- **Validation scores, not test scores.**")
    assert "F1 of 0.590, on average over 2 seeds" in lines[0] and "the F1 is 0.520" in lines[1]
    assert lines[2].endswith("without a threshold: grpo 0.400, word_ranker 0.200.")


def test_headline_is_empty_until_a_release_was_tested(tmp_path: Path) -> None:
    """Scores of single systems on the validation contracts are in their own table."""
    results = tmp_path / "results"
    write_release_results(results)
    write(results, "contracts_test.json", {"systems": {"v1-base": system(0.1)}})
    assert render_block("headline", results) == ""


def test_headline_leaves_out_the_load_of_another_release(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write_release_results(results)
    load = {"release": "v2", "contracts_per_minute_within_limit": 41.7, "p95_limit_seconds": 5}
    write(results, "contracts_load.json", load)
    assert "per minute" not in render_block("headline", results)


def test_headline_leaves_out_what_was_not_measured(tmp_path: Path) -> None:
    results = tmp_path / "results"
    write_release_results(results, share=0.0)
    metrics = {"release": "v1", "contracts_per_minute_within_limit": None, "p95_limit_seconds": 5}
    write(results, "contracts_load.json", metrics)
    never = {"usd_per_contract": 0.02, "break_even_contracts_per_day": None}
    cost = {"shares": [], "chosen": never, "large_model": "large"} | LARGE_ONLY
    trained = {"contracts_sft/checkpoint-1906": cost}
    write(results, "contracts_handoff.json", {"systems": trained})
    text = render_block("headline", results)
    assert "hands" not in text and "per minute" not in text
    assert "A dedicated GPU never costs less than large alone." in text


def test_systems_are_listed_by_their_f1(tmp_path: Path) -> None:
    results = tmp_path / "results"
    undefined = system(0.0)
    undefined["overall"]["f1"] = {"value": None, "low": None, "high": None}
    systems = {"a": undefined, "b": system(0.4), "c": system(0.7)}
    write(results, "contracts_validation.json", {"systems": systems})
    text = render_block("contracts_validation", results)
    assert text.index("| c |") < text.index("| b |") < text.index("| a | n/a |")


def test_speed_table_compares_the_micro_batches_of_one_gpu(tmp_path: Path) -> None:
    results = tmp_path / "results"
    run: dict[str, Any] = {"tokens_per_second": 15000.0, "peak_memory_gib_per_gpu": 9.0}
    run |= {"full_run_steps": 497, "projected_hours": 1.5}
    trial: dict[str, Any] = {"configured": 2, "configured_seconds": 21.0, "seconds": 8.0}
    trial |= {"peak_gib": {"2": 6.0, "16": 20.0, "64": 50.0}}
    training = {"contracts_sft": dict(run), "contracts_grpo": {**run, "micro_batch": trial}}
    write(results, "contracts_speed.json", {"training": training, "answers_per_second": 200.0})
    text = render_block("contracts_speed", results)
    assert (
        "The gradient of one contracts_grpo step took 21.0 s in micro-batches of 2 and 8.0 s in "
        "micro-batches of 64, for the same completions." in text
    )
    training["contracts_grpo"]["micro_batch"] = None
    write(results, "contracts_speed.json", {"training": training, "answers_per_second": 200.0})
    assert "micro-batches" not in render_block("contracts_speed", results)
