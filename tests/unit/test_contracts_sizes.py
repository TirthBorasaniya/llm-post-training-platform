"""Tests for comparing base models of several sizes: speed, cost, the lead, and the next run."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from llmplatform.common.io import read_json, write_json, write_jsonl
from llmplatform.common.models import load_models
from llmplatform.common.render import render_contracts_sizes
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import release_cli
from llmplatform.contracts.abstain import Comparison
from llmplatform.contracts.confidence import read_answers
from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.scoring import N_COUNTS, group_weights
from llmplatform.contracts.sizes import (
    SizeModel,
    SizesConfig,
    lead,
    load_sizes_config,
    model_of,
    next_step,
    open_work,
    training_cost,
)
from llmplatform.contracts.source import Contract
from llmplatform.contracts.speed import SFT_RUN, sizes_plan
from llmplatform.contracts.throughput import (
    Timed,
    answer_all,
    measure,
    share_equal,
    throughput_report,
    weights_gib,
)
from llmplatform.contracts.windows import Window
from tests.unit.test_contracts_handoff import make_split, small_rows

pytestmark = pytest.mark.unit

SETTINGS = SizesConfig(
    version=1,
    reference=SizeModel(label="Small", model="base_1_5b", run="small"),
    candidates=[
        SizeModel(label="Middle", model="m", run="middle"),
        SizeModel(label="Large", model="l", run="large"),
    ],
    extra_seeds=[43, 44],
    min_lead=0.02,
    tie=0.02,
)


# ============= Rule =============


def found(middle: float, large: float, runs: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """Return the leads of both candidates over the reference."""
    names = {"Middle": ["middle"], "Large": ["large"]} | (runs or {})
    return {
        label: {"runs": names[label], "lead": {"value": value}}
        for label, value in (("Middle", middle), ("Large", large))
    }


@pytest.mark.parametrize(
    ("middle", "large", "expected"),
    [
        (0.010, 0.019, "no further seeds: the best candidate is +1.9 points from Small"),
        (-0.030, -0.010, "no further seeds: the best candidate is -1.0 points from Small"),
        (0.010, 0.060, "train Large with the further seeds: large_s43, large_s44"),
        (0.050, 0.060, "train Middle with the further seeds: middle_s43, middle_s44"),
        (0.060, 0.020, "train Middle with the further seeds: middle_s43, middle_s44"),
        # close to the best, but not far enough from the reference by itself
        (0.015, 0.025, "train Large with the further seeds: large_s43, large_s44"),
    ],
)
def test_only_a_clear_lead_gets_more_seeds(middle: float, large: float, expected: str) -> None:
    text, runs = next_step(SETTINGS, found(middle, large))
    assert text.startswith(expected)
    # the jobs of the further seeds read the list and not the text
    assert runs == (expected.split(": ")[1].split(", ") if expected.startswith("train") else [])


def test_the_next_step_follows_the_runs_that_exist() -> None:
    both = found(0.01, 0.06)
    assert next_step(SETTINGS, {"Large": both["Large"]}) == ("not scored yet: middle", [])
    one_more = found(0.01, 0.06, {"Large": ["large", "large_s43"]})
    text, runs = next_step(SETTINGS, one_more)
    assert text.endswith("seeds: large_s44") and runs == ["large_s44"]
    done = found(0.01, 0.06, {"Large": ["large", "large_s43", "large_s44"]})
    assert next_step(SETTINGS, done) == ("complete: Large has all seeds", [])


# ============= Open jobs =============

FIRST_CHECKS = {("speed", "m"), ("speed", "l")}
MIDDLE = {("validation", "middle"), ("serving", "middle")}
FIRST_RUNS = MIDDLE | {("validation", "large"), ("serving", "large"), ("serving", "small")}
SEEDS = [("seed", "43"), ("seed", "44"), ("compare", "")]
BOTH_SEEDS = ["large_s43", "large_s44"]


@pytest.mark.parametrize(
    ("results", "asked", "expected"),
    [
        (
            set(),
            None,
            [("check", "m"), ("check", "l"), ("run", "m"), ("run", "l"), ("speed", "small")]
            + [("compare", ""), *SEEDS],
        ),
        # one check failed, and so nothing after it ran
        (
            {("speed", "m"), ("serving", "small")},
            None,
            [("check", "l"), ("run", "m"), ("run", "l"), ("compare", ""), *SEEDS],
        ),
        # scored, but the job ended before the speed was measured
        (
            FIRST_CHECKS | MIDDLE | {("validation", "large"), ("serving", "small")},
            None,
            [("run", "l"), ("compare", ""), *SEEDS],
        ),
        (FIRST_CHECKS | FIRST_RUNS, None, [("compare", ""), *SEEDS]),
        (FIRST_CHECKS | FIRST_RUNS, BOTH_SEEDS, SEEDS),
        (
            FIRST_CHECKS | FIRST_RUNS | {("validation", "large_s43")},
            BOTH_SEEDS,
            [("seed", "44"), ("compare", "")],
        ),
        # both are scored since the last comparison
        (
            FIRST_CHECKS | FIRST_RUNS | {("validation", run) for run in BOTH_SEEDS},
            BOTH_SEEDS,
            [("compare", "")],
        ),
        (FIRST_CHECKS | FIRST_RUNS, [], []),
    ],
)
def test_only_jobs_without_a_result_are_open(
    results: set[tuple[str, str]], asked: list[str] | None, expected: list[tuple[str, str]]
) -> None:
    assert open_work(SETTINGS, lambda kind, name: (kind, name) in results, asked) == expected


def test_a_run_with_any_seed_belongs_to_its_model() -> None:
    assert [model_of(SETTINGS, run) for run in ("middle", "large_s44")] == ["m", "l"]


def test_the_committed_settings_name_pinned_models_from_small_to_large() -> None:
    settings, models = load_sizes_config(), load_models().models
    for item in (settings.reference, *settings.candidates):
        spec = models[item.model]
        assert spec.kind == "hub" and spec.revision and spec.license == "apache-2.0"
    assert [item.model for item in settings.candidates] == ["minicpm5_2b", "granite_4_2_8b"]
    assert settings.runs(settings.reference) == [
        "contracts_sft",
        "contracts_sft_s43",
        "contracts_sft_s44",
    ]


# ============= Lead =============


def counts(found_share: float, seed: int, contracts: int = 60) -> Comparison:
    """Return counts of a model that finds a share of ten passages per contract."""
    rng = np.random.default_rng(seed)
    after = np.zeros((contracts, N_COUNTS), dtype=int)
    after[:, 0] = rng.binomial(10, found_share, size=contracts)
    after[:, 2] = 10 - after[:, 0]
    return Comparison(before=after * 0, after=after)


def test_the_lead_compares_means_over_seeds_on_the_same_companies() -> None:
    weights = group_weights(list(range(60)), 500, 7)
    better, worse = [counts(0.8, 1)], [counts(0.6, 2), counts(0.6, 3)]
    result = lead(better, worse, weights, 0.95)
    f1 = [2 * p.after[:, 0].sum() / (p.after[:, 0].sum() + 600) for p in (*better, *worse)]
    assert result["value"] == pytest.approx(f1[0] - (f1[1] + f1[2]) / 2)
    assert 0 < result["low"] < result["value"] < result["high"]
    # the same answers have no difference in any resample
    assert lead(worse, worse, weights, 0.95) == {"value": 0.0, "low": 0.0, "high": 0.0}


# ============= Speed and cost =============


class Engine:
    """Answers with the number of tokens of a prompt and keeps the prompts it has read."""

    def __init__(self) -> None:
        self.cache: set[tuple[int, ...]] = set()
        self.sizes: list[int] = []

    def reset_prefix_cache(self) -> bool:
        self.cache.clear()
        return True

    def generate(self, prompts: list[Any], sampling_params: Any, use_tqdm: bool) -> list[Any]:
        assert sampling_params == "options" and not use_tqdm
        self.sizes.append(len(prompts))
        outputs = []
        for prompt in prompts:
            window = tuple(prompt["prompt_token_ids"][:2])
            answer = SimpleNamespace(token_ids=[7, 8], text=str(len(prompt["prompt_token_ids"])))
            cached = 2 if window in self.cache else None
            outputs.append(SimpleNamespace(num_cached_tokens=cached, outputs=[answer]))
            self.cache.add(window)
        return outputs


def test_every_pass_starts_from_an_empty_cache() -> None:
    engine = Engine()
    prompts = [[1, 1, 5], [1, 1, 6, 6], [2, 2, 5]]
    passes, answers = measure(engine, prompts, "options", 3)
    assert engine.sizes == [3, 3, 3, 3]  # a warm-up and three passes
    assert [(item.read, item.cached, item.written) for item in passes] == [(8, 2, 6)] * 3
    assert answers == ["3", "4", "3"]
    timed, _ = answer_all(engine, prompts[:1], "options")
    assert (timed.read, timed.cached) == (3, 0) and timed.seconds >= 0


def test_the_cost_of_a_contract_follows_from_the_median_time() -> None:
    passes = [Timed(seconds, 800, 200, 100) for seconds in (50.0, 40.0, 90.0)]
    report = throughput_report(passes, 10, 7.2)
    assert report["seconds"] == 50.0 and report["seconds_of_every_pass"] == [50.0, 40.0, 90.0]
    assert report["tokens_per_second"] == 18.0 and report["seconds_per_contract"] == 5.0
    assert report["usd_per_contract"] == pytest.approx(0.01)
    assert throughput_report(passes, 10, None)["usd_per_contract"] is None


def test_the_timed_answers_are_compared_with_the_scored_ones(tmp_path: Path) -> None:
    window = Window("A", 0, 0, 4)
    questions = [(window, "Law", ""), (window, "Term", ""), (Window("B", 0, 0, 4), "Law", "")]
    scored = [
        {"title": "A", "window": 0, "clause": "Law", "answer": "[]"},
        {"title": "A", "window": 0, "clause": "Term", "answer": '["x"]'},
    ]
    assert share_equal(questions, ["[]", "[]", "[]"], scored) == 0.5
    assert share_equal(questions, ["[]", "[]", "[]"], []) is None
    (tmp_path / "a.safetensors").write_bytes(b"x" * 1024)
    (tmp_path / "b.safetensors").write_bytes(b"x" * 1024)
    (tmp_path / "tokenizer.json").write_bytes(b"x" * 9999)
    assert weights_gib(tmp_path) == 2048 / (1 << 30)


def check(hours: float, malformed: float = 0.01) -> dict[str, Any]:
    return {"training": {SFT_RUN: {"projected_hours": hours}}, "answers_malformed": malformed}


def test_the_checks_of_all_models_are_judged_together() -> None:
    text, stop = sizes_plan({"middle": check(2.0), "large": check(5.5)})
    assert not stop
    assert text == ("training: 7.5 GPU hours for one seed of each, 18.5 with 2 more seeds of large")
    text, stop = sizes_plan({"middle": check(2.0), "large": check(9.0)})
    assert stop and "29 GPU hours is over the 25 planned" in text
    text, stop = sizes_plan({"middle": check(2.0, malformed=1.0)})
    assert stop and "middle: 100% of its answers are no list" in text


# ============= Commands =============


def write_training(folder: Path) -> None:
    """Write what a run of 100 steps leaves: 2 seconds and 1,000 tokens per step."""
    rows = [
        {"step": s, "time_s": 2.0 * s, "tokens_seen": 1000 * s, "peak_mem_gib": 5 + s / 100}
        | {"world_size": 1}
        for s in range(1, 101)
    ]
    write_jsonl(folder / "step_metrics.jsonl", rows)
    write_json(folder / "ledger.json", {"segments": [{}]})


def test_the_training_cost_counts_every_step(tmp_path: Path) -> None:
    write_training(tmp_path)
    cost = training_cost(tmp_path)
    assert cost["gpu_hours"] == pytest.approx(200 / 3600)
    assert cost["tokens_per_second"] == pytest.approx(500.0) and cost["peak_memory_gib"] == 6.0


def test_the_sizes_command_fills_the_table_and_names_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data = make_split(120, 5, companies=40)
    results = tmp_path / "results"
    monkeypatch.setattr(release_cli, "_validation", lambda: data)
    monkeypatch.setattr(release_cli, "_roots", lambda: (tmp_path / "checkpoints", tmp_path))
    monkeypatch.setattr(release_cli, "load_sizes_config", lambda: SETTINGS)
    for module in (release_cli, contracts_cli):
        monkeypatch.setattr(module, "results_dir", lambda root: results)
    with pytest.raises(SystemExit, match="small has no answers"):
        release_cli.main(["sizes"])

    def answer(name: str, seed: int, accuracy: float) -> None:
        path = contracts_cli.predictions_path(tmp_path, name, "validation")
        write_jsonl(path, small_rows(data, seed, accuracy))

    for name, seed in (("small", 1), ("small_s43", 2), ("small_s44", 3)):
        answer(name, seed, 0.2)
    write_training(tmp_path / "checkpoints/small")
    serving = {"weights_gib": 2.9, "tokens_per_second": 9000.0, "usd_per_contract": 0.0012}
    hardware = {"environment": {"hardware": {"gpu_model": "NVIDIA H200"}}}
    write_json(results / "contracts/serving/small.json", {"metrics": serving, **hardware})
    assert release_cli.main(["sizes"]) == 0
    assert capsys.readouterr().out.strip() == "not scored yet: middle, large"

    answer("middle", 4, 0.2)
    answer("large", 5, 0.99)
    assert release_cli.main(["sizes"]) == 0
    assert "train Large with the further seeds" in capsys.readouterr().out
    result = read_json(results / "contracts_sizes.json")
    assert result["config_path"] == "configs/contracts/sizes.yaml"
    for command, expected in (
        (["sizes-open"], "check m\ncheck l\nrun m\nrun l\ncompare\nseed 43\nseed 44\ncompare"),
        (["sizes-run", "--init", "m"], "m middle"),
        (["sizes-run", "--seed", "44"], "l large_s44"),
        (["sizes-run", "--seed", "45"], ""),
    ):
        assert release_cli.main(command) == 0
        assert capsys.readouterr().out.strip() == expected
    with pytest.raises(SystemExit, match="base_1_5b is not a candidate"):
        release_cli.main(["sizes-run", "--init", "base_1_5b"])
    # from small to large, whatever the names are
    assert [item["label"] for item in result["metrics"]["models"]] == ["Small", "Middle", "Large"]
    models = {item["label"]: item for item in result["metrics"]["models"]}
    assert list(models["Small"]["runs"]) == ["small", "small_s43", "small_s44"]
    after = [run["after"]["f1"]["value"] for run in models["Small"]["runs"].values()]
    assert models["Small"]["mean_f1"] == pytest.approx(np.mean(after))
    large = models["Large"]
    assert large["lead"]["value"] == pytest.approx(large["mean_f1"] - models["Small"]["mean_f1"])
    assert large["lead"]["low"] > 0 and large["training"] is None

    text = render_contracts_sizes(result)
    assert "not test scores" in text and "measured on one NVIDIA H200" in text
    assert "| Small | 1.6 | 0.06 | 500 | 6.0 | 2.9 | 9000 | $0.0012 |" in text
    assert "| Large | n/a | n/a | n/a | n/a | n/a | n/a | n/a |" in text
    assert "(3 seeds) | reference |" in text and "| one seed |" in text

    other = {"environment": {"hardware": {"gpu_model": "NVIDIA A100"}}}
    write_json(results / "contracts/serving/large.json", {"metrics": serving, **other})
    with pytest.raises(SystemExit, match="different GPU types: NVIDIA A100, NVIDIA H200"):
        release_cli.main(["sizes"])


def test_the_scores_of_a_run_are_those_of_the_threshold_report(tmp_path: Path) -> None:
    """The comparison may not have a scoring of its own."""
    from llmplatform.contracts.abstain import abstain_report
    from llmplatform.contracts.release_config import load_release_config

    data = make_split(60, 9, companies=30)
    rows = small_rows(data, 4, 0.3)
    path = contracts_cli.predictions_path(tmp_path, "run", "validation")
    write_jsonl(path, rows)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(release_cli, "_roots", lambda: (tmp_path / "none", tmp_path))
        patch.setattr(contracts_cli, "results_dir", lambda root: tmp_path)
        found_report = release_cli._size_report(data, ["run", "run_s43"])
    assert found_report is not None
    expected, _ = abstain_report(data, read_answers(data, rows), load_release_config().handoff)
    report = found_report[0]["runs"]["run"]
    assert report["before"] == expected["before"] and report["after"] == expected["after"]
    json.dumps(found_report[0], allow_nan=False)


def test_prompts_are_the_requests_of_the_server_as_tokens() -> None:
    from llmplatform.contracts.throughput import prompt_tokens
    from llmplatform.contracts.windows import cut_all
    from llmplatform.smoke.contracts import QUESTIONS, small_tokenizer

    pytest.importorskip("trl")
    tokenizer = small_tokenizer()
    contract = Contract(
        "A", "The term is two years. Fees are due monthly.", dict.fromkeys(QUESTIONS, ())
    )
    windows = cut_all([contract], tokenizer, WindowSection(tokens=8, overlap=2))
    prompts = prompt_tokens([contract], windows, QUESTIONS, tokenizer)
    assert len(prompts) == len(windows["A"]) * len(QUESTIONS)
    first = tokenizer.decode(prompts[0])
    assert first.startswith("<|im_start|>") and first.endswith("<|im_start|>assistant\n")
    assert windows["A"][0].text(contract) in first and "Governing Law" in first
