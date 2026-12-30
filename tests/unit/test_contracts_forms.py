"""Tests for the two forms of a trained model: never mixed, compared, and what a merge loses."""

from pathlib import Path

import numpy as np
import pytest

from llmplatform.common.io import read_json, write_json, write_jsonl
from llmplatform.common.render import render_contracts_forms
from llmplatform.contracts import cli as contracts_cli
from llmplatform.contracts import release_cli
from llmplatform.contracts.answers import format_answer
from llmplatform.contracts.forms import compare_forms, form_of, kept_by_merge, require_one_form
from tests.unit.test_contracts_handoff import make_split, small_rows

pytestmark = pytest.mark.unit

RUN, LAST = "contracts_grpo", "contracts_grpo/checkpoint-496"


# ============= Rule =============


def test_every_system_has_the_form_that_gave_its_answers() -> None:
    assert (
        form_of(RUN) == form_of("contracts_sft_s43") == form_of("contracts_sft_q4_k_m") == "merged"
    )
    assert form_of(LAST) == "adapter"
    for untrained in ("base_1_5b", "word_ranker", "always_none", "gpt_oss_120b"):
        assert form_of(untrained) is None


def test_forms_are_not_mixed_in_one_comparison() -> None:
    require_one_form(RUN, "contracts_sft", "word_ranker", "base_1_5b")
    require_one_form(LAST, "contracts_sft/checkpoint-1906", "word_ranker")
    with pytest.raises(ValueError, match="contracts_sft answered with merged weights and"):
        require_one_form("contracts_sft", LAST)


@pytest.mark.parametrize(
    "command",
    [
        ["gate", "--candidate", LAST, "--released", "contracts_sft"],
        ["abstain", "--runs", "contracts_sft", "contracts_sft_s43", "--compare", LAST],
    ],
)
def test_commands_that_compare_models_refuse_two_forms(command: list[str]) -> None:
    with pytest.raises(SystemExit, match="compare models in one form"):
        release_cli.main(command)


# ============= Answers =============


def test_forms_are_compared_on_the_same_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = make_split(120, 5, companies=40)
    merged = small_rows(data, 6, 0.6)
    adapter = [dict(row) for row in merged]
    empty = [i for i, row in enumerate(merged) if row["answer"] == "[]"][:100]
    texts = {contract.title: contract.text for contract in data.contracts}
    for i in empty:
        row = adapter[i]
        start = int(row["start"])
        row["answer"] = format_answer([texts[row["title"]][start : start + 60]])
    report = compare_forms(data, merged, adapter)
    assert report["quoted_in_one_form"] == {"merged": 0, "adapter": 100}
    assert report["quoting_answers"]["adapter"] == report["quoting_answers"]["merged"] + 100
    assert report["same_answers"] == pytest.approx(1 - 100 / len(merged))
    assert report["change"]["f1"]["high"] < 0
    difference = report["adapter"]["f1"]["value"] - report["merged"]["f1"]["value"]
    assert report["change"]["f1"]["value"] == pytest.approx(difference)

    results = tmp_path / "results"
    monkeypatch.setattr(release_cli, "_validation", lambda: data)
    monkeypatch.setattr(release_cli, "_roots", lambda: (tmp_path / "checkpoints", tmp_path))
    for module in (release_cli, contracts_cli):
        monkeypatch.setattr(module, "results_dir", lambda root: results)
    write_jsonl(contracts_cli.predictions_path(tmp_path, "run", "validation"), merged)
    with pytest.raises(SystemExit, match="answers of its merged model and of its checkpoints"):
        release_cli.main(["forms", "--runs", "run"])
    # the last checkpoint by number and not by name
    for step, rows in ((50, merged), (496, adapter), (1000, merged)):
        path = contracts_cli.predictions_path(tmp_path, f"run/checkpoint-{step}", "validation")
        write_jsonl(path, rows)
    assert release_cli.main(["forms", "--runs", "run"]) == 0
    result = read_json(results / "contracts_forms.json")
    assert result["metrics"]["runs"]["run"]["checkpoint"] == "checkpoint-1000"
    assert "Weight change" not in render_contracts_forms(result)
    write_json(
        results / "contracts/rounding/run.json",
        {"metrics": {"run": "run", "kept": 0.8, "unchanged": 0.4}},
    )
    assert release_cli.main(["forms", "--runs", "run"]) == 0
    table = render_contracts_forms(read_json(results / "contracts_forms.json"))
    assert "Weight change kept by the merge" in table and "80%" in table


# ============= Weights =============


def test_a_merge_rounds_small_changes_away(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    generator = torch.Generator().manual_seed(0)
    name, module = (
        "model.layers.0.mlp.up_proj.weight",
        "base_model.model.model.layers.0.mlp.up_proj",
    )
    start = (0.02 * torch.randn(64, 48, generator=generator)).to(torch.bfloat16)
    down = torch.randn(4, 48, generator=generator)
    (tmp_path / "start").mkdir()
    save_file({name: start}, tmp_path / "start/model.safetensors")
    kept = {}
    for size in (1e-6, 1e-4, 1e-1):
        folder = tmp_path / str(size)
        up = size * torch.randn(64, 4, generator=generator)
        change = 2.0 * up @ down
        for part, tensors in (
            ("adapter", {f"{module}.lora_A.weight": down, f"{module}.lora_B.weight": up}),
            ("merged", {name: (start.float() + change).to(torch.bfloat16)}),
        ):
            (folder / part).mkdir(parents=True)
            file = "adapter_model" if part == "adapter" else "model"
            save_file(tensors, folder / part / f"{file}.safetensors")
        write_json(folder / "adapter/adapter_config.json", {"r": 4, "lora_alpha": 8})
        kept[size] = kept_by_merge(folder / "adapter", tmp_path / "start", folder / "merged")
    assert kept[1e-6]["kept"] < 0.2 and kept[1e-6]["unchanged"] > 0.9
    assert 0.2 < kept[1e-4]["kept"] < kept[1e-1]["kept"]
    assert kept[1e-1]["kept"] == pytest.approx(1, abs=0.01) and kept[1e-1]["unchanged"] < 0.01
    assert np.isfinite([value for item in kept.values() for value in item.values()]).all()
    with pytest.raises(FileNotFoundError, match="has no weights"):
        kept_by_merge(tmp_path / "0.1/adapter", tmp_path, tmp_path / "0.1/merged")
