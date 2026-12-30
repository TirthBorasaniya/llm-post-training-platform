"""The two forms of a trained model: weights with the adapter merged in, and the adapter apart."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from llmplatform.common.models import load_models
from llmplatform.contracts.abstain import Comparison, change
from llmplatform.contracts.adapters import ADAPTER_WEIGHTS, adapter_config
from llmplatform.contracts.answers import parse_answer
from llmplatform.contracts.evaluation import EvaluationSet, question_counts
from llmplatform.contracts.large_model import load_large_model_config
from llmplatform.contracts.predict import collect
from llmplatform.contracts.scoring import group_weights, summarize

# ============= Constants =============

MERGED, ADAPTER = "merged", "adapter"
# systems without a language model
RULES = ("always_none", "word_ranker", "word_ranker_always_quotes")


# ============= Rule =============


def form_of(system: str) -> str | None:
    """Return the form that gave a system's answers, or ``None`` when it was not trained here."""
    if system.rpartition("/")[2].startswith("checkpoint-"):
        return ADAPTER
    spec = load_models().models.get(system)
    untrained = system in (*RULES, load_large_model_config().name)
    return None if untrained or (spec is not None and spec.kind == "hub") else MERGED


def require_one_form(*systems: str) -> None:
    """
    Raise ``ValueError`` when a comparison has trained models in both forms.

    The same trained weights answer differently in the two forms (D-063), so a difference between
    systems of different forms is not one between the models.
    """
    forms = {system: form_of(system) for system in systems}
    merged, adapters = (
        [system for system, form in forms.items() if form == wanted] for wanted in (MERGED, ADAPTER)
    )
    if merged and adapters:
        raise ValueError(
            f"{', '.join(merged)} answered with merged weights and {', '.join(adapters)} as an "
            "adapter; compare models in one form"
        )


# ============= Answers =============


def compare_forms(
    data: EvaluationSet,
    merged: Sequence[Mapping[str, Any]],
    adapter: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """
    Compare the answers that the same trained weights gave in both forms.

    Returns
    -------
    report : dict
        The scores of each form, the ``change`` from merged weights to the adapter with paired
        intervals, how many answers have a quote in each form and in only one of them, and the
        share of equal answers.
    """
    weights = group_weights(data.groups, data.scoring.resamples, data.scoring.seed)
    level = data.scoring.confidence
    counts = [
        question_counts(data, collect(data.contracts, rows)[0]).sum(axis=1)
        for rows in (merged, adapter)
    ]
    answers = [
        {(row["title"], int(row["window"]), row["clause"]): row["answer"].strip() for row in rows}
        for rows in (merged, adapter)
    ]
    quoting = [{key for key, text in items.items() if parse_answer(text)} for items in answers]
    return {
        MERGED: summarize(counts[0], weights, level),
        ADAPTER: summarize(counts[1], weights, level),
        "change": change([Comparison(*counts)], weights, level),
        "quoting_answers": {MERGED: len(quoting[0]), ADAPTER: len(quoting[1])},
        "quoted_in_one_form": {
            MERGED: len(quoting[0] - quoting[1]),
            ADAPTER: len(quoting[1] - quoting[0]),
        },
        "same_answers": sum(answers[0][key] == text for key, text in answers[1].items())
        / len(answers[1]),
    }


# ============= Weights =============


def _tensors(folder: Path) -> Callable[[str], Any]:
    """Return a function that reads one tensor of a model by name."""
    from safetensors import safe_open

    files: dict[str, Any] = {}
    for path in sorted(folder.glob("*.safetensors")):
        handle = safe_open(path, "pt")
        files |= dict.fromkeys(handle.keys(), handle)
    if not files:
        raise FileNotFoundError(f"{folder} has no weights")
    return lambda name: files[name].get_tensor(name)


def kept_by_merge(adapter: Path, start: Path, merged: Path) -> dict[str, float]:
    """
    Measure how much of an adapter's weight change is in the merged model.

    The starting weights have 16 bits, and so has their sum with the change. What is smaller than
    half the distance to the next number with 16 bits is lost.

    Returns
    -------
    kept : dict
        ``kept`` is the part of the trained change that arrived, 1 when all of it did.
        ``unchanged`` is the share of the trained weights that have the same value as before.
    """
    config = adapter_config(adapter)
    scale = config["lora_alpha"] / config["r"]
    parts, before, after = _tensors(adapter), _tensors(start), _tensors(merged)
    shared = trained = 0.0
    unchanged = size = 0
    for module in changed_modules(adapter):
        factors = [parts(f"{module}.lora_{side}.weight").float() for side in ("B", "A")]
        wanted = (scale * factors[0] @ factors[1]).double()
        name = f"{module.removeprefix('base_model.model.')}.weight"
        arrived = after(name).double() - before(name).double()
        shared += float((arrived * wanted).sum())
        trained += float((wanted * wanted).sum())
        unchanged += int((arrived == 0).sum())
        size += arrived.numel()
    return {"kept": shared / trained, "unchanged": unchanged / size}


def changed_modules(adapter: Path) -> list[str]:
    """Return the full names of the modules that an adapter changes."""
    from safetensors import safe_open

    ending = ".lora_A.weight"
    with safe_open(adapter / ADAPTER_WEIGHTS, "pt") as handle:
        names = list(handle.keys())
    return [name.removesuffix(ending) for name in names if name.endswith(ending)]
