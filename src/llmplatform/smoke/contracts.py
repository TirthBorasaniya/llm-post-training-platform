"""Tiny end-to-end run of contract extraction on a CPU: data, SFT, GRPO, predictions, and scores."""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llmplatform.common.io import read_jsonl, write_jsonl
from llmplatform.common.paths import repo_root
from llmplatform.contracts.answers import format_answer, window_prompt
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.config import ContractsConfig, load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.examples import RowBuilder, build_rows, list_cases
from llmplatform.contracts.scoring import ContractInfo, score
from llmplatform.contracts.source import Contract, Span
from llmplatform.contracts.windows import Window, cut_all
from llmplatform.smoke.tiny import build_tiny_model
from llmplatform.train.config import StagePaths, load_train_config

# ============= Constants =============

CLAUSES = {
    "Governing Law": "This Agreement is governed by the laws of Utah.",
    "Insurance": "The Supplier must keep insurance of one million dollars.",
}
QUESTIONS = {
    "Governing Law": "Details: Which law governs the contract?",
    "Insurance": "Details: Must a party keep insurance?",
}
FILLER = [
    "The parties met in spring.",
    "Goods ship each week.",
    "Notices go by post.",
    "Fees are due monthly.",
    "The term is two years.",
    "Records are kept on site.",
]
SENTENCES = 6
VOCAB_SIZE = 600
HIDDEN_SIZE = 64
# a random model's output is close to uniform; larger embeddings let short training sharpen it
EMBEDDING_SCALE = 8.0
SFT_STEPS = 150
GRPO_STEPS = 6
COMMON = [
    "tracking.enabled=false",
    "optim.gradient_accumulation_steps=1",
    "optim.per_device_train_batch_size=16",
    "optim.gradient_checkpointing=false",
    "optim.warmup_ratio=0.0",
    "checkpointing.logging_steps=2",
    "lora.r=16",
    "lora.alpha=32",
    "lora.dropout=0.0",
]
SFT_OVERRIDES = [
    *COMMON,
    f"optim.max_steps={SFT_STEPS}",
    "optim.learning_rate=1e-2",
    "lengths.max_length=512",
    "checkpointing.save_steps=1000",
]
SHARED_OVERRIDES = ["data.file=contracts/contracts_sft_shared.jsonl", "data.format=answers"]
GRPO_OVERRIDES = [
    *COMMON,
    f"optim.max_steps={GRPO_STEPS}",
    "optim.learning_rate=1e-4",
    "checkpointing.save_steps=2",
    "grpo.max_completion_length=24",
    "grpo.probe.every_steps=2",
    "grpo.probe.batch_size=20",
    # with ten present windows one answer moves a rate by ten points, so the guard only records
    "grpo.probe.enforce=false",
]


# ============= Data =============


def synthetic_contracts(count: int, seed: int) -> list[Contract]:
    """Return short contracts that each hold every clause with probability one half."""
    rng = random.Random(seed)
    contracts = []
    for index in range(count):
        parts = [rng.choice(FILLER) for _ in range(SENTENCES)]
        for sentence in CLAUSES.values():
            if rng.random() < 0.5:
                parts.insert(rng.randrange(len(parts)), sentence)
        text = " ".join(parts)
        clauses: dict[str, tuple[Span, ...]] = {
            name: ((text.find(sentence), text.find(sentence) + len(sentence)),)
            if sentence in text
            else ()
            for name, sentence in CLAUSES.items()
        }
        contracts.append(Contract(f"contract-{seed}-{index}", text, clauses))
    return contracts


def small_tokenizer() -> Any:
    """Train a byte-level tokenizer on the synthetic text and give it the Qwen 2.5 template."""
    import trl
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    corpus = [
        window_prompt(" ".join([*FILLER, *CLAUSES.values()]), name, QUESTIONS[name])
        for name in CLAUSES
    ] + [format_answer([]), *(format_answer([sentence]) for sentence in CLAUSES.values())]
    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<|im_end|>", pad_token="<|endoftext|>"
    )
    template = Path(trl.__file__).parent / "chat_templates" / "qwen2_5.jinja"
    fast.chat_template = template.read_text(encoding="utf-8")
    return fast


def small_config() -> ContractsConfig:
    """Return the committed config with windows and samples that fit the synthetic contracts."""
    config = load_contracts_config()
    return config.model_copy(
        update={
            "windows": config.windows.model_copy(update={"tokens": 64, "overlap": 16}),
            "training": config.training.model_copy(
                update={
                    "grpo_prompts": 48,
                    "probe_present": 10,
                    "probe_absent": 10,
                    "probe_real_absent": 10,
                    "questions_per_window": 2,
                }
            ),
            "scoring": config.scoring.model_copy(update={"resamples": 200, "rare_below": 1}),
        }
    )


@dataclass(frozen=True)
class SmallData:
    """Everything the tiny run needs."""

    root: Path
    base: Path
    tokenizer: Any
    config: ContractsConfig
    validation: list[Contract]
    windows: dict[str, list[Window]]
    rows: dict[str, int]


def prepare(work: Path) -> SmallData:
    """Write the training files and a tiny base model."""
    import torch
    from transformers import AutoModelForCausalLM

    tokenizer, config = small_tokenizer(), small_config()
    train, validation = synthetic_contracts(40, 1), synthetic_contracts(20, 2)

    def count_tokens(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    builder = RowBuilder([*train, *validation], QUESTIONS, count_tokens, config.training)
    windows = cut_all(validation, tokenizer, config.windows)
    rows = build_rows(
        list_cases(train, cut_all(train, tokenizer, config.windows)),
        list_cases(validation, windows),
        builder,
    )
    for name, items in rows.items():
        write_jsonl(work / "contracts" / name, items)
    base = build_tiny_model(
        work / "base", len(tokenizer), HIDDEN_SIZE, num_layers=2, tokenizer=tokenizer
    )
    model: Any = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    model.get_input_embeddings().weight.data *= EMBEDDING_SCALE
    model.save_pretrained(base)
    counts = {name: len(items) for name, items in rows.items()}
    return SmallData(work, base, tokenizer, config, validation, windows, counts)


# ============= Stages =============


def train_stage(
    data: SmallData, stage: str, start: Path, overrides: Sequence[str], name: str | None = None
) -> Path:
    """Train ``contracts_sft`` or ``contracts_grpo`` from ``start`` and return the merged model."""
    from llmplatform.train.merge import merge_adapter
    from llmplatform.train.stages import run_stage

    config = load_train_config(repo_root() / f"configs/train/{stage}.yaml", list(overrides))
    output = data.root / "checkpoints" / (name or stage)
    paths = StagePaths(str(start), None, data.root / config.data.file, output)
    adapter = run_stage(config, paths, o_cpu=True)
    return merge_adapter(str(start), adapter, output / "merged", None, "float32")


def evaluate(data: SmallData, model: Path, name: str) -> dict[str, Any]:
    """Answer every validation question with a model and score the answers."""
    from llmplatform.contracts.predict import collect, hf_answerer, run_predictions

    output = data.root / "predictions" / f"{name}.jsonl"
    run_predictions(
        data.validation,
        data.windows,
        QUESTIONS,
        hf_answerer(str(model), 24, o_cpu=True),
        output,
        32,
    )
    predictions, quality = collect(data.validation, read_jsonl(output))
    return {**score_small(data, predictions), "answers": quality}


def evaluation_set(data: SmallData) -> EvaluationSet:
    """Return the synthetic validation contracts, each from a company of its own."""
    info = {
        contract.title: ContractInfo(index, "synthetic")
        for index, contract in enumerate(data.validation)
    }
    return EvaluationSet(data.validation, data.windows, QUESTIONS, info, data.config.scoring)


def score_small(data: SmallData, predictions: Any) -> dict[str, Any]:
    """Score predictions for the synthetic validation contracts."""
    split = evaluation_set(data)
    return score(split.contracts, predictions, split.info, split.scoring)


def run_contracts(work: Path) -> dict[str, Any]:
    """Run data, SFT in both formats, GRPO, predictions, and scores; return the scores."""
    data = prepare(work)
    sft = train_stage(data, "contracts_sft", data.base, SFT_OVERRIDES)
    train_stage(
        data,
        "contracts_sft",
        data.base,
        [*SFT_OVERRIDES, *SHARED_OVERRIDES, "optim.max_steps=5"],
        "contracts_sft_shared",
    )
    grpo = train_stage(data, "contracts_grpo", sft, GRPO_OVERRIDES)
    return {
        "always_none": score_small(data, always_none(data.validation)),
        "sft": evaluate(data, sft, "sft"),
        "grpo": evaluate(data, grpo, "grpo"),
    }
