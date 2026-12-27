"""The clause finder on a tiny trained model: from the merged checkpoint to the page."""

import importlib.util
import io
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_jsonl
from llmplatform.contracts import bundle as bundle_module
from llmplatform.contracts.answers import format_answer, window_prompt
from llmplatform.contracts.bundle import (
    Bundle,
    Example,
    answer_examples,
    open_bundle,
    quantize_checkpoint,
    write_bundle,
)
from llmplatform.contracts.finder import GgufModel, find_clauses
from llmplatform.contracts.page import clause_list, marked_text
from llmplatform.contracts.predict import chat_texts, collect, copies_answerer, run_predictions
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import cut_contract
from llmplatform.quantize.gguf import CONVERT_SCRIPT
from llmplatform.smoke.contracts import (
    CLAUSES,
    QUESTIONS,
    SFT_OVERRIDES,
    SmallData,
    prepare,
    train_stage,
)

pytestmark = pytest.mark.slow

CONTEXT_TOKENS, ANSWER_TOKENS, MAX_PARTS = 512, 24, 6
# runs the converter on a tokenizer that is not in its list of known ones
CONVERT = """
import sys

tools, *sys.argv[1:] = sys.argv[1:]
sys.path[:0] = [tools, f"{tools}/gguf-py"]
from conversion.base import TextModel

TextModel.get_vocab_base_pre = lambda self, tokenizer: "gpt-2"
import convert_hf_to_gguf

convert_hf_to_gguf.main()
"""


# ============= Fixtures =============


@pytest.fixture(scope="module")
def tools(root: Path) -> Path:
    """Return the llama.cpp checkout; without it or the demo packages the tests are skipped."""
    folder = Path(os.environ.get("LLAMA_CPP_DIR", root / ".cache/llama.cpp"))
    packages = ("llama_cpp", "pypdf", "sentencepiece", "streamlit")
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if not (folder / CONVERT_SCRIPT).is_file():
        missing.append(str(folder / CONVERT_SCRIPT))
    if missing and os.environ.get("LAUNCH_CHECKS_REQUIRED"):
        pytest.fail(f"missing: {', '.join(missing)}")
    if missing:
        pytest.skip(f"missing: {', '.join(missing)}")
    return folder


@pytest.fixture(scope="module")
def data(tools: Path, tmp_path_factory: pytest.TempPathFactory) -> SmallData:
    return prepare(tmp_path_factory.mktemp("demo"))


@pytest.fixture(scope="module")
def merged(data: SmallData) -> Path:
    return train_stage(data, "contracts_sft", data.base, SFT_OVERRIDES)


def with_both_clauses(data: SmallData) -> list[Contract]:
    """Return the validation contracts that hold every clause type."""
    return [contract for contract in data.validation if all(contract.clauses.values())]


def convert(tools: Path, model: Path, target: Path, kind: str) -> list[str]:
    """Return the command that converts the tiny model."""
    options = ["--outfile", str(target), "--outtype", kind]
    return [sys.executable, "-c", CONVERT, str(tools), str(model), *options]


@pytest.fixture(scope="module")
def bundle(data: SmallData, merged: Path, tools: Path) -> Path:
    """Build the files of the page from the trained model, with two contracts as examples."""
    folder = data.root / "bundle"
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bundle_module, "convert_command", convert)
        path = quantize_checkpoint(merged, "tiny", folder, "Q4_K_M", tools)
    examples = [
        Example(label=f"Example {number}", title=contract.title, text=contract.text)
        for number, contract in enumerate(with_both_clauses(data)[:2], start=1)
    ]
    model = GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    windows = data.config.windows
    write_bundle(
        folder,
        Bundle(
            name="tiny",
            file=path.name,
            sha256=sha256_file(path),
            quant_type="Q4_K_M",
            dataset="Synthetic contracts",
            license="MIT",
            windows=windows,
            context_tokens=CONTEXT_TOKENS,
            max_answer_tokens=ANSWER_TOKENS,
            questions=QUESTIONS,
            common=["Governing Law"],
            examples=examples,
            answers=answer_examples(examples, QUESTIONS, model, windows, MAX_PARTS),
        ),
    )
    return folder


@pytest.fixture()
def page(bundle: Path, root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CONTRACTS_DEMO_BUNDLE", str(bundle))
    return AppTest.from_file(str(root / "demo/clause_finder.py"), default_timeout=120)


# ============= Model =============


def test_the_converted_model_computes_the_same_probabilities(
    data: SmallData, merged: Path, tools: Path
) -> None:
    """Without quantization only rounding is left, so another prompt or template would show."""
    import torch
    from llama_cpp import llama_get_logits_ith
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(merged)
    trained: Any = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32)
    file = data.root / "whole.gguf"
    subprocess.run(convert(tools, merged, file, "f32"), check=True)
    whole = GgufModel(file, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    seen: list[list[int]] = []
    generate = whole.llama.generate

    def watch(tokens: list[int], **options: Any) -> Any:
        seen.append(tokens)
        return generate(tokens, **options)

    whole.llama.generate = watch
    for contract in data.validation[:5]:
        for clause, question in QUESTIONS.items():
            window = data.windows[contract.title][0]
            prompt = window_prompt(window.text(contract), clause, question)
            whole.answer(prompt)
            text = chat_texts(tokenizer, [prompt])[0]
            tokens = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
            assert seen[-1] == tokens[0].tolist()
            with torch.no_grad():
                expected = trained(tokens).logits[0, -1].log_softmax(-1).numpy()
            whole.llama.reset()
            whole.llama.eval(seen[-1])
            logits = np.ctypeslib.as_array(
                llama_get_logits_ith(whole.llama.ctx, -1), (len(expected),)
            )
            found = torch.tensor(logits).log_softmax(-1).numpy()
            likely = expected > np.log(1e-3)
            np.testing.assert_allclose(found[likely], expected[likely], atol=0.01)


def test_the_scored_passages_are_those_that_the_page_finds(
    bundle: Path, data: SmallData, tmp_path: Path
) -> None:
    """The score is about copies that share the work, and the page has one model."""
    saved, path = open_bundle(str(bundle), bundle)
    models = [GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=1) for _ in range(3)]
    windows = {
        contract.title: cut_contract(contract, models[0].offsets(contract.text), saved.windows)
        for contract in data.validation
    }
    answerer, output = copies_answerer(models, len(QUESTIONS)), tmp_path / "answers.jsonl"
    count = run_predictions(data.validation, windows, QUESTIONS, answerer, output, batch_size=12)
    assert count == len(QUESTIONS) * sum(map(len, windows.values()))
    scored, _ = collect(data.validation, read_jsonl(output))
    for contract in data.validation:
        *_, last = find_clauses(contract.text, QUESTIONS, models[0], saved.windows, MAX_PARTS)
        shown = {clause: list(finding.spans) for clause, finding in last.findings.items()}
        assert shown == {clause: scored[contract.title, clause] for clause in QUESTIONS}
    assert any(scored.values())


# ============= Page =============


def marks(page: Any) -> tuple[str, str]:
    """Return the marked contract and the list of clause types."""
    values = [element.value for element in page.html]
    (contract,) = [value for value in values if value.startswith('<div class="contract">')]
    (clauses,) = [value for value in values if value.startswith('<ul class="clauses">')]
    return contract, clauses


class RightModel:
    """Knows the clauses of the synthetic contracts, whatever the tiny model learned."""

    def __init__(self, model: GgufModel) -> None:
        self.lock, self.offsets = model.lock, model.offsets

    def answer(self, prompt: str) -> str:
        clause = prompt.split("Clause: ")[1].split("\n")[0]
        return format_answer([CLAUSES[clause]] if CLAUSES[clause] in prompt else [])


def test_an_example_is_shown_without_asking_the_model(
    page: Any, bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_: Any) -> str:
        raise AssertionError("the answer was not saved")

    saved, path = open_bundle(str(bundle), bundle)
    model = RightModel(GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2))
    answers = answer_examples(saved.examples, QUESTIONS, model, saved.windows, MAX_PARTS)
    # the bundle has an answer of the tiny model to exactly these questions
    assert answers.keys() == saved.answers.keys()
    shutil.copy(path, tmp_path)
    write_bundle(tmp_path, saved.model_copy(update={"answers": answers}))
    monkeypatch.setenv("CONTRACTS_DEMO_BUNDLE", str(tmp_path))
    monkeypatch.setattr(GgufModel, "answer", refuse)
    page.run()
    assert "Not legal advice" in page.warning[0].value
    for example in saved.examples:
        page.selectbox(key="example").set_value(example.label).run()
        assert not page.exception
        assert page.subheader[0].value == "2 of 2 clause types found"
        contract, clauses = marks(page)
        for clause, sentence in CLAUSES.items():
            assert f">{clause}</span>" in contract and f">{sentence}<" in contract
            assert f"<strong>{clause}</strong>" in clauses and sentence in clauses


def test_pasted_text_is_searched_and_marked(page: Any, bundle: Path, data: SmallData) -> None:
    """The page shows what a search with the same model finds."""
    saved, path = open_bundle(str(bundle), bundle)
    model = GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    page.run()
    page.segmented_control(key="way").set_value("Paste text").run()
    page.button[0].click().run()
    assert "Paste or upload" in page.error[0].value
    page.segmented_control(key="scope").set_value("All 2 types, slower").run()
    for contract in with_both_clauses(data)[2:5]:
        page.text_area(key="text").set_value(contract.text).run()
        page.button[0].click().run()
        assert not page.exception
        *_, last = find_clauses(contract.text, QUESTIONS, model, saved.windows, MAX_PARTS)
        expected = marked_text(contract.text, last.findings, last.end)
        assert marks(page) == (expected, clause_list(contract.text, list(QUESTIONS), last))
        found = sum(bool(finding.spans) for finding in last.findings.values())
        assert page.subheader[0].value == f"{found} of 2 clause types found"
    # the result stays when something else on the page changes
    page.run()
    assert marks(page)[0] == expected


def test_a_clause_type_nobody_asked_for_is_not_reported_as_missing(
    page: Any, data: SmallData
) -> None:
    page.run()
    page.segmented_control(key="way").set_value("Paste text").run()
    page.text_area(key="text").set_value(data.validation[2].text).run()
    page.button[0].click().run()
    assert '<span>Insurance</span><span class="state">not checked</span>' in marks(page)[1]


def small_pdf(text: str) -> bytes:
    """Return a PDF of one page with ``text`` as its text layer, or without one."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer, name = PdfWriter(), NameObject
    page = writer.add_blank_page(600, 800)
    font = {"/Type": "/Font", "/Subtype": "/Type1", "/BaseFont": "/Helvetica"}
    fonts = DictionaryObject(
        {name("/F1"): DictionaryObject({name(k): name(v) for k, v in font.items()})}
    )
    page[name("/Resources")] = DictionaryObject({name("/Font"): fonts})
    if text:
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 10 Tf 20 700 Td ({text}) Tj ET".encode())
        page[name("/Contents")] = writer._add_object(stream)
    target = io.BytesIO()
    writer.write(target)
    return target.getvalue()


def test_an_uploaded_pdf_is_read(page: Any, data: SmallData) -> None:
    text = data.validation[2].text
    page.run()
    page.segmented_control(key="way").set_value("Upload a file").run()
    page.file_uploader(key="file").set_value(("a.pdf", small_pdf(text), "application/pdf")).run()
    page.button[0].click().run()
    assert not page.exception and not page.error
    assert page.subheader[0].value.endswith("clause types found")
    page.file_uploader(key="file").set_value(("scan.pdf", small_pdf(""), "application/pdf")).run()
    assert "may be a scan" in page.error[0].value
