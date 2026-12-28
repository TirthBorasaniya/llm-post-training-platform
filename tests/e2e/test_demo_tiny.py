"""The clause finder on a tiny trained model: from the merged checkpoint to the page."""

import importlib.util
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import read_jsonl
from llmplatform.contracts import bundle as bundle_module
from llmplatform.contracts import live as live_module
from llmplatform.contracts.answers import window_prompt
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.bundle import (
    Bundle,
    ExampleText,
    answer_examples,
    load_demo_config,
    open_bundle,
    quantize_checkpoint,
    write_bundle,
)
from llmplatform.contracts.confidence import (
    AbstainRule,
    ConfidenceModel,
    fit_confidence,
    read_answers,
)
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.finder import GgufModel, Reply, SearchStoppedError, find_clauses
from llmplatform.contracts.handoff import Combiner
from llmplatform.contracts.page import clause_list, marked_text
from llmplatform.contracts.predict import chat_texts, collect, copies_answerer, run_predictions
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.source import Contract
from llmplatform.contracts.windows import cut_contract
from llmplatform.quantize.gguf import CONVERT_SCRIPT
from llmplatform.smoke.contracts import (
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
    texts = [
        ExampleText(label=f"Example {number}", title=contract.title, text=contract.text)
        for number, contract in enumerate(with_both_clauses(data)[:2], start=1)
    ]
    model = GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    windows = data.config.windows
    examples, answers = answer_examples(texts, QUESTIONS, model, windows, MAX_PARTS)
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
            answers=answers,
            sample_tokens=dict.fromkeys(QUESTIONS, 5),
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
    data: SmallData, merged: Path, tools: Path, monkeypatch: pytest.MonkeyPatch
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

    monkeypatch.setattr(whole.llama, "generate", watch)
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


def test_an_answer_comes_with_the_probabilities_of_its_tokens(
    data: SmallData, merged: Path, tools: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The threshold rests on them, so they are compared with those of the trained model."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(merged)
    trained: Any = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32)
    file = data.root / "exact.gguf"
    subprocess.run(convert(tools, merged, file, "f32"), check=True)
    model = GgufModel(file, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    chosen: list[int] = []
    chance = model._chance

    def watch(token: int, alternatives: int = 0) -> dict[str, Any]:
        chosen.append(token)
        return chance(token, alternatives)

    monkeypatch.setattr(model, "_chance", watch)

    def compare(reply: dict[str, Any], prompt: str) -> None:
        """Compare the statistics of an answer with one pass of the trained model over it."""
        text = tokenizer(chat_texts(tokenizer, [prompt])[0], add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            scores = trained(torch.tensor([[*text, *chosen]])).logits[0].log_softmax(-1)
        places = range(len(text) - 1, len(text) - 1 + len(chosen))
        values = [float(scores[place, token]) for place, token in zip(places, chosen, strict=True)]
        assert reply["tokens"] == len(chosen)
        assert reply["mean_logprob"] == pytest.approx(np.mean(values), abs=0.01)
        assert reply["min_logprob"] == pytest.approx(min(values), abs=0.02)
        best = scores[len(text) - 1].topk(5).values.tolist()
        assert list(reply["first"].values())[0] == pytest.approx(best[0], abs=0.01)

    end = model.llama.token_eos()
    for contract in data.validation[:4]:
        text = data.windows[contract.title][0].text(contract)
        for clause, question in QUESTIONS.items():
            prompt = window_prompt(text, clause, question)
            chosen.clear()
            reply = model.answer(prompt)
            compare(reply, prompt)
            generated = list(chosen)
            chosen.clear()
            rated = model.rate(prompt, reply["answer"])
            compare(rated, prompt)
            # the token that ends an answer counts, as it does for a server
            assert chosen[-1] == end
            if chosen == generated:
                # the cached prompt is read in other batches, which changes the last digits
                assert rated["mean_logprob"] == pytest.approx(reply["mean_logprob"], abs=1e-4)
                assert rated["min_logprob"] == pytest.approx(reply["min_logprob"], abs=1e-4)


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

    # the same with a threshold that drops about half of the quotes
    info = {contract.title: ContractInfo(i, "t") for i, contract in enumerate(data.validation)}
    held_out = EvaluationSet(data.validation, windows, QUESTIONS, info, data.config.scoring)
    answers = read_answers(held_out, read_jsonl(output))
    fitted = fit_confidence(answers, np.ones(len(answers.right), dtype=bool))
    confidence = fitted.confidence(answers)
    rule = AbstainRule(fitted, float(np.median(confidence[answers.quoted])) + 1e-9)
    combiner = Combiner(held_out, answers, always_none(data.validation))
    expected = combiner.predictions(confidence < rule.threshold)
    assert sum(map(len, expected.values())) < sum(map(len, scored.values()))
    for contract in data.validation:
        states = find_clauses(
            contract.text, QUESTIONS, models[0], saved.windows, MAX_PARTS, rule=rule
        )
        *_, last = states
        shown = {clause: list(finding.spans) for clause, finding in last.findings.items()}
        assert shown == {clause: expected[contract.title, clause] for clause in QUESTIONS}


# ============= Page =============


def marks_of_text(page: Any) -> str:
    """Return the contract as the page shows it."""
    values = [element.value for element in page.html]
    (contract,) = [value for value in values if value.startswith('<div class="contract">')]
    return str(contract)


def marks(page: Any) -> tuple[str, str]:
    """Return the marked contract and the list of clause types."""
    values = [element.value for element in page.html]
    (clauses,) = [value for value in values if value.startswith('<ul class="clauses">')]
    return marks_of_text(page), clauses


def choose(page: Any, way: str) -> None:
    page.run()
    page.segmented_control(key="way").set_value(way).run()
    assert not page.exception


def test_a_finished_example_is_shown_before_the_model_is_loaded(
    page: Any, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first page has to be there at once, also while a host still fetches the model."""
    release = threading.Event()
    load = live_module.load_host

    def late(*arguments: Any) -> live_module.Host:
        release.wait(timeout=120)
        return load(*arguments)

    monkeypatch.setattr(live_module, "load_host", late)
    try:
        page.run()
        assert not page.exception and "Not legal advice" in page.warning[0].value
        for example in open_bundle(str(bundle), bundle)[0].examples:
            page.selectbox(key="example").set_value(example.label).run()
            result = example.result
            expected = marked_text(example.text, result.findings, result.end)
            assert marks(page) == (expected, clause_list(example.text, list(QUESTIONS), result))
            found = sum(bool(finding.spans) for finding in result.findings.values())
            assert page.subheader[0].value == f"{found} of 2 clause types found"
    finally:
        release.set()


def test_pasted_text_is_searched_and_marked(page: Any, bundle: Path, data: SmallData) -> None:
    """The page shows what a search with the same model finds."""
    saved, path = open_bundle(str(bundle), bundle)
    model = GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    choose(page, "Paste text")
    # without a text there is a limit to read about and nothing to start
    assert "words of a contract" in page.markdown[1].value and not page.button
    page.segmented_control(key="scope").set_value("All 2 types, slower").run()
    for contract in with_both_clauses(data)[2:5]:
        page.text_area(key="text").set_value(contract.text).run()
        assert page.markdown[1].value.startswith("**Expected time: about 10 seconds**")
        assert marks_of_text(page) == marked_text(contract.text, {}, len(contract.text))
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


def test_the_page_uses_the_threshold_of_its_files(
    bundle: Path, data: SmallData, root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With a threshold above every confidence, a live search marks nothing."""
    from streamlit.testing.v1 import AppTest

    saved, path = open_bundle(str(bundle), bundle)
    (tmp_path / saved.file).symlink_to(path)
    rule = AbstainRule(ConfidenceModel.constant(0.5), 0.9)
    write_bundle(tmp_path, saved.model_copy(update={"abstain": rule.to_dict()}))
    monkeypatch.setenv("CONTRACTS_DEMO_BUNDLE", str(tmp_path))
    page = AppTest.from_file(str(root / "demo/clause_finder.py"), default_timeout=120)
    contract = with_both_clauses(data)[2]
    choose(page, "Paste text")
    page.segmented_control(key="scope").set_value("All 2 types, slower").run()
    page.text_area(key="text").set_value(contract.text).run()
    page.button[0].click().run()
    assert not page.exception and page.subheader[0].value == "0 of 2 clause types found"
    model = GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=2)
    search = find_clauses(contract.text, QUESTIONS, model, saved.windows, MAX_PARTS, rule=rule)
    *_, last = search
    text, clauses = marks(page)
    assert "<mark" not in text and clauses == clause_list(contract.text, list(QUESTIONS), last)
    # the page says so when the model had quoted something
    unsure = any(finding.unsure for finding in last.findings.values())
    assert any('"not sure"' in caption.value for caption in page.caption) == unsure


def test_the_sample_can_be_searched_at_once(page: Any) -> None:
    choose(page, "Short sample")
    text = load_demo_config().sample_text()
    assert marks_of_text(page).startswith('<div class="contract">COFFEE SUPPLY')
    page.button[0].click().run()
    assert not page.exception and not page.error
    assert page.subheader[0].value.endswith("of 1 clause types found")
    assert '<span>Insurance</span><span class="state">not checked</span>' in marks(page)[1]
    assert page.session_state["result"][0] == text


def test_a_click_ends_the_search_and_keeps_what_it_found(
    page: Any, data: SmallData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamlit ends the run of a page with an exception when a visitor clicks on something."""
    from streamlit.runtime.scriptrunner_utils.exceptions import StopException

    searches: list[live_module.LiveSearch] = []
    ended, answer = live_module.LiveSearch.ended, GgufModel.answer
    asked = threading.Event()

    def answer_until_the_click(model: GgufModel, prompt: str, stop: Any) -> Reply:
        deadline = time.monotonic() + 60
        while asked.is_set() and not stop() and time.monotonic() < deadline:
            time.sleep(0.01)
        asked.set()
        return answer(model, prompt, stop)

    def click_after_one_answer(search: live_module.LiveSearch, timeout: float) -> bool:
        searches.append(search)
        if search.progress is not None and search.progress.done == 1:
            raise StopException
        return ended(search, timeout)

    choose(page, "Paste text")
    page.segmented_control(key="scope").set_value("All 2 types, slower").run()
    page.text_area(key="text").set_value(data.validation[2].text).run()
    with monkeypatch.context() as patch:
        patch.setattr(live_module.LiveSearch, "ended", click_after_one_answer)
        patch.setattr(GgufModel, "answer", answer_until_the_click)
        page.button[0].click().run()
        assert ended(searches[-1], 60)
    # the search stopped in the middle of the second answer
    assert searches[-1].progress is not None and searches[-1].progress.done == 1
    page.run()
    assert page.info[0].value.startswith("The search was cancelled after 1 of ")
    page.button[0].click().run()
    assert not page.info and page.subheader[0].value.endswith("of 2 clause types found")


def test_a_long_contract_is_announced_and_cut(page: Any, data: SmallData) -> None:
    whole = "\n".join(contract.text for contract in data.validation)
    choose(page, "Paste text")
    page.text_area(key="text").set_value(whole).run()
    assert "The page does not read further" in page.markdown[1].value
    page.button[0].click().run()
    assert "Only the first" in "".join(caption.value for caption in page.caption)
    assert '<span class="unread">' in marks(page)[0]


def test_a_long_prompt_is_read_in_the_batches_of_the_library(
    bundle: Path, data: SmallData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page looks for a click between two batches, and that must not change an answer."""
    _, path = open_bundle(str(bundle), bundle)
    contract = data.validation[0]
    text = data.windows[contract.title][0].text(contract)
    prompts = [window_prompt(text, clause, question) for clause, question in QUESTIONS.items()]
    model = GgufModel(path, CONTEXT_TOKENS, ANSWER_TOKENS, threads=1)
    model.llama.n_batch, sizes = 32, []
    decode = model.llama._ctx.decode

    def watch(batch: Any) -> None:
        sizes.append(batch.batch.n_tokens)
        decode(batch)

    monkeypatch.setattr(model.llama._ctx, "decode", watch)

    def by_the_library(prompt: str) -> Reply:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(model, "_read", lambda tokens, stop: None)
            return model.answer(prompt)

    def every_batch(answer: Any) -> tuple[list[Reply], list[int]]:
        model.llama.reset()
        sizes.clear()
        return [answer(prompt) for prompt in prompts], list(sizes)

    expected = every_batch(by_the_library)
    assert sizes.count(32) >= 3 and every_batch(model.answer) == expected
    # stopped after one batch, and asked again
    looks = iter([False, True])
    model.llama.reset()
    with pytest.raises(SearchStoppedError):
        model.answer(prompts[0], lambda: next(looks))
    assert model.llama.n_tokens == 32
    assert [model.answer(prompt) for prompt in prompts] == expected[0]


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
    choose(page, "Upload a file")
    page.file_uploader(key="file").set_value(("a.pdf", small_pdf(text), "application/pdf")).run()
    page.button[0].click().run()
    assert not page.exception and not page.error
    assert page.subheader[0].value.endswith("clause types found")
    page.file_uploader(key="file").set_value(("scan.pdf", small_pdf(""), "application/pdf")).run()
    assert "may be a scan" in page.error[0].value
