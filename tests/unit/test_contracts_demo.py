"""Tests for the clause finder: search, page, uploads, and the files it runs on."""

import json
import re
import threading
import tomllib
from collections.abc import Callable
from html import unescape
from pathlib import Path
from typing import Any

import httpx
import pytest

from llmplatform.common.hashing import sha256_bytes
from llmplatform.contracts import bundle as bundle_module
from llmplatform.contracts import cli, demo_cli
from llmplatform.contracts.answers import format_answer, window_prompt
from llmplatform.contracts.bundle import (
    BUNDLE_FILE,
    Bundle,
    Example,
    ExampleSection,
    answer_examples,
    common_clauses,
    load_demo_config,
    open_bundle,
    pick_examples,
    quantize_checkpoint,
    write_bundle,
)
from llmplatform.contracts.config import WindowSection, load_contracts_config
from llmplatform.contracts.finder import Finding, Progress, find_clauses, prompt_key
from llmplatform.contracts.page import clause_list, marked_text
from llmplatform.contracts.predict import copies_answerer
from llmplatform.contracts.source import Contract, Corpus, Span
from llmplatform.contracts.split import Split, SplitName, SplitRow, read_split
from llmplatform.contracts.uploads import MAX_UPLOAD_MEGABYTES, clean_text, read_upload
from llmplatform.contracts.windows import cut_contract
from llmplatform.quantize.config import load_quantize

pytestmark = pytest.mark.unit

WINDOWS = WindowSection(tokens=8, overlap=4)
QUESTIONS = {"Law": "Details: Which law governs?", "Term": "Details: How long?"}
TEXT = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"


class ScriptedModel:
    """Counts every word as a token and answers through a function of the window and the clause."""

    def __init__(self, reply: Callable[[str, str], str]) -> None:
        self.lock = threading.Lock()
        self.reply = reply
        self.prompts: list[str] = []

    def offsets(self, text: str) -> list[Span]:
        return [match.span() for match in re.finditer(r"\S+", text)]

    def answer(self, prompt: str) -> str:
        assert self.lock.locked()
        self.prompts.append(prompt)
        return self.answer_of(prompt)

    def answer_of(self, prompt: str) -> str:
        window = prompt.split("<contract>\n")[1].split("\n</contract>")[0]
        return self.reply(window, prompt.split("Clause: ")[1].split("\n")[0])


def quoting(**quotes: str) -> Callable[[str, str], str]:
    """Return a reply that quotes one passage per clause wherever the window holds it."""

    def reply(window: str, clause: str) -> str:
        quote = quotes.get(clause)
        return format_answer([quote] if quote and quote in window else [])

    return reply


def last_state(model: ScriptedModel, text: str = TEXT, **options: Any) -> Progress:
    *_, last = find_clauses(text, QUESTIONS, model, WINDOWS, **{"max_parts": 9, **options})
    return last


# ============= Search =============


def test_every_question_is_asked_about_every_window_of_the_evaluation() -> None:
    model = ScriptedModel(quoting())
    contract = Contract("", TEXT, {})
    states = list(find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9))
    windows = cut_contract(contract, model.offsets(TEXT), WINDOWS)
    assert len(windows) == 3
    # questions about one window are adjacent, so that the window is read once
    assert model.prompts == [
        window_prompt(window.text(contract), clause, question)
        for window in windows
        for clause, question in QUESTIONS.items()
    ]
    assert [state.done for state in states] == [0, 1, 2, 2, 3, 4, 4, 5, 6]
    assert [state.part for state in states] == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert states[-1].finished and not states[-2].finished


def test_a_clause_in_two_windows_is_one_passage_of_the_contract() -> None:
    last = last_state(ScriptedModel(quoting(Law="six seven")))
    (span,) = last.findings["Law"].spans
    assert TEXT[slice(*span)] == "six seven"
    assert last.findings["Term"] == Finding()


@pytest.mark.parametrize("answer", ["no such clause", '["words that are not there"]', '["six", 1]'])
def test_an_answer_that_cannot_be_used_is_unclear(answer: str) -> None:
    model = ScriptedModel(lambda window, clause: answer if clause == "Law" else "[]")
    findings = last_state(model).findings
    assert findings == {"Law": Finding(unclear=True), "Term": Finding()}


def test_a_long_contract_is_read_up_to_the_limit() -> None:
    last = last_state(ScriptedModel(quoting(Law="twelve", Term="two")), max_parts=1)
    assert (last.parts, last.total) == (1, 2)
    assert TEXT[: last.end].endswith("eight")
    assert not last.findings["Law"].spans and last.findings["Term"].spans


def test_saved_answers_need_neither_the_model_nor_its_turn() -> None:
    model = ScriptedModel(quoting(Law="six seven"))
    example = Example(label="", title="", text=TEXT)
    saved = answer_examples([example], QUESTIONS, model, WINDOWS, 9)
    assert saved == {prompt_key(prompt): model.answer_of(prompt) for prompt in model.prompts}
    expected, asked = last_state(model), len(model.prompts)
    with model.lock:
        assert last_state(model, saved=saved) == expected
    assert len(model.prompts) == asked


def test_a_search_waits_for_its_turn_and_gives_it_back_when_it_is_stopped() -> None:
    model = ScriptedModel(quoting())
    first = find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9)
    assert not next(first).waiting
    assert next(first).done == 1 and model.lock.locked()
    second = find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9)
    assert next(second).waiting
    first.close()
    assert not model.lock.locked()
    assert next(second).done == 1
    # between two windows another search gets a turn
    assert [state.done for state in (next(second), next(second))] == [2, 2]
    assert not model.lock.locked()


# ============= Page =============


def plain(page: str) -> str:
    """Return the contract that a reader sees, without the names of the clauses."""
    return unescape(
        re.sub(r"<[^>]+>", "", re.sub(r'<span class="clause-name".*?</span>', "", page))
    )


def test_overlapping_passages_are_marked_without_changing_the_text() -> None:
    text = 'Fee < 5% & "fixed".\nLaw of <b>Utah</b> applies.'
    findings = {
        "Law": Finding(((20, 47),)),
        "A & B": Finding(((4, 19), (27, 38))),
        "Term": Finding(),
    }
    page = marked_text(text, findings, len(text))
    assert plain(page) == text
    assert "<b>" not in page and "&lt;b&gt;Utah&lt;/b&gt;" in page
    assert re.findall(r'id="[^"]+">([^<]+)<', page) == ["A &amp; B", "Law", "A &amp; B"]
    assert page.count('class="clause-name"') == 3
    assert re.findall(r'title="([^"]+)"', page) == ["A &amp; B", "Law", "Law, A &amp; B", "Law"]


def test_text_that_was_not_read_looks_different() -> None:
    page = marked_text(TEXT, {"Law": Finding()}, 7)
    assert page.endswith(f'one two<span class="unread">{TEXT[7:]}</span></div>')


def progress(findings: dict[str, Finding], done: int = 2) -> Progress:
    return Progress(1, 1, done, 2, len(TEXT), False, findings)


def test_the_list_links_to_every_passage_and_names_the_rest() -> None:
    # asked in another order than they are listed
    findings = {
        "Term": Finding(),
        "Notice": Finding(unclear=True),
        "Law": Finding(((0, 3), (8, 13)), unclear=True),
    }
    rows = clause_list(TEXT, ["Fee", "Law", "Notice", "Term"], progress(findings))
    links = re.findall(r'href="#([^"]+)"', rows)
    assert links == re.findall(r'id="([^"]+)"', marked_text(TEXT, findings, len(TEXT)))
    states = re.findall(r"<li><(?:span|strong)>(\w+)</\w+><span class=\"state\">([a-z ]+)", rows)
    assert states == [
        ("Law", "found"),
        ("Fee", "not checked"),
        ("Notice", "unclear answer"),
        ("Term", "not found"),
    ]


def test_a_clause_is_not_found_only_after_the_whole_search() -> None:
    state = progress({"Law": Finding()}, done=1)
    assert "searching" in clause_list(TEXT, ["Law"], state, running=True)
    # after a stop
    assert "not checked" in clause_list(TEXT, ["Law"], state)


# ============= Uploads =============


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_text_files_are_read_in_common_encodings(encoding: str) -> None:
    assert read_upload("Café “fee”\r\nis 5 €.\r\n".encode(encoding)) == "Café “fee”\nis 5 €."


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"PK\x03\x04\0\0", "neither a PDF nor plain text"),
        (b"a" * (MAX_UPLOAD_MEGABYTES * 2**20 + 1), "larger than"),
    ],
)
def test_other_files_are_refused_with_the_reason(data: bytes, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        read_upload(data)


def test_clean_text_can_always_be_written() -> None:
    assert clean_text("\ufeff a\0b\ud835c\rd ") == "abc\nd"


# ============= Bundle =============


@pytest.fixture()
def bundle(tmp_path: Path) -> tuple[Bundle, Path]:
    """Return a bundle whose model file holds a few bytes, and its folder."""
    folder = tmp_path / "bundle"
    folder.mkdir()
    (folder / "m.gguf").write_bytes(b"weights")
    item = Bundle(
        name="m",
        file="m.gguf",
        sha256=sha256_bytes(b"weights"),
        quant_type="Q4_K_M",
        dataset="d",
        license="l",
        windows=WINDOWS,
        context_tokens=64,
        max_answer_tokens=8,
        questions=QUESTIONS,
        common=["Law"],
        examples=[Example(label="e", title="t", text=TEXT)],
        answers={"key": "[]"},
    )
    write_bundle(folder, item)
    return item, folder


def test_a_bundle_is_opened_from_a_folder(bundle: tuple[Bundle, Path], tmp_path: Path) -> None:
    item, folder = bundle
    assert open_bundle(str(folder), tmp_path) == (item, folder / "m.gguf")
    (folder / "m.gguf").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="checksum"):
        open_bundle(str(folder), tmp_path)


def test_a_bundle_names_a_file_next_to_it(bundle: tuple[Bundle, Path]) -> None:
    with pytest.raises(ValueError, match="next to the description"):
        Bundle.model_validate(bundle[0].model_dump() | {"file": "../m.gguf"})


def test_a_bundle_is_downloaded_once_and_verified(
    bundle: tuple[Bundle, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item, folder = bundle
    requests, files = [], {BUNDLE_FILE: (folder / BUNDLE_FILE).read_bytes(), "m.gguf": b"weights"}

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request.url.path)
        # model hosts redirect to a storage server
        if request.url.host == "host":
            return httpx.Response(302, headers={"location": f"http://cdn{request.url.path}"})
        return httpx.Response(200, content=files[request.url.path.rsplit("/", 1)[-1]])

    monkeypatch.setattr(
        bundle_module,
        "http_client",
        lambda **options: httpx.Client(transport=httpx.MockTransport(answer), **options),
    )
    cache = tmp_path / "cache"
    _, path = open_bundle("http://host/files/", cache)
    assert path.read_bytes() == b"weights"
    assert requests.count("/files/m.gguf") == 2
    assert open_bundle("http://host/files", cache) == (item, path)
    assert requests.count("/files/m.gguf") == 2
    files["m.gguf"] = b"cut off"
    with pytest.raises(ValueError, match="checksum"):
        open_bundle("http://host/files", tmp_path / "empty")
    assert not list((tmp_path / "empty").glob("*.gguf"))


def test_the_float_file_is_not_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    checkpoint, output = tmp_path / "merged", tmp_path / "out"
    with pytest.raises(FileNotFoundError, match="merge the model first"):
        quantize_checkpoint(checkpoint, "m", output, "Q4_K_M", tmp_path)
    checkpoint.mkdir()
    (checkpoint / "tokenizer.json").touch()

    def convert(command: list[str], check: bool) -> None:
        assert check and command[2] == str(checkpoint)
        Path(command[4]).write_bytes(b"float")

    def fail(*_: Any) -> None:
        raise RuntimeError("no")

    monkeypatch.setattr("subprocess.run", convert)
    monkeypatch.setattr(bundle_module, "quantize_with_library", lambda *names: names[1].touch())
    assert quantize_checkpoint(checkpoint, "m", output, "Q4_K_M", tmp_path).name == "m-Q4_K_M.gguf"
    monkeypatch.setattr(bundle_module, "quantize_with_library", fail)
    with pytest.raises(RuntimeError):
        quantize_checkpoint(checkpoint, "n", output, "Q4_K_M", tmp_path)
    assert [path.name for path in output.iterdir()] == ["m-Q4_K_M.gguf"]


# ============= Contents =============


def small_corpus() -> tuple[Corpus, Split]:
    """Return one contract for each of three splits."""
    from llmplatform.common.hashing import sha256_text

    clauses: list[dict[str, tuple[Span, ...]]] = [
        {"Law": ((0, 3),), "Term": ()},
        {"Law": (), "Term": ()},
        {"Law": ((0, 3),), "Term": ((4, 7),)},
    ]
    contracts = [Contract(f"c{i}", f"one two {i}", item) for i, item in enumerate(clauses)]
    names: tuple[SplitName, ...] = ("train", "validation", "test")
    rows = [
        SplitRow(contract.title, sha256_text(contract.text), name, i, "other")
        for i, (contract, name) in enumerate(zip(contracts, names, strict=True))
    ]
    return Corpus(contracts, QUESTIONS, frozenset({"c2"})), Split("", tuple(rows))


def test_only_validation_contracts_can_be_examples() -> None:
    corpus, split = small_corpus()
    wanted = [ExampleSection(title="c1", label="One")]
    assert pick_examples(corpus, split, wanted) == [
        Example(label="One", title="c1", text="one two 1")
    ]
    for title in ("c0", "c2"):
        with pytest.raises(ValueError, match=f"not a validation contract: {title}"):
            pick_examples(corpus, split, [ExampleSection(title=title, label="")])


def test_common_clauses_are_ordered_by_frequency() -> None:
    corpus, _ = small_corpus()
    assert common_clauses(corpus.contracts, 0.0) == ["Law", "Term"]
    assert common_clauses(corpus.contracts, 0.5) == ["Law"]


def test_the_settings_fit_the_model_and_the_split(root: Path) -> None:
    config, settings = load_contracts_config(), load_demo_config()
    # instruction, question, and chat template take under 256 tokens
    needed = config.windows.tokens + config.training.max_answer_tokens + 256
    assert settings.context_tokens >= needed
    rows = read_split(root / config.split.file).by_title()
    assert {rows[item.title].split for item in settings.examples} == {"validation"}
    assert settings.quant_type == load_quantize().gguf.quant_type


def test_the_requirements_of_the_page_come_from_the_lock_file(root: Path) -> None:
    text = (root / "demo/requirements.txt").read_text()
    project = tomllib.loads((root / "pyproject.toml").read_text())
    locked = {
        item["name"]: item["version"]
        for item in tomllib.loads((root / "uv.lock").read_text())["package"]
    }
    pins = dict(re.findall(r"^([a-z0-9-]+)==([^\s;]+)", text, flags=re.MULTILINE))
    assert {name: locked[name] for name in pins} == pins
    direct = (
        project["project"]["dependencies"] + project["project"]["optional-dependencies"]["demo"]
    )
    assert set(direct) <= {f"{name}=={version}" for name, version in pins.items()}
    (index,) = project["tool"]["uv"]["index"]
    assert f"--extra-index-url {index['url']}" in text


def test_the_build_command_writes_a_complete_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus, split = small_corpus()
    config = load_contracts_config()
    settings = load_demo_config().model_copy(
        update={"examples": [ExampleSection(title="c1", label="One")]}
    )
    model = ScriptedModel(quoting(Law="one two"))
    calls = []

    def quantize(checkpoint: Path, name: str, output: Path, *_: Any) -> Path:
        calls.append((checkpoint, name))
        output.mkdir()
        (output / "m.gguf").write_bytes(b"weights")
        return output / "m.gguf"

    monkeypatch.setenv("CKPT_ROOT", "/checkpoints")
    monkeypatch.setattr(demo_cli, "_load", lambda: (config, corpus, split))
    monkeypatch.setattr(demo_cli, "load_demo_config", lambda: settings)
    monkeypatch.setattr(demo_cli, "llama_cpp_dir", lambda path: tmp_path)
    monkeypatch.setattr(demo_cli, "quantize_checkpoint", quantize)
    monkeypatch.setattr(demo_cli, "GgufModel", lambda *_: model)
    output = tmp_path / "demo"
    command = ["build", "--name", "contracts_sft", "--output", str(output)]
    assert demo_cli.main(command) == 0
    assert calls == [(Path("/checkpoints/contracts_sft/merged"), "contracts_sft")]
    built, _ = open_bundle(str(output), tmp_path)
    assert built.questions == QUESTIONS and built.common == ["Law"]
    assert built.windows == config.windows and [item.label for item in built.examples] == ["One"]
    assert built.answers == {prompt_key(prompt): '["one two"]' for prompt in model.prompts[:1]} | {
        prompt_key(prompt): "[]" for prompt in model.prompts[1:]
    }


def test_copies_of_a_model_share_the_questions_by_window() -> None:
    together = threading.Barrier(2, timeout=30)

    def reply(window: str, clause: str) -> str:
        if clause == "Law":
            together.wait()  # until the other copy is in another window
        return format_answer([f"{window} {clause}"])

    models = [ScriptedModel(reply) for _ in range(2)]
    prompts = [
        window_prompt(window, clause, question)
        for window in ("one", "two", "three", "four")
        for clause, question in QUESTIONS.items()
    ]
    answers = copies_answerer(models, len(QUESTIONS))(prompts)
    assert [row["answer"] for row in answers] == [
        format_answer([f"{window} {clause}"])
        for window in ("one", "two", "three", "four")
        for clause in QUESTIONS
    ]
    for model in models:
        # both questions about a window go to one copy, one after the other
        pairs = zip(model.prompts[::2], model.prompts[1::2], strict=True)
        assert all(prompts.index(b) == prompts.index(a) + 1 for a, b in pairs)
        assert not model.lock.locked()


def test_the_quantized_model_is_scored_and_a_stopped_run_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle: tuple[Bundle, Path]
) -> None:
    corpus, split = small_corpus()
    model = ScriptedModel(quoting(Law="one two"))
    load = load_contracts_config(), corpus, split
    for module in (cli, demo_cli):
        monkeypatch.setattr(module, "_load", lambda: load)
        monkeypatch.setattr(module, "_roots", lambda: (tmp_path, tmp_path))
    monkeypatch.setattr(cli, "results_dir", lambda root: tmp_path / "results")
    monkeypatch.setattr(demo_cli, "GgufModel", lambda *_: model)
    described, folder = bundle
    command = ["score", "--bundle", str(folder), "--cpus", "4"]
    assert demo_cli.main(command) == 0
    name = "m_q4_k_m"
    result = tmp_path / f"results/contracts/validation/{name}.json"
    metrics = json.loads(result.read_text())["metrics"]
    # the one validation contract has neither clause, and the model quotes one
    assert metrics["model_sha256"] == described.sha256
    assert metrics["overall"]["absent_accuracy"]["value"] == 0.5
    answers = cli.predictions_path(tmp_path, name, "validation")
    whole, asked = answers.read_bytes(), len(model.prompts)
    assert whole.count(b"\n") == asked == 2
    answers.write_bytes(whole[: whole.index(b"\n") + 10])
    assert demo_cli.main(command) == 0
    assert answers.read_bytes() == whole and len(model.prompts) == asked + 1
    # another build under the same name does not take over these answers
    (folder / described.file).write_bytes(b"other weights")
    write_bundle(folder, described.model_copy(update={"sha256": sha256_bytes(b"other weights")}))
    with pytest.raises(SystemExit, match="another model file"):
        demo_cli.main(command)


def test_a_missing_converter_is_named_with_the_command_that_fetches_it(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=f"--branch {load_quantize().gguf.llama_cpp_tag} "):
        demo_cli.llama_cpp_dir(str(tmp_path))
