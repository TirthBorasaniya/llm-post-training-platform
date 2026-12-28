"""Tests for the clause finder: search, time, page, uploads, and the files it runs on."""

import json
import math
import re
import threading
import tomllib
from collections.abc import Callable
from html import unescape
from pathlib import Path
from typing import Any

import httpx
import pytest

from llmplatform.common.hashing import sha256_bytes, sha256_file, sha256_text
from llmplatform.common.io import read_json, read_jsonl, write_jsonl
from llmplatform.common.render import render_contracts_demo_quality, render_contracts_demo_time
from llmplatform.contracts import bundle as bundle_module
from llmplatform.contracts import cli, demo_cli, release_cli
from llmplatform.contracts.answers import format_answer, window_prompt
from llmplatform.contracts.baselines import always_none
from llmplatform.contracts.bundle import (
    BUNDLE_FILE,
    Bundle,
    Example,
    ExampleSection,
    ExampleText,
    answer_examples,
    common_clauses,
    load_demo_config,
    open_bundle,
    pick_examples,
    quantize_checkpoint,
    read_bundle,
    write_bundle,
)
from llmplatform.contracts.confidence import (
    AbstainRule,
    ConfidenceModel,
    fit_confidence,
    read_answers,
)
from llmplatform.contracts.config import WindowSection, load_contracts_config
from llmplatform.contracts.evaluation import EvaluationSet
from llmplatform.contracts.finder import (
    Finding,
    Progress,
    Reply,
    SearchStoppedError,
    Speed,
    Stop,
    Turns,
    find_clauses,
    never,
    prompt_key,
)
from llmplatform.contracts.handoff import Combiner
from llmplatform.contracts.live import Countdown, Host, LiveSearch, Plan, parts_in_time, plan_search
from llmplatform.contracts.page import (
    clause_list,
    duration,
    marked_text,
    progress_line,
    rounded_words,
    share_read,
)
from llmplatform.contracts.predict import copies_answerer
from llmplatform.contracts.scoring import ContractInfo
from llmplatform.contracts.source import Contract, Corpus, Span
from llmplatform.contracts.split import Split, SplitName, SplitRow, read_split
from llmplatform.contracts.uploads import MAX_UPLOAD_MEGABYTES, clean_text, read_upload
from llmplatform.contracts.windows import cut_contract
from llmplatform.quantize.config import load_quantize
from tests.unit.test_contracts_handoff import make_split

pytestmark = pytest.mark.unit

WINDOWS = WindowSection(tokens=8, overlap=4)
QUESTIONS = {"Law": "Details: Which law governs?", "Term": "Details: How long?"}
TEXT = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen"


def with_statistics(answer: str, sure: float = 0.9) -> Reply:
    """Return an answer as if ``sure`` were the probability of its first token and of the rest."""
    first, other = ("[]", '["') if answer == "[]" else ('["', "[]")
    return {
        "answer": answer,
        "tokens": 2,
        "mean_logprob": math.log(sure) / 2,
        "min_logprob": math.log(sure),
        "first": {first: math.log(sure), other: math.log(1 - sure)},
    }


class ScriptedModel:
    """
    Counts every word as a token and answers through a function of the window and the clause.

    ``sure`` gives the probability behind an answer to a window and a clause.
    """

    def __init__(
        self,
        reply: Callable[[str, str], str],
        sure: Callable[[str, str], float] = lambda window, clause: 0.9,
    ) -> None:
        self.turns = Turns()
        self.reply, self.sure = reply, sure
        self.prompts: list[str] = []
        self.rated: list[str] = []

    def offsets(self, text: str) -> list[Span]:
        return [match.span() for match in re.finditer(r"\S+", text)]

    def answer(self, prompt: str, stop: Stop = never) -> Reply:
        assert self.turns.locked()
        self.prompts.append(prompt)
        reply = self.answer_of(prompt)
        if stop():
            raise SearchStoppedError
        return reply

    def rate(self, prompt: str, answer: str) -> Reply:
        assert self.turns.locked()
        self.rated.append(prompt)
        return with_statistics(answer, self.sure(*self.asked(prompt)))

    def size(self) -> tuple[int, int]:
        return 10, 6

    def asked(self, prompt: str) -> tuple[str, str]:
        window = prompt.split("<contract>\n")[1].split("\n</contract>")[0]
        return window, prompt.split("Clause: ")[1].split("\n")[0]

    def answer_of(self, prompt: str) -> Reply:
        question = self.asked(prompt)
        return with_statistics(self.reply(*question), self.sure(*question))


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
def test_an_answer_that_cannot_be_used_is_unsure(answer: str) -> None:
    model = ScriptedModel(lambda window, clause: answer if clause == "Law" else "[]")
    findings = last_state(model).findings
    assert findings == {"Law": Finding(unsure=True), "Term": Finding()}


# sure of a quote as far as its least likely token is, which is what ``with_statistics`` sets
BY_LOWEST = ConfidenceModel((0.0,) * 5, (1.0,) * 5, (3.0, 0.0, 0.0, 0.0, 0.0, 4.0))


def test_the_page_drops_the_quotes_that_the_evaluation_drops() -> None:
    contract = Contract("c", TEXT, {"Law": ((8, 18),), "Term": ()})
    replies = {
        "one": ('["three four"]', '["two"]'),
        "five": ('["six", "not there"]', "nothing"),
        "nine": ('["nine"]', '["nine ten", "twelve"]'),
    }
    sure = {"one": 0.95, "five": 0.9, "nine": 0.4}

    def key(window: str) -> str:
        return window.split()[0]

    model = ScriptedModel(
        lambda window, clause: replies[key(window)][clause == "Term"],
        lambda window, clause: sure[key(window)] - 0.3 * (clause == "Term"),
    )
    windows = {"c": cut_contract(contract, model.offsets(TEXT), WINDOWS)}
    scoring = load_contracts_config().scoring
    data = EvaluationSet([contract], windows, QUESTIONS, {"c": ContractInfo(0, "t")}, scoring)
    rows = [
        {
            "title": "c",
            "window": window.index,
            "start": window.start,
            "end": window.end,
            "clause": clause,
            **model.answer_of(window_prompt(window.text(contract), clause, question)),
        }
        for window in windows["c"]
        for clause, question in QUESTIONS.items()
    ]
    answers = read_answers(data, rows)
    confidence, seen = BY_LOWEST.confidence(answers), set()
    combiner = Combiner(data, answers, always_none([contract]))
    for threshold in (0.0, 1e-9, *sorted(set(confidence[answers.quoted]) - {0.0}), 1.0):
        expected = combiner.predictions(confidence < threshold)
        findings = last_state(model, rule=AbstainRule(BY_LOWEST, threshold)).findings
        shown = {clause: list(finding.spans) for clause, finding in findings.items()}
        assert shown == {clause: expected["c", clause] for clause in QUESTIONS}
        seen.add(json.dumps(shown))
    # nothing dropped, the answer with a quote that is not there, and then one after the other
    assert len(seen) == 6 and shown == {"Law": [], "Term": []}
    assert findings["Law"].unsure and findings["Term"].unsure


def test_a_rule_that_uses_other_features_is_refused() -> None:
    rule = AbstainRule(BY_LOWEST, 0.4)
    assert AbstainRule.from_dict(json.loads(json.dumps(rule.to_dict()))) == rule
    data = rule.to_dict()
    data["confidence"]["features"] = data["confidence"]["features"][1:]
    with pytest.raises(ValueError, match="other features"):
        AbstainRule.from_dict(data)


def test_a_long_contract_is_read_up_to_the_limit() -> None:
    last = last_state(ScriptedModel(quoting(Law="twelve", Term="two")), max_parts=1)
    assert (last.parts, last.total) == (1, 2)
    assert TEXT[: last.end].endswith("eight")
    assert not last.findings["Law"].spans and last.findings["Term"].spans


def test_known_answers_are_not_asked_again() -> None:
    model = ScriptedModel(quoting(Law="six seven"))
    texts = [ExampleText(label="e", title="t", text=TEXT)]
    examples, answers = answer_examples(texts, QUESTIONS, model, WINDOWS, 9)
    assert answers == {prompt_key(prompt): model.answer_of(prompt) for prompt in model.prompts}
    assert examples[0].result == last_state(ScriptedModel(quoting(Law="six seven")))
    asked = len(model.prompts)
    known = dict(list(answers.items())[1:])
    assert answer_examples(texts, QUESTIONS, model, WINDOWS, 9, known) == (examples, answers)
    assert len(model.prompts) == asked + 1 and not model.rated
    # answers of an earlier version get their statistics and stay as they are
    plain = {key: {"answer": reply["answer"]} for key, reply in answers.items()}
    assert answer_examples(texts, QUESTIONS, model, WINDOWS, 9, plain) == (examples, answers)
    assert len(model.prompts) == asked + 1 and len(model.rated) == asked


def test_a_search_waits_for_its_turn_and_gives_it_back_when_it_is_closed() -> None:
    model = ScriptedModel(quoting())
    first = find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9)
    assert not next(first).waiting and model.turns.locked()
    second = find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9)
    assert next(second).waiting
    first.close()
    assert not model.turns.locked()
    assert [(state.done, state.waiting) for state in second] == [
        (done, False) for done in (0, 1, 2, 2, 3, 4, 4, 5, 6)
    ]
    assert not model.turns.locked()


def test_two_searches_take_turns_by_window() -> None:
    order: list[str] = []
    waiting = threading.Event()

    def reply(window: str, clause: str) -> str:
        waiting.wait(timeout=30)  # the first answer comes when the other search is in the queue
        order.append(threading.current_thread().name)
        return "[]"

    model = ScriptedModel(reply)

    def run() -> None:
        for state in find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9):
            if state.waiting:
                waiting.set()

    threads = [threading.Thread(target=run, name=name) for name in ("first", "second")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    # the search that starts its next window at once does not get ahead of the one that waits
    windows = order[::2]
    assert order[1::2] == windows and len(windows) == 6
    assert windows[:4] in (["first", "second"] * 2, ["second", "first"] * 2)


def test_a_search_can_be_stopped_in_the_middle_of_an_answer() -> None:
    model = ScriptedModel(quoting(Law="two three"))
    stopped = threading.Event()

    def stop_at_the_third_question() -> bool:
        return stopped.is_set() or len(model.prompts) == 3

    states = list(find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9, stop_at_the_third_question))
    assert states[-1].done == 2 and not states[-1].finished
    assert states[-1].findings["Law"].spans == ((4, 13),)
    assert len(model.prompts) == 3 and not model.turns.locked()


# ============= Live search =============

SPEED = Speed(read=0.01, write=0.05)


def test_a_live_search_goes_on_in_the_background_until_it_is_stopped() -> None:
    asked, release = threading.Event(), threading.Event()

    def reply(window: str, clause: str) -> str:
        if clause == "Term":
            asked.set()
            release.wait(timeout=30)
        return "[]"

    model = ScriptedModel(reply)
    live = LiveSearch(lambda stop: find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9, stop))
    assert asked.wait(timeout=30)
    assert not live.ended(0.01)
    assert live.progress is not None and live.progress.done == 1
    live.stop()
    release.set()
    assert live.ended(30)
    # the answer that was under way is dropped, and the next search can start
    assert live.progress.done == 1 and live.error is None and not model.turns.locked()


def test_a_live_search_keeps_its_error_and_what_it_found_before() -> None:
    def reply(window: str, clause: str) -> str:
        if clause == "Term":
            raise RuntimeError("no memory")
        return format_answer(["two"])

    model = ScriptedModel(reply)
    live = LiveSearch(lambda stop: find_clauses(TEXT, QUESTIONS, model, WINDOWS, 9, stop))
    assert live.ended(30)
    assert str(live.error) == "no memory" and not model.turns.locked()
    assert live.progress is not None and live.progress.findings["Law"].spans == ((4, 7),)


def test_a_plan_covers_what_the_search_reads() -> None:
    model = ScriptedModel(quoting())
    for limit in (1, 2, 9):
        plan = plan_search(TEXT, QUESTIONS, model, WINDOWS, limit, SPEED)
        states = list(find_clauses(TEXT, QUESTIONS, model, WINDOWS, limit))
        assert len(plan.reading) == states[-1].parts and plan.end == states[-1].end
        times = [plan.seconds_until(state) for state in states]
        assert times[0] == 0 and times[-1] == pytest.approx(plan.seconds)
        assert times == sorted(times)
    # the time grows with the questions, the length, and the time per token
    one = {"Law": QUESTIONS["Law"]}
    assert plan_search(TEXT, one, model, WINDOWS, 9, SPEED).seconds < plan.seconds
    assert plan_search(TEXT, QUESTIONS, model, WINDOWS, 1, SPEED).seconds < plan.seconds
    # an answer of known length takes its own time and not that of an average one
    known = plan_search(TEXT, QUESTIONS, model, WINDOWS, 1, SPEED, 124)
    average = plan_search(TEXT, QUESTIONS, model, WINDOWS, 1, SPEED)
    assert known.seconds - average.seconds == pytest.approx(100 * SPEED.write * (1 + 8 / 3000))
    twice = Speed(read=0.02, write=0.1)
    assert plan_search(TEXT, QUESTIONS, model, WINDOWS, 9, twice).seconds == pytest.approx(
        2 * plan.seconds
    )


def test_a_slow_host_reads_fewer_parts_but_at_least_one() -> None:
    model = ScriptedModel(quoting())
    whole = " ".join([TEXT] * 9)
    part = plan_search(whole, QUESTIONS, model, WINDOWS, 1, SPEED).seconds
    limits = [
        parts_in_time(seconds, QUESTIONS, model, WINDOWS, 6, SPEED)
        for seconds in (0.0, 0.9 * part, 1.1 * part, 3.5 * part, 100 * part)
    ]
    assert limits == [1, 1, 1, 3, 6]
    host = Host(model, SPEED, 3)
    assert len(host.plan(whole, QUESTIONS, WINDOWS).reading) == 3
    assert host.words(WINDOWS) == round((8 + 2 * 4) * 0.7)


def test_the_countdown_follows_the_real_pace() -> None:
    plan = Plan(end=9, reading=(10.0, 10.0), answering=(10.0, 10.0))
    findings = {"Law": Finding(), "Term": Finding()}

    def state(part: int, done: int, waiting: bool = False) -> Progress:
        return Progress(part, 2, done, 4, 9, waiting, findings)

    clock = Countdown(plan, 100.0)
    assert clock.update(state(1, 0), 100.0) == (0.0, 40.0)
    assert clock.update(state(1, 0), 105.0) == (pytest.approx(5 / 40), 35.0)
    # reading and one answer took 30 seconds instead of 15, so the rest takes twice as long too
    share, left = clock.update(state(1, 1), 130.0)
    assert left == pytest.approx(50.0) and share == pytest.approx(30 / 80)
    # the wait for another search is not work, and the bar never moves back
    assert clock.update(state(1, 1, waiting=True), 190.0) == (share, left)
    assert clock.update(state(1, 2), 192.0)[0] >= share
    # one long answer leaves the expected time of the questions after it
    share, left = clock.update(state(2, 3), 230.0)
    assert clock.update(state(2, 3), 999.0)[1] == 0.0
    assert clock.update(state(2, 4), 1000.0) == (1.0, 0.0)


def test_times_and_lengths_are_given_as_roughly_as_they_are_known() -> None:
    assert [duration(seconds) for seconds in (1, 44, 88, 91, 149, 151, 600)] == [
        "about 10 seconds",
        "about 40 seconds",
        "about 90 seconds",
        "about 2 minutes",
        "about 2 minutes",
        "about 3 minutes",
        "about 10 minutes",
    ]
    assert [rounded_words(count) for count in (0, 52, 316, 2745, 15830)] == [
        "about 0",
        "about 50",
        "about 320",
        "about 2,700",
        "about 16,000",
    ]


def test_a_contract_with_an_unread_rest_is_not_read_whole() -> None:
    assert [share_read(end, "x" * 1000) for end in (1000, 999, 425)] == ["100%", "99%", "42%"]


def test_the_progress_line_tells_reading_from_answering() -> None:
    def line(part: int, done: int, left: float, waiting: bool = False) -> str:
        return progress_line(Progress(part, 2, done, 30, 9, waiting, {}), left)

    assert line(1, 0, 130) == "Reading part 1 of 2, about 2 minutes left"
    assert line(1, 3, 60) == "Question 4 of 15 about part 1 of 2, about 60 seconds left"
    assert line(2, 15, 40) == "Reading part 2 of 2, about 40 seconds left"
    assert line(2, 30, 1) == "Question 15 of 15 about part 2 of 2, almost done"
    assert "another visitor" in line(2, 15, 40, waiting=True)
    whole = Progress(1, 1, 2, 15, 9, False, {})
    assert progress_line(whole, 20) == "Question 3 of 15 about the contract, about 20 seconds left"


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
        "Notice": Finding(unsure=True),
        "Law": Finding(((0, 3), (8, 13)), unsure=True),
    }
    rows = clause_list(TEXT, ["Fee", "Law", "Notice", "Term"], progress(findings))
    links = re.findall(r'href="#([^"]+)"', rows)
    assert links == re.findall(r'id="([^"]+)"', marked_text(TEXT, findings, len(TEXT)))
    states = re.findall(r"<li><(?:span|strong)>(\w+)</\w+><span class=\"state\">([a-z ]+)", rows)
    assert states == [
        ("Law", "found"),
        ("Fee", "not checked"),
        ("Notice", "not sure"),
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
        examples=[
            Example(
                label="e",
                title="t",
                text=TEXT,
                result=last_state(ScriptedModel(quoting(Law="six seven"))),
            )
        ],
        answers={"key": with_statistics("[]")},
        sample_tokens={"Law": 9, "Term": 2},
        abstain=AbstainRule(BY_LOWEST, 0.25).to_dict(),
    )
    write_bundle(folder, item)
    return item, folder


def test_a_bundle_is_opened_from_a_folder(bundle: tuple[Bundle, Path], tmp_path: Path) -> None:
    item, folder = bundle
    assert open_bundle(str(folder), tmp_path) == (item, folder / "m.gguf")
    (folder / "m.gguf").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="checksum"):
        open_bundle(str(folder), tmp_path)
    # the finished examples do not need the model
    assert read_bundle(str(folder)).rule == AbstainRule(BY_LOWEST, 0.25)
    (example,) = read_bundle(str(folder)).examples
    assert example.result.finished
    assert [TEXT[slice(*span)] for span in example.result.findings["Law"].spans] == ["six seven"]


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
        ExampleText(label="One", title="c1", text="one two 1")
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


class Builder:
    """Runs the build command with a scripted model and without a converter."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.model, self.output = ScriptedModel(quoting(Law="one two")), folder / "demo"
        self.converted: list[tuple[Path, str]] = []
        corpus, split = small_corpus()
        self.config = load_contracts_config()
        settings = load_demo_config().model_copy(
            update={"examples": [ExampleSection(title="c1", label="One")]}
        )
        monkeypatch.setenv("CKPT_ROOT", "/checkpoints")
        self.results = folder / "results"
        monkeypatch.setattr(cli, "results_dir", lambda root: self.results)
        monkeypatch.setattr(demo_cli, "_load", lambda: (self.config, corpus, split))
        monkeypatch.setattr(demo_cli, "load_demo_config", lambda: settings)
        monkeypatch.setattr(demo_cli, "llama_cpp_dir", lambda path: folder)
        monkeypatch.setattr(demo_cli, "quantize_checkpoint", self.quantize)
        monkeypatch.setattr(demo_cli, "GgufModel", lambda *_: self.model)

    def quantize(self, checkpoint: Path, name: str, output: Path, *_: Any) -> Path:
        self.converted.append((checkpoint, name))
        output.mkdir()
        (output / "m.gguf").write_bytes(b"weights")
        return output / "m.gguf"

    def run(self, *options: str) -> Bundle:
        command = ["build", "--name", "contracts_sft", "--output", str(self.output), *options]
        assert demo_cli.main(command) == 0
        return open_bundle(str(self.output), self.output)[0]


def test_the_build_command_writes_a_complete_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(tmp_path, monkeypatch)
    built, prompts = builder.run(), builder.model.prompts
    assert builder.converted == [(Path("/checkpoints/contracts_sft/merged"), "contracts_sft")]
    assert built.questions == QUESTIONS and built.common == ["Law"]
    assert built.windows == builder.config.windows
    # two questions about the example and two about the sample
    assert built.answers == {
        prompt_key(prompt): with_statistics(answer)
        for prompt, answer in zip(prompts, ('["one two"]', "[]", "[]", "[]"), strict=True)
    }
    sample = load_demo_config().sample_text()
    assert [sample in prompt for prompt in prompts] == [False, False, True, True]
    assert built.sample_tokens == {"Law": 2, "Term": 2} and built.sample_length(["Law"]) == 2
    (example,) = built.examples
    assert example.label == "One" and example.result.finished
    assert example.result.findings == {"Law": Finding(((0, 7),)), "Term": Finding()}
    # the folder can be uploaded as it is
    assert sorted(path.name for path in builder.output.iterdir()) == [
        "README.md",
        BUNDLE_FILE,
        "m.gguf",
    ]
    assert (builder.output / "README.md").read_text().startswith("---\nlicense: apache-2.0\n")


def test_a_build_takes_over_the_threshold_of_its_model_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(tmp_path, monkeypatch)
    assert builder.run().rule is None
    report = {"chosen": {"threshold": 0.99}, "confidence": BY_LOWEST.to_dict()}
    path = builder.results / "contracts/handoff/contracts_sft_q4_k_m.json"
    path.parent.mkdir(parents=True)
    for checksum in (sha256_bytes(b"other weights"), sha256_bytes(b"weights")):
        path.write_text(json.dumps({"metrics": {"model_sha256": checksum, **report}}))
        built = builder.run("--keep")
        fits = checksum == built.sha256
        assert built.rule == (AbstainRule(BY_LOWEST, 0.99) if fits else None)
        # the finished examples follow the same rule as a live search
        found = Finding(unsure=True) if fits else Finding(((0, 7),))
        assert built.examples[0].result.findings == {"Law": found, "Term": Finding()}


def test_a_build_can_keep_the_model_and_the_answers_of_an_earlier_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = Builder(tmp_path, monkeypatch)
    built, asked = builder.run(), len(builder.model.prompts)
    # a description from before the examples had results and the answers their statistics
    file = builder.output / BUNDLE_FILE
    old = json.loads(file.read_text())
    for example in old["examples"]:
        del example["result"]
    old["answers"] = {key: reply["answer"] for key, reply in old["answers"].items()}
    del old["abstain"]
    file.write_text(json.dumps(old))
    assert builder.run("--keep") == built
    assert len(builder.converted) == 1 and len(builder.model.prompts) == asked
    assert builder.model.rated == builder.model.prompts
    (builder.output / "m.gguf").write_bytes(b"other weights")
    with pytest.raises(ValueError, match="checksum"):
        builder.run("--keep")


def test_the_time_command_measures_the_sample_and_the_examples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle: tuple[Bundle, Path]
) -> None:
    described, folder = bundle
    model = ScriptedModel(quoting(Law="six seven"))
    threads: list[int] = []

    def load(source: str, item: Bundle, settings: Any, count: int, cache: Path) -> Host:
        threads.append(count)
        return Host(model, SPEED, 2)

    monkeypatch.setattr(demo_cli, "load_host", load)
    monkeypatch.setattr(demo_cli, "results_dir", lambda root: tmp_path)
    assert demo_cli.main(["time", "--bundle", str(folder)]) == 0
    result = json.loads((tmp_path / demo_cli.TIME_FILE).read_text())
    metrics = result["metrics"]
    assert threads == [metrics["threads"]] == [load_demo_config().threads]
    assert metrics["model_sha256"] == described.sha256 and metrics["clause_types"] == 1
    sample, example = metrics["texts"]
    assert (sample["text"], sample["parts"]) == (demo_cli.SAMPLE_NAME, 2)
    assert (example["text"], example["parts"], example["words"]) == ("e", 2, 12)
    assert example["clause_types_found"] == 1 and example["expected_seconds"] > 0
    # the sample is announced with the length of its own answers
    plan = Host(model, SPEED, 2).plan(
        load_demo_config().sample_text(), {"Law": QUESTIONS["Law"]}, WINDOWS, 9
    )
    assert sample["expected_seconds"] == pytest.approx(plan.seconds)
    result["environment"]["hardware"]["cpu"] = "x86_64 Intel(R) Xeon(R) Gold 6130 CPU @ 2.10GHz"
    sample["seconds"], example["seconds"] = 48.4, 1.2
    assert render_contracts_demo_time(result) == (
        "Measured on 2 cores (x86_64 Intel Xeon Gold 6130): the short sample takes 48 seconds, "
        "and longer contracts take 1.7 minutes per 1,000 words, with the 1 most common clause "
        "types."
    )


def test_the_sample_is_short_and_fits_the_common_clause_types() -> None:
    text = load_demo_config().sample_text()
    assert 200 <= len(text.split()) <= 400 and text.isascii()
    for words in ("governed by the laws", "may assign", "terminate", "license", "calendar year"):
        assert words in text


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
        assert not model.turns.locked()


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


class ValidationRun:
    """
    Runs the commands about the validation answers with a scripted model on 60 contracts.

    The model finds the marked passages. A third of the other answers quote the start of the
    window, and the model is less sure of these.
    """

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.data, self.folder = make_split(60, 1, companies=20), folder
        contracts, config = list(self.data.contracts), load_contracts_config()
        questions = dict(self.data.questions)
        self.model = ScriptedModel(self.reply, self.sure)
        rows = [
            SplitRow(item.title, sha256_text(item.text), "validation", group, "t")
            for item, group in zip(contracts, self.data.groups, strict=True)
        ]
        corpus = Corpus(contracts, questions, frozenset())
        settings = config.model_copy(update={"scoring": self.data.scoring})
        for module in (cli, demo_cli, release_cli):
            monkeypatch.setattr(module, "_load", lambda: (settings, corpus, Split("", tuple(rows))))
            monkeypatch.setattr(module, "_roots", lambda: (folder, folder))
            monkeypatch.setattr(module, "results_dir", lambda root: folder / "results")
        monkeypatch.setattr(demo_cli, "GgufModel", lambda *_: self.model)
        self.files = folder / "files"
        self.files.mkdir()
        (self.files / "m.gguf").write_bytes(b"weights")
        bundle = Bundle(
            name="sft",
            file="m.gguf",
            sha256=sha256_bytes(b"weights"),
            quant_type="Q4_K_M",
            dataset="d",
            license="l",
            windows=WindowSection(tokens=150, overlap=40),
            context_tokens=64,
            max_answer_tokens=8,
            questions=questions,
            common=[],
            examples=[],
            answers={},
            sample_tokens={},
        )
        write_bundle(self.files, bundle)
        self.answers = cli.predictions_path(folder, "sft_q4_k_m", "validation")

    def marked(self, window: str, clause: str) -> list[str]:
        # every contract has its number in front of every word
        contract = self.data.contracts[int(re.findall(r"\d{7}", window)[0][:3])]
        passages = [contract.text[slice(*span)] for span in contract.clauses[clause]]
        return [passage for passage in passages if passage in window]

    def wrong(self, window: str, clause: str) -> bool:
        return not self.marked(window, clause) and int(sha256_text(window + clause), 16) % 3 == 0

    def reply(self, window: str, clause: str) -> str:
        wrong = [window[:60]] if self.wrong(window, clause) else []
        return format_answer(self.marked(window, clause) or wrong)

    def sure(self, window: str, clause: str) -> float:
        return 0.6 if self.wrong(window, clause) else 0.97

    def run(self, command: str) -> int:
        return demo_cli.main([command, "--bundle", str(self.files), "--cpus", "2"])

    def metrics(self, name: str) -> dict[str, Any]:
        return dict(read_json(self.folder / f"results/{name}.json")["metrics"])


def test_the_threshold_of_the_quantized_model_is_fitted_on_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ValidationRun(tmp_path, monkeypatch)
    assert run.run("score") == 0
    asked = len(run.model.prompts)
    assert run.run("threshold") == 0
    # the answers were there
    assert len(run.model.prompts) == asked and not run.model.rated
    report = run.metrics("contracts/handoff/sft_q4_k_m")
    assert report["model_sha256"] == sha256_bytes(b"weights")
    assert report["answers_sha256"] == sha256_file(run.answers)
    before, after = (report[part]["absent_accuracy"]["value"] for part in ("before", "after"))
    assert before < 0.7 and after > 0.95
    answers = read_answers(run.data, read_jsonl(run.answers))
    assert report["confidence"] == fit_confidence(answers, answers.judged).to_dict()


def test_the_quantized_model_is_compared_with_the_full_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ValidationRun(tmp_path, monkeypatch)
    command = ["compare", "--bundle", str(run.files)]
    assert run.run("score") == 0
    with pytest.raises(SystemExit, match="answer the validation questions with sft"):
        demo_cli.main(command)
    # the full model makes none of the mistakes
    rows = read_jsonl(run.answers)
    right = [{**row, "answer": "[]"} if row["min_logprob"] < math.log(0.7) else row for row in rows]
    full = cli.predictions_path(tmp_path, "sft", "validation")
    write_jsonl(full, right)
    assert demo_cli.main(command) == 0
    whole = run.metrics("contracts_demo_quality")
    assert (whole["full"], whole["quantized"]) == ("sft", "sft_q4_k_m")
    assert whole["bytes"] == {"sft": 20, "sft_q4_k_m": 6}
    systems, change = whole["systems"], whole["change"]
    assert (
        systems["sft_q4_k_m"]["before"] == run.metrics("contracts/validation/sft_q4_k_m")["overall"]
    )
    assert systems["sft_q4_k_m"]["answers_sha256"] == sha256_file(run.answers)
    lost = change["before"]["absent_accuracy"]
    assert lost["value"] == pytest.approx(
        systems["sft_q4_k_m"]["before"]["absent_accuracy"]["value"]
        - systems["sft"]["before"]["absent_accuracy"]["value"]
    )
    assert lost["low"] <= lost["value"] <= lost["high"] < 0
    # the threshold wins most of it back
    assert abs(change["after"]["f1"]["value"]) < abs(change["before"]["f1"]["value"]) / 2
    # before both have token statistics there is no threshold to compare
    write_jsonl(full, [{key: row[key] for key in row if key != "first"} for row in right])
    assert demo_cli.main(command) == 0
    plain = run.metrics("contracts_demo_quality")
    assert list(plain["change"]) == ["before"] and plain["change"]["before"] == change["before"]


def test_answers_without_statistics_get_them_and_stay_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = ValidationRun(tmp_path, monkeypatch)
    assert run.run("score") == 0
    whole, asked = read_jsonl(run.answers), len(run.model.prompts)
    old = [{key: row[key] for key in list(row)[:6]} for row in whole]
    assert all("first" not in row and "answer" in row for row in old)
    write_jsonl(run.answers, old)

    def stop_after(count: int) -> Callable[[str, str], Reply]:
        rate = run.model.rate

        def limited(prompt: str, answer: str) -> Reply:
            if len(run.model.rated) == count:
                raise KeyboardInterrupt
            return rate(prompt, answer)

        return limited

    with monkeypatch.context() as patch:
        patch.setattr(run.model, "rate", stop_after(100))
        with pytest.raises(KeyboardInterrupt):
            run.run("threshold")
    kept = run.answers.with_suffix(demo_cli.PLAIN_SUFFIX)
    saved = len(read_jsonl(run.answers))
    assert read_jsonl(kept) == old and 0 < saved <= 100
    assert run.run("threshold") == 0
    # no question was answered again, and only those after the last save were rated again
    assert read_jsonl(run.answers) == whole and len(run.model.prompts) == asked
    assert len(run.model.rated) == 100 + len(whole) - saved
    assert read_jsonl(kept) == old


def test_the_table_shows_both_models_and_their_difference() -> None:
    def rates(f1: float) -> dict[str, dict[str, float]]:
        names = ("f1", "present_recall", "absent_accuracy")
        return {name: {"value": f1, "low": f1 - 0.01, "high": f1 + 0.01} for name in names}

    metrics: dict[str, Any] = {
        "full": "sft",
        "quantized": "sft_q4_k_m",
        "bytes": {"sft": 3 * 2**30, "sft_q4_k_m": 2**30},
        "systems": {
            "sft": {"before": rates(0.55), "after": rates(0.58)},
            "sft_q4_k_m": {"before": rates(0.5), "after": rates(0.56)},
        },
        "change": {"before": rates(-0.05), "after": rates(-0.02)},
    }

    def lines() -> list[str]:
        text = render_contracts_demo_quality({"metrics": metrics})
        assert text.startswith("Validation scores, not test scores.")
        assert ("threshold of its own" in text) == ("after" in metrics["change"])
        return [line for line in text.splitlines() if line.startswith("|")]

    _, _, full, quantized, difference = lines()
    assert full.startswith("| sft | 16 | 3.0 | 0.550 | 0.580 | 0.550 |")
    assert quantized.startswith("| sft_q4_k_m | 4 | 1.0 | 0.500 | 0.560 |")
    assert difference.startswith(
        "| difference |  |  | -0.050 (-0.060 to -0.040) | -0.020 (-0.030 to -0.010) |"
    )
    del metrics["change"]["after"]
    header, _, full, *_ = lines()
    assert "with threshold" not in header and full == "| sft | 16 | 3.0 | 0.550 | 0.550 | 0.550 |"
