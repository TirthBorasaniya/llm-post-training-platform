"""Clause finder: a page that runs a quantized model on the CPU of its host."""

import logging
import os
import sys
import tempfile
import time
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

import httpx
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmplatform.common.paths import repo_root, results_dir  # noqa: E402
from llmplatform.common.render import render_block  # noqa: E402
from llmplatform.contracts.bundle import (  # noqa: E402
    Bundle,
    DemoConfig,
    load_demo_config,
    read_bundle,
)
from llmplatform.contracts.finder import Progress, find_clauses  # noqa: E402
from llmplatform.contracts.live import (  # noqa: E402
    Countdown,
    Host,
    LiveSearch,
    Plan,
    load_host,
)
from llmplatform.contracts.page import (  # noqa: E402
    STYLE,
    clause_list,
    duration,
    marked_text,
    progress_line,
    rounded_words,
    share_read,
)
from llmplatform.contracts.uploads import (  # noqa: E402
    FILE_TYPES,
    MAX_UPLOAD_MEGABYTES,
    clean_text,
    read_upload,
)

logger = logging.getLogger(__name__)

# ============= Constants =============

BUNDLE_VARIABLE = "CONTRACTS_DEMO_BUNDLE"
THREADS_VARIABLE = "CONTRACTS_DEMO_THREADS"
EXAMPLE, SAMPLE, PASTE, UPLOAD = "Finished example", "Short sample", "Paste text", "Upload a file"
REDRAW_SECONDS = 0.5
PANEL_HEIGHT = 640
RESULT = "result"

INTRODUCTION = (
    "A small language model reads a contract and looks for {count} types of clauses. "
    "It quotes each clause word for word, and the page marks the quote in the text."
)
NOTICE = (
    "**Not legal advice.** The model misses clauses and marks wrong passages. "
    '"Not found" does not mean that a contract has no such clause. '
    "This page is public, so do not enter a confidential contract."
)
FINISHED = (
    "The model has already searched these contracts, so the result is here at once. "
    f'To see it work, choose "{SAMPLE}".'
)
SLOW = (
    "The model runs on {threads} processor cores and no graphics card, so a search takes a while."
)
LIMIT = "The page reads up to {words} words of a contract, to keep the time reasonable."
LOADING = "The model is loading. After a pause of this page that takes a minute or two."
EXPECTED = "**Expected time: {time}** for {count} clause types in {words} words."
CUT = (
    " That is the first {share} of this contract. The page does not read further, to keep the time "
    "reasonable."
)
BUSY = "The model is working on the contract of another visitor, so it can take longer."
STOPPED = (
    "The search was cancelled after {done} of {total} questions. What it had found is marked, and "
    "every other clause type is listed as not checked."
)
FAILED = "The search ended with an error. Please try again."
UNSURE_NOTE = (
    'For a clause type that is "not sure", the model gave an answer that is probably wrong, so the '
    "page marks nothing."
)
UNREAD = "Only the first {share} of this contract is read. The rest is shown faded."
FOOTER = (
    "Model `{name}`, {quant_type}, sha256 `{checksum}`, on {threads} CPU threads. "
    "Contracts are kept in memory while the page is open and are not stored. The finished examples "
    "are from {dataset} by The Atticus Project, {license}. They belong to the validation part, "
    "which the model was not trained on. The short sample was written for this page."
)


# ============= Model =============


@st.cache_resource(show_spinner=False)
def describe_model(source: str) -> Bundle:
    """Return the description of the model, with the finished examples."""
    return read_bundle(source)


@st.cache_resource(show_spinner=False)
def start_loading(source: str, threads: int) -> "Future[Host]":
    """Load the model in the background, once for all visitors, while they look at an example."""
    cache = Path(tempfile.gettempdir()) / "contracts-demo"
    arguments = source, describe_model(source), load_demo_config(), threads, cache
    return ThreadPoolExecutor(1).submit(load_host, *arguments)


def loaded_host(source: str, threads: int) -> Host:
    """Return the model once it is loaded; a click on the page ends the wait."""
    loading, place = start_loading(source, threads), st.empty()
    while not loading.done():
        # every redraw is a point at which the page can end this run
        place.info(LOADING)
        wait([loading], REDRAW_SECONDS)
    place.empty()
    problem = loading.exception()
    if problem is not None:
        logger.error("the model could not be loaded", exc_info=problem)
        start_loading.clear()
        st.error("The model could not be loaded. Reload the page to try again.")
        st.stop()
    return loading.result()


# ============= Input =============


def choose_text(way: str, settings: DemoConfig) -> str:
    """Return the text to search, or an empty one while the visitor has not chosen any."""
    if way == SAMPLE:
        return settings.sample_text()
    if way == PASTE:
        return clean_text(st.text_area("Contract text", height=240, key="text"))
    types = " or ".join(FILE_TYPES)
    upload = st.file_uploader(
        f"File ({types}, up to {MAX_UPLOAD_MEGABYTES} MB)", type=list(FILE_TYPES), key="file"
    )
    if upload is None:
        return ""
    try:
        return read_upload(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return ""


def choose_questions(bundle: Bundle) -> dict[str, str]:
    """Return the questions about the clause types that the visitor wants."""
    common = f"{len(bundle.common)} common types"
    everything = f"All {len(bundle.questions)} types, slower"
    scope = st.segmented_control(
        "Clause types", [common, everything], default=common, required=True, key="scope"
    )
    names = bundle.common if scope == common else list(bundle.questions)
    return {clause: bundle.questions[clause] for clause in names}


def expectation(text: str, plan: Plan, count: int) -> str:
    """Return what the visitor should know before a search: the time, and what is read."""
    words = rounded_words(len(text[: plan.end].split()))
    line = EXPECTED.format(time=duration(plan.seconds), count=count, words=words)
    return line + (CUT.format(share=share_read(plan.end, text)) if plan.end < len(text) else "")


# ============= Search =============


def search(text: str, questions: Mapping[str, str], bundle: Bundle, host: Host, plan: Plan) -> None:
    """Search a contract, show the clauses as they are found, and keep them for the next redraw."""
    bar, button, area = st.empty(), st.empty(), st.empty()
    # a click ends this run of the page, and the end of the run ends the search
    button.button("Cancel", key="cancel")
    live = LiveSearch(
        lambda stop: find_clauses(
            text, questions, host.model, bundle.windows, host.parts, stop, bundle.rule
        )
    )
    countdown, ended, shown = Countdown(plan, time.monotonic()), False, -1
    try:
        while not ended:
            ended, progress = live.ended(REDRAW_SECONDS), live.progress
            if progress is None:
                continue
            st.session_state[RESULT] = text, progress
            share, left = countdown.update(progress, time.monotonic())
            bar.progress(min(share, 1.0), progress_line(progress, left))
            found = sum(len(finding.spans) for finding in progress.findings.values())
            if found != shown or ended:
                with area.container():
                    show(text, bundle, progress, running=not ended)
                shown = found
    finally:
        live.stop()
    bar.empty()
    button.empty()
    if live.error is not None:
        logger.error("a search failed", exc_info=live.error)
        st.error(FAILED)


def search_live(way: str, bundle: Bundle, settings: DemoConfig, source: str, threads: int) -> None:
    """Let the visitor choose a contract, say how long it will take, and search it."""
    measured = render_block("contracts_demo_time", results_dir(repo_root()))
    st.caption(" ".join(filter(None, (SLOW.format(threads=threads), measured))))
    text, questions = choose_text(way, settings), choose_questions(bundle)
    host = loaded_host(source, threads)
    if not text:
        st.markdown(LIMIT.format(words=rounded_words(host.words(bundle.windows))))
        return
    written = bundle.sample_length(questions) if way == SAMPLE else None
    plan = host.plan(text, questions, bundle.windows, written)
    st.markdown(expectation(text, plan, len(questions)))
    if host.model.turns.locked():
        st.caption(BUSY)
    found_text, progress = st.session_state.get(RESULT, (None, None))
    if st.button("Find clauses", type="primary"):
        search(text, questions, bundle, host, plan)
    elif found_text == text:
        show(text, bundle, progress)
    else:
        with st.container(height=PANEL_HEIGHT):
            st.html(marked_text(text, {}, plan.end))


# ============= Findings =============


def show(text: str, bundle: Bundle, progress: Progress, running: bool = False) -> None:
    """Show the marked contract next to the list of clause types."""
    found = sum(bool(finding.spans) for finding in progress.findings.values())
    st.subheader(f"{found} of {len(progress.findings)} clause types found")
    if not (running or progress.finished):
        st.info(STOPPED.format(done=progress.done, total=progress.total))
    if progress.end < len(text):
        st.caption(UNREAD.format(share=share_read(progress.end, text)))
    if any(finding.unsure and not finding.spans for finding in progress.findings.values()):
        st.caption(UNSURE_NOTE)
    left, right = st.columns([3, 2])
    with left.container(height=PANEL_HEIGHT):
        st.html(marked_text(text, progress.findings, progress.end))
    with right.container(height=PANEL_HEIGHT):
        st.html(clause_list(text, list(bundle.questions), progress, running))


def show_example(bundle: Bundle) -> None:
    """Show a contract that was searched when the files of the page were built."""
    st.caption(FINISHED)
    labels = [example.label for example in bundle.examples]
    label = st.selectbox("Example contract", labels, key="example")
    example = bundle.examples[labels.index(label)]
    show(example.text, bundle, example.result)


def main(settings: DemoConfig) -> None:
    """Draw the page."""
    st.set_page_config(page_title="Contract clause finder", layout="wide")
    st.html(STYLE)
    st.title("Contract clause finder")
    source = os.environ.get(BUNDLE_VARIABLE, "")
    if not source:
        st.error(f"No model is configured. Set {BUNDLE_VARIABLE} to the folder or URL of one.")
        st.stop()
    threads = int(os.environ.get(THREADS_VARIABLE, settings.threads))
    try:
        bundle = describe_model(source)
    except (httpx.HTTPError, OSError, ValueError):
        logger.exception("the description of the model could not be read")
        st.error("The files of this page cannot be read right now. Please try again later.")
        st.stop()
    start_loading(source, threads)
    st.markdown(INTRODUCTION.format(count=len(bundle.questions)))
    st.warning(NOTICE)
    way = st.segmented_control(
        "Contract", [EXAMPLE, SAMPLE, PASTE, UPLOAD], default=EXAMPLE, required=True, key="way"
    )
    if way == EXAMPLE:
        show_example(bundle)
    else:
        search_live(way, bundle, settings, source, threads)
    st.caption(
        FOOTER.format(
            name=bundle.name,
            quant_type=bundle.quant_type,
            checksum=bundle.sha256[:12],
            threads=threads,
            dataset=bundle.dataset,
            license=bundle.license,
        )
    )


main(load_demo_config())
