"""Clause finder: a page that runs a quantized model on the CPU of its host."""

import os
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llmplatform.contracts.bundle import (  # noqa: E402
    Bundle,
    DemoConfig,
    load_demo_config,
    open_bundle,
)
from llmplatform.contracts.finder import GgufModel, Progress, find_clauses  # noqa: E402
from llmplatform.contracts.page import STYLE, clause_list, marked_text  # noqa: E402
from llmplatform.contracts.uploads import (  # noqa: E402
    FILE_TYPES,
    MAX_UPLOAD_MEGABYTES,
    clean_text,
    read_upload,
)

# ============= Constants =============

BUNDLE_VARIABLE = "CONTRACTS_DEMO_BUNDLE"
THREADS_VARIABLE = "CONTRACTS_DEMO_THREADS"
EXAMPLE, PASTE, UPLOAD = "Example", "Paste text", "Upload a file"
REDRAW_SECONDS = 0.5
PANEL_HEIGHT = 640

INTRODUCTION = (
    "A small language model reads a contract and looks for {count} types of clauses. "
    "It quotes each clause word for word, and the page marks the quote in the text."
)
NOTICE = (
    "**Not legal advice.** The model misses clauses and marks wrong passages. "
    '"Not found" does not mean that a contract has no such clause. '
    "This page is public, so do not enter a confidential contract."
)
LONG_CONTRACT = (
    "This contract is longer than the page reads. Only the first {share:.0%} was read; the rest is "
    "shown faded, and its clauses are missing here."
)
FOOTER = (
    "Model `{name}`, {quant_type}, {size:.1f} GB, sha256 `{checksum}`, on {threads} CPU threads. "
    "Contracts are kept in memory while the page is open and are not stored. "
    "The examples are from {dataset} by The Atticus Project, {license}. They belong to the "
    "validation part, which the model was not trained on."
)


# ============= Model =============


@st.cache_resource(show_spinner="Loading the model. This can take a minute after a pause.")
def load(source: str, threads: int) -> tuple[Bundle, GgufModel, float]:
    """Return the bundle, the loaded model, and the size of its file in GB."""
    bundle, path = open_bundle(source, Path(tempfile.gettempdir()) / "contracts-demo")
    model = GgufModel(path, bundle.context_tokens, bundle.max_answer_tokens, threads)
    return bundle, model, path.stat().st_size / 1e9


# ============= Input =============


def choose_contract(bundle: Bundle) -> tuple[str, list[str], bool]:
    """Return the chosen contract, the clause types to ask for, and whether it is an example."""
    way = st.segmented_control(
        "Contract", [EXAMPLE, PASTE, UPLOAD], default=EXAMPLE, required=True, key="way"
    )
    clauses = list(bundle.questions)
    if way == EXAMPLE:
        labels = [example.label for example in bundle.examples]
        label = st.selectbox("Example contract", labels, key="example")
        return bundle.examples[labels.index(label)].text, clauses, True
    if way == PASTE:
        text = clean_text(st.text_area("Contract text", height=240, key="text"))
    else:
        types = " or ".join(FILE_TYPES)
        upload = st.file_uploader(
            f"File ({types}, up to {MAX_UPLOAD_MEGABYTES} MB)", type=list(FILE_TYPES), key="file"
        )
        text = ""
        if upload is not None:
            try:
                text = read_upload(upload.getvalue())
            except ValueError as error:
                st.error(str(error))
    common = f"{len(bundle.common)} common types"
    scope = st.segmented_control(
        "Clause types",
        [common, f"All {len(clauses)} types, slower"],
        default=common,
        required=True,
        key="scope",
    )
    return text, bundle.common if scope == common else clauses, False


# ============= Search =============


def time_left(progress: Progress, elapsed: float) -> str:
    """Return an estimate from the parts that are done, or nothing during the first one."""
    if progress.part < 2 or not progress.done:
        return ""
    minutes = elapsed / progress.done * (progress.total - progress.done) / 60
    return ", under a minute left" if minutes < 1 else f", about {round(minutes)} min left"


def describe(progress: Progress, elapsed: float) -> str:
    """Return the line above the progress bar."""
    if progress.waiting:
        return "Waiting for the contract of another visitor"
    place = f"Reading part {progress.part} of {progress.parts}"
    asked = f"question {min(progress.done + 1, progress.total)} of {progress.total}"
    return f"{place}, {asked}{time_left(progress, elapsed)}"


def search(text: str, clauses: list[str], bundle: Bundle, model: GgufModel, limit: int) -> None:
    """Search a contract, show the findings as they come, and keep them for the next redraw."""
    bar, area = st.empty(), st.empty()
    # a click on any widget ends a run, so the button needs no action
    stop = st.empty()
    stop.button("Stop", key="stop")
    questions = {clause: bundle.questions[clause] for clause in clauses}
    started, drawn, shown = time.monotonic(), 0.0, -1
    steps = find_clauses(text, questions, model, bundle.windows, limit, bundle.answers)
    with closing(steps):
        for progress in steps:
            st.session_state["result"] = (text, progress)
            now = time.monotonic()
            found = sum(len(finding.spans) for finding in progress.findings.values())
            if now - drawn < REDRAW_SECONDS and found == shown and not progress.finished:
                continue
            bar.progress(progress.done / progress.total, describe(progress, now - started))
            with area.container():
                show(text, bundle, progress, running=not progress.finished)
            drawn, shown = now, found
    bar.empty()
    stop.empty()


# ============= Findings =============


def show(text: str, bundle: Bundle, progress: Progress, running: bool = False) -> None:
    """Show the marked contract next to the list of clause types."""
    found = sum(bool(finding.spans) for finding in progress.findings.values())
    st.subheader(f"{found} of {len(progress.findings)} clause types found")
    if progress.end < len(text):
        st.info(LONG_CONTRACT.format(share=progress.end / len(text)))
    left, right = st.columns([3, 2])
    with left.container(height=PANEL_HEIGHT):
        st.html(marked_text(text, progress.findings, progress.end))
    with right.container(height=PANEL_HEIGHT):
        st.html(clause_list(text, list(bundle.questions), progress, running))


def main(settings: DemoConfig) -> None:
    """Draw the page."""
    st.set_page_config(page_title="Contract clause finder", layout="wide")
    st.html(STYLE)
    st.title("Contract clause finder")
    source = os.environ.get(BUNDLE_VARIABLE)
    if not source:
        st.error(f"No model is configured. Set {BUNDLE_VARIABLE} to the folder or URL of one.")
        st.stop()
    threads = int(os.environ.get(THREADS_VARIABLE, settings.threads))
    bundle, model, size = load(source, threads)
    st.markdown(INTRODUCTION.format(count=len(bundle.questions)))
    st.warning(NOTICE)
    text, clauses, is_example = choose_contract(bundle)
    # the answers about the examples are saved, so they need no button
    if is_example or st.button("Find clauses", type="primary"):
        if text:
            search(text, clauses, bundle, model, settings.max_parts)
        else:
            st.error("Paste or upload a contract first.")
    elif "result" in st.session_state and st.session_state["result"][0] == text:
        show(text, bundle, st.session_state["result"][1])
    st.caption(
        FOOTER.format(
            name=bundle.name,
            quant_type=bundle.quant_type,
            size=size,
            checksum=bundle.sha256[:12],
            threads=threads,
            dataset=bundle.dataset,
            license=bundle.license,
        )
    )


main(load_demo_config())
