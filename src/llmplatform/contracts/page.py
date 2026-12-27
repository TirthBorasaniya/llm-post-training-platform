"""Show a contract with its clauses marked, and the list of clause types, as HTML."""

from collections.abc import Mapping, Sequence
from html import escape
from itertools import pairwise

from llmplatform.contracts.finder import Finding, Progress
from llmplatform.contracts.source import Span

# ============= Constants =============

EXCERPT_CHARACTERS = 160
# the colors are translucent, so that they work on a light and on a dark page
STYLE = """
<style>
.contract { white-space: pre-wrap; overflow-wrap: anywhere; line-height: 1.55; }
.contract mark { background: rgba(255, 176, 32, 0.32); color: inherit; border-radius: 3px; }
.contract .clause-name {
  background: #b45309; color: #fff; border-radius: 3px; padding: 1px 6px;
  margin-right: 4px; font-size: 0.72rem; font-weight: 600; white-space: nowrap;
  scroll-margin-top: 1rem;
}
.contract .clause-name:target { outline: 3px solid rgba(255, 176, 32, 0.9); }
.contract .unread { opacity: 0.6; }
.stHtml ul.clauses { list-style: none; margin: 0; padding: 0; }
.clauses li {
  padding: 6px 0; margin: 0; border-bottom: 1px solid rgba(128, 128, 128, 0.25);
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 2px 12px;
}
.clauses .state { opacity: 0.75; }
.clauses .excerpt { flex-basis: 100%; font-size: 0.85rem; opacity: 0.85; }
</style>
"""

FOUND = "found"
NOT_FOUND = "not found"
UNCLEAR = "unclear answer"
SEARCHING = "searching"
NOT_CHECKED = "not checked"


# ============= Contract =============


def _anchor(clause: int, passage: int) -> str:
    return f"clause-{clause}-{passage}"


def marked_text(text: str, findings: Mapping[str, Finding], end: int) -> str:
    """
    Return the contract with every found passage marked and named; text after ``end`` was not read.

    Passages of different clause types can overlap. The text is therefore cut at every start and
    end of a passage, and a piece is marked when at least one passage covers it.
    """
    passages: list[tuple[Span, str, str]] = [
        (span, clause, _anchor(number, index))
        for number, (clause, finding) in enumerate(findings.items())
        for index, span in enumerate(finding.spans)
    ]
    cuts = sorted({0, end, len(text), *(edge for span, _, _ in passages for edge in span)})
    pieces = []
    for start, stop in pairwise(cuts):
        for span, clause, anchor in passages:
            if span[0] == start:
                pieces.append(f'<span class="clause-name" id="{anchor}">{escape(clause)}</span>')
        body = escape(text[start:stop])
        names = [clause for span, clause, _ in passages if span[0] <= start and stop <= span[1]]
        if names:
            body = f'<mark title="{escape(", ".join(names))}">{body}</mark>'
        elif start >= end:
            body = f'<span class="unread">{body}</span>'
        pieces.append(body)
    return f'<div class="contract">{"".join(pieces)}</div>'


# ============= Clause types =============


def state_of(finding: Finding | None, finished: bool, running: bool) -> str:
    """
    Return the state of a clause type; ``None`` means that nobody asked for it.

    A clause is only "not found" when the whole search is done. After a stop it is "not checked".
    """
    if finding is not None and finding.spans:
        return FOUND
    if finding is not None and finished:
        return UNCLEAR if finding.unclear else NOT_FOUND
    return SEARCHING if finding is not None and running else NOT_CHECKED


def _excerpt(text: str, span: Span) -> str:
    words = " ".join(text[slice(*span)].split())
    if len(words) > EXCERPT_CHARACTERS:
        words = words[:EXCERPT_CHARACTERS].rsplit(" ", 1)[0] + " ..."
    return words


def clause_list(
    text: str, clauses: Sequence[str], progress: Progress, running: bool = False
) -> str:
    """Return every clause type with its state; found ones come first and link to the text."""
    number_of = {clause: number for number, clause in enumerate(progress.findings)}
    rows: dict[bool, list[str]] = {True: [], False: []}
    for clause in clauses:
        finding = progress.findings.get(clause)
        state, name = state_of(finding, progress.finished, running), escape(clause)
        if finding is None or state != FOUND:
            rows[False].append(f'<li><span>{name}</span><span class="state">{state}</span></li>')
            continue
        count = len(finding.spans)
        links = " ".join(
            f'<a href="#{_anchor(number_of[clause], index)}">{index + 1}</a>'
            for index in range(count)
        )
        rows[True].append(
            f'<li><strong>{name}</strong><span class="state">{FOUND}: {links}</span>'
            f'<span class="excerpt">{escape(_excerpt(text, finding.spans[0]))}</span></li>'
        )
    return f'<ul class="clauses">{"".join(rows[True] + rows[False])}</ul>'
