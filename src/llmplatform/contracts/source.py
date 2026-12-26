"""Download and read CUAD: contracts, clause questions, and marked spans."""

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from llmplatform.common.hashing import sha256_bytes, sha256_file
from llmplatform.common.loopback import http_client
from llmplatform.contracts.config import SourceSection

# ============= Constants =============

DOWNLOAD_TIMEOUT_SECONDS = 120.0
ARCHIVE_NAME = "data.zip"

# half-open character range
Span = tuple[int, int]


# ============= Models =============


@dataclass(frozen=True)
class Contract:
    """One contract with the marked spans of every clause; an empty tuple means absent."""

    title: str
    text: str
    clauses: dict[str, tuple[Span, ...]]


@dataclass(frozen=True)
class Corpus:
    """Every contract, the question text per clause, and the titles of the official test set."""

    contracts: list[Contract]
    questions: dict[str, str]
    official_test: frozenset[str]


# ============= Reading =============


def fetch(source: SourceSection, folder: Path, client: httpx.Client | None = None) -> Path:
    """Return the verified archive in ``folder``, downloading it when it is not there."""
    path = folder / ARCHIVE_NAME
    if not path.is_file():
        http = client or http_client(timeout=DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True)
        response = http.get(source.url)
        response.raise_for_status()
        if sha256_bytes(response.content) != source.sha256:
            raise ValueError(f"checksum mismatch for {source.url}")
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(response.content)
    elif sha256_file(path) != source.sha256:
        raise ValueError(f"{path} does not match the pinned checksum")
    return path


def parse_contracts(data: list[dict[str, Any]]) -> tuple[list[Contract], dict[str, str]]:
    """
    Convert SQuAD-style records into contracts and the question text of each clause.

    Raises ``ValueError`` when a span does not match the contract text at its offset, or when the
    contracts do not all carry the same questions.
    """
    contracts = []
    questions: dict[str, str] = {}
    for record in data:
        (paragraph,) = record["paragraphs"]
        text = paragraph["context"]
        clauses: dict[str, tuple[Span, ...]] = {}
        for item in paragraph["qas"]:
            clause = item["id"].rsplit("__", 1)[-1]
            spans = []
            for answer in item["answers"]:
                start = answer["answer_start"]
                end = start + len(answer["text"])
                if text[start:end] != answer["text"]:
                    raise ValueError(f"span does not match the text: {item['id']}")
                spans.append((start, end))
            clauses[clause] = tuple(sorted(set(spans)))
            questions.setdefault(clause, item["question"])
        contracts.append(Contract(record["title"], text, clauses))
    if any(contract.clauses.keys() != questions.keys() for contract in contracts):
        raise ValueError("contracts do not all have the same clauses")
    return contracts, questions


def read_corpus(source: SourceSection, archive: Path) -> Corpus:
    """Read the contracts and the official test titles from the archive, without unpacking it."""
    with zipfile.ZipFile(io.BytesIO(archive.read_bytes())) as bundle:
        everything = json.loads(bundle.read(source.contracts_file))["data"]
        test = json.loads(bundle.read(source.test_file))["data"]
    contracts, questions = parse_contracts(everything)
    return Corpus(contracts, questions, frozenset(record["title"] for record in test))
