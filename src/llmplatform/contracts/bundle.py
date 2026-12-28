"""What the clause finder runs on: a quantized model file and a description with saved answers."""

import hashlib
import logging
import os
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, field_validator

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import atomic_write_text, read_json
from llmplatform.common.loopback import http_client
from llmplatform.common.paths import repo_root
from llmplatform.contracts.confidence import AbstainRule
from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.finder import (
    ClauseModel,
    Progress,
    Reply,
    Stop,
    find_clauses,
    never,
    prompt_key,
)
from llmplatform.contracts.source import Contract, Corpus, Span
from llmplatform.contracts.split import Split, contracts_in
from llmplatform.quantize.gguf import convert_command, quantize_with_library
from llmplatform.train.merge import MERGED_MARKER

logger = logging.getLogger(__name__)

# ============= Constants =============

CONFIG_RELPATH = "configs/contracts/demo.yaml"
BUNDLE_FILE = "bundle.json"
FLOAT_TYPE = "f16"
DOWNLOAD_TIMEOUT_SECONDS = 60.0


# ============= Config =============


class ExampleSection(BaseModel):
    """A validation contract that the page offers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    label: str


class DemoConfig(ConfigModel):
    """Contents of ``configs/contracts/demo.yaml``."""

    quant_type: str
    context_tokens: int
    threads: int
    max_parts: int
    max_minutes: float
    common_share: float
    examples: list[ExampleSection]
    sample: str

    def sample_text(self) -> str:
        """Return the short contract that a visitor can try."""
        return (repo_root() / self.sample).read_text(encoding="utf-8").strip()


def load_demo_config(path: str | Path | None = None) -> DemoConfig:
    """Load the settings of the clause finder."""
    return load_config(path or repo_root() / CONFIG_RELPATH, DemoConfig)


# ============= Bundle =============


class ExampleText(BaseModel):
    """The text of an example contract."""

    label: str
    title: str
    text: str


class Example(ExampleText):
    """An example contract with its finished search, which a page can show without the model."""

    result: Progress


class Bundle(BaseModel):
    """
    Description of the model file next to it, with everything the page needs from CUAD.

    ``answers`` holds the model's answers about the examples by ``prompt_key``, for another build
    with the same model. A key covers the whole prompt, so an answer is not used after a change of
    the prompt or of the windows. ``sample_tokens`` holds the length of the answers about the short
    sample, from which the page knows how long a search of it takes. ``abstain`` is the
    ``AbstainRule`` of the model file, or ``None`` before its threshold was fitted.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    file: str
    sha256: str
    quant_type: str
    dataset: str
    license: str
    windows: WindowSection
    context_tokens: int
    max_answer_tokens: int
    questions: dict[str, str]
    common: list[str]
    examples: list[Example]
    answers: dict[str, Reply]
    sample_tokens: dict[str, int]
    abstain: dict[str, Any] | None = None

    def sample_length(self, clauses: Iterable[str]) -> int:
        """Return how many tokens the model writes about the short sample."""
        return sum(self.sample_tokens[clause] for clause in clauses)

    @property
    def rule(self) -> AbstainRule | None:
        """Return the rule that drops unsure quotes, if the model file has one."""
        return None if self.abstain is None else AbstainRule.from_dict(self.abstain)

    @field_validator("abstain")
    @classmethod
    def _usable_rule(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            AbstainRule.from_dict(value)
        return value

    @field_validator("file")
    @classmethod
    def _bare_name(cls, value: str) -> str:
        if Path(value).name != value:
            raise ValueError("the model file has to be next to the description")
        return value


def _is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def _client() -> httpx.Client:
    return http_client(follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS)


def read_bundle(source: str) -> Bundle:
    """Return the description from a folder or from a URL of one, without the model file."""
    if not _is_url(source):
        file = Path(source).expanduser() / BUNDLE_FILE
        return Bundle.model_validate_json(file.read_text(encoding="utf-8"))
    with _client() as client:
        response = client.get(f"{source.rstrip('/')}/{BUNDLE_FILE}")
        response.raise_for_status()
    return Bundle.model_validate_json(response.content)


def fetch_model(source: str, bundle: Bundle, cache: Path) -> Path:
    """Return the verified model file; one from a URL is downloaded to ``cache`` once."""
    if not _is_url(source):
        path = Path(source).expanduser() / bundle.file
        if sha256_file(path) != bundle.sha256:
            raise ValueError(f"{path} does not match its checksum")
        return path
    path = cache / f"{bundle.sha256}.gguf"
    if not path.is_file():
        with _client() as client:
            download(client, f"{source.rstrip('/')}/{bundle.file}", path, bundle.sha256)
    return path


def open_bundle(source: str, cache: Path) -> tuple[Bundle, Path]:
    """Return the description and the verified model file."""
    bundle = read_bundle(source)
    return bundle, fetch_model(source, bundle, cache)


def download(client: httpx.Client, url: str, path: Path, checksum: str) -> None:
    """Download a file; it gets its name only when it is complete and matches its checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial, digest = path.with_name(f"{path.name}.partial"), hashlib.sha256()
    with client.stream("GET", url) as response, open(partial, "wb") as handle:
        response.raise_for_status()
        for chunk in response.iter_bytes(1 << 20):
            digest.update(chunk)
            handle.write(chunk)
    if digest.hexdigest() != checksum:
        raise ValueError(f"{url} does not match its checksum")
    os.replace(partial, path)


# ============= Building =============


def quantize_checkpoint(
    checkpoint: Path, name: str, output: Path, quant_type: str, llama_cpp_dir: Path
) -> Path:
    """Convert a merged model to GGUF and quantize it; the larger float file is not kept."""
    if not (checkpoint / MERGED_MARKER).is_file():
        raise FileNotFoundError(f"{checkpoint} is missing or incomplete; merge the model first")
    output.mkdir(parents=True, exist_ok=True)
    whole, quantized = output / f"{name}-{FLOAT_TYPE}.gguf", output / f"{name}-{quant_type}.gguf"
    try:
        subprocess.run(convert_command(llama_cpp_dir, checkpoint, whole, FLOAT_TYPE), check=True)
        quantize_with_library(whole, quantized, quant_type)
    finally:
        whole.unlink(missing_ok=True)
    return quantized


def earlier_build(folder: Path) -> tuple[Path, dict[str, Reply]]:
    """
    Return the model file and the saved answers of a build, for another one with the same model.

    The description is read as it is, because one of an earlier version can lack a field and holds
    answers without their token statistics.
    """
    found = read_json(folder / BUNDLE_FILE)
    path = folder / found["file"]
    if sha256_file(path) != found["sha256"]:
        raise ValueError(f"{path} does not match its checksum")
    return path, {
        key: {"answer": answer} if isinstance(answer, str) else answer
        for key, answer in found["answers"].items()
    }


def pick_examples(
    corpus: Corpus, split: Split, wanted: Sequence[ExampleSection]
) -> list[ExampleText]:
    """Return the texts of the examples; only validation contracts are allowed."""
    texts = {
        contract.title: contract.text for contract in contracts_in(corpus, split, "validation")
    }
    missing = [item.title for item in wanted if item.title not in texts]
    if missing:
        raise ValueError(f"not a validation contract: {', '.join(missing)}")
    return [
        ExampleText(label=item.label, title=item.title, text=texts[item.title]) for item in wanted
    ]


def common_clauses(train: Sequence[Contract], share: float) -> list[str]:
    """Return the clause types that at least ``share`` of the contracts have, most common first."""
    count = {clause: 0 for clause in train[0].clauses}
    for contract in train:
        for clause, spans in contract.clauses.items():
            count[clause] += bool(spans)
    return sorted(
        (clause for clause in count if count[clause] >= share * len(train)),
        key=lambda clause: (-count[clause], clause),
    )


class RecordingModel:
    """
    Gives known answers, asks another model for the rest, and keeps those that were used.

    A known answer without token statistics gets them from the model and stays as it is.
    """

    def __init__(self, model: ClauseModel, known: Mapping[str, Reply]) -> None:
        self.model, self.known, self.turns = model, known, model.turns
        self.answers: dict[str, Reply] = {}

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token."""
        return self.model.offsets(text)

    def answer(self, prompt: str, stop: Stop = never) -> Reply:
        """Return and keep the answer to one user message."""
        key = prompt_key(prompt)
        reply = self.known.get(key)
        if reply is None:
            reply = self.model.answer(prompt, stop)
        elif "first" not in reply:
            reply = self.model.rate(prompt, reply["answer"])
        self.answers[key] = reply
        return reply

    def rate(self, prompt: str, answer: str) -> Reply:
        """Return an answer that is already known, with its token statistics."""
        return self.model.rate(prompt, answer)


def answer_examples(
    examples: Sequence[ExampleText],
    questions: Mapping[str, str],
    model: ClauseModel,
    windows: WindowSection,
    max_parts: int,
    known: Mapping[str, Reply] | None = None,
    rule: AbstainRule | None = None,
) -> tuple[list[Example], dict[str, Reply]]:
    """Return the examples with their finished searches, and the answers behind them."""
    recorder, finished = RecordingModel(model, known or {}), []
    for example in examples:
        states = find_clauses(example.text, questions, recorder, windows, max_parts, rule=rule)
        *_, last = states
        found = sum(bool(finding.spans) for finding in last.findings.values())
        logger.info("example answered", extra={"example": example.label, "clauses_found": found})
        finished.append(Example(**example.model_dump(), result=last))
    return finished, recorder.answers


def write_bundle(folder: Path, bundle: Bundle) -> Path:
    """Write the description next to the model file."""
    return atomic_write_text(folder / BUNDLE_FILE, bundle.model_dump_json(indent=1) + "\n")
