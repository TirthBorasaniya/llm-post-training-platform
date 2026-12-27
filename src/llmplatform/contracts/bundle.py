"""What the clause finder runs on: a quantized model file and a description with saved answers."""

import hashlib
import logging
import os
import subprocess
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, field_validator

from llmplatform.common.config import ConfigModel, load_config
from llmplatform.common.hashing import sha256_file
from llmplatform.common.io import atomic_write_text
from llmplatform.common.loopback import http_client
from llmplatform.common.paths import repo_root
from llmplatform.contracts.config import WindowSection
from llmplatform.contracts.finder import ClauseModel, find_clauses, prompt_key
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
    common_share: float
    examples: list[ExampleSection]


def load_demo_config(path: str | Path | None = None) -> DemoConfig:
    """Load the settings of the clause finder."""
    return load_config(path or repo_root() / CONFIG_RELPATH, DemoConfig)


# ============= Bundle =============


class Example(BaseModel):
    """The text of an example contract."""

    label: str
    title: str
    text: str


class Bundle(BaseModel):
    """
    Description of the model file next to it, with everything the page needs from CUAD.

    ``answers`` holds the model's answers about the examples by ``prompt_key``. A key covers the
    whole prompt, so an answer is not used after a change of the prompt or of the windows.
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
    answers: dict[str, str]

    @field_validator("file")
    @classmethod
    def _bare_name(cls, value: str) -> str:
        if Path(value).name != value:
            raise ValueError("the model file has to be next to the description")
        return value


def open_bundle(source: str, cache: Path) -> tuple[Bundle, Path]:
    """
    Return the description and the verified model file from a folder or from a URL of one.

    A model file from a URL is downloaded to ``cache`` once.
    """
    if not source.startswith(("http://", "https://")):
        folder = Path(source).expanduser()
        bundle = Bundle.model_validate_json((folder / BUNDLE_FILE).read_text(encoding="utf-8"))
        path = folder / bundle.file
        if sha256_file(path) != bundle.sha256:
            raise ValueError(f"{path} does not match its checksum")
        return bundle, path
    with http_client(follow_redirects=True, timeout=DOWNLOAD_TIMEOUT_SECONDS) as client:
        response = client.get(f"{source.rstrip('/')}/{BUNDLE_FILE}")
        response.raise_for_status()
        bundle = Bundle.model_validate_json(response.content)
        path = cache / f"{bundle.sha256}.gguf"
        if not path.is_file():
            download(client, f"{source.rstrip('/')}/{bundle.file}", path, bundle.sha256)
    return bundle, path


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


def pick_examples(corpus: Corpus, split: Split, wanted: Sequence[ExampleSection]) -> list[Example]:
    """Return the texts of the examples; only validation contracts are allowed."""
    texts = {
        contract.title: contract.text for contract in contracts_in(corpus, split, "validation")
    }
    missing = [item.title for item in wanted if item.title not in texts]
    if missing:
        raise ValueError(f"not a validation contract: {', '.join(missing)}")
    return [Example(label=item.label, title=item.title, text=texts[item.title]) for item in wanted]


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
    """Asks another model and keeps its answers by ``prompt_key``."""

    def __init__(self, model: ClauseModel) -> None:
        self.model = model
        self.lock: threading.Lock = model.lock
        self.answers: dict[str, str] = {}

    def offsets(self, text: str) -> list[Span]:
        """Return the character range of every token."""
        return self.model.offsets(text)

    def answer(self, prompt: str) -> str:
        """Return and keep the answer to one user message."""
        reply = self.answers[prompt_key(prompt)] = self.model.answer(prompt)
        return reply


def answer_examples(
    examples: Sequence[Example],
    questions: Mapping[str, str],
    model: ClauseModel,
    windows: WindowSection,
    max_parts: int,
) -> dict[str, str]:
    """Return the answers to every question about the examples."""
    recorder = RecordingModel(model)
    for example in examples:
        *_, last = find_clauses(example.text, questions, recorder, windows, max_parts)
        found = sum(bool(finding.spans) for finding in last.findings.values())
        logger.info("example answered", extra={"example": example.label, "clauses_found": found})
    return recorder.answers


def write_bundle(folder: Path, bundle: Bundle) -> Path:
    """Write the description next to the model file."""
    return atomic_write_text(folder / BUNDLE_FILE, bundle.model_dump_json(indent=1) + "\n")
