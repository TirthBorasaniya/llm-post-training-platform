"""Draw, write, and verify the train, validation, and test split of CUAD."""

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from llmplatform.common.hashing import sha256_text
from llmplatform.common.io import atomic_write_text, read_json
from llmplatform.contracts.config import ContractsConfig, ContractType
from llmplatform.contracts.source import Contract, Corpus
from llmplatform.data.dedup import MinHasher, shingle_hashes

# ============= Constants =============

SplitName = Literal["train", "validation", "test", "excluded"]
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "validation", "test", "excluded")
OTHER_TYPE = "other"
NUM_PERMUTATIONS = 128
SHINGLE_WORDS = 5
# titles read COMPANY_filing date_..., COMPANY-EX-10.1-..., or COMPANY_EX-10.1_...
COMPANY_END = re.compile(r"_\d|-EX|_EX")


# ============= Models =============


@dataclass(frozen=True)
class SplitRow:
    """Assignment of one contract."""

    title: str
    sha256: str
    split: SplitName
    group: int
    type: str


@dataclass(frozen=True)
class Split:
    """The committed split file."""

    source_sha256: str
    rows: tuple[SplitRow, ...]

    def titles(self, name: SplitName) -> list[str]:
        """Return the titles of one split in file order."""
        return [row.title for row in self.rows if row.split == name]

    def by_title(self) -> dict[str, SplitRow]:
        """Return rows keyed by contract title."""
        return {row.title: row for row in self.rows}


# ============= Grouping =============


def company_key(title: str) -> str:
    """Return a comparable form of the company name that starts a CUAD title."""
    return re.sub(r"[^a-z0-9]", "", COMPANY_END.split(title)[0].lower())


def contract_type(title: str, types: list[ContractType]) -> str:
    """Return the reporting group of a contract from the agreement name that ends its title."""
    name = re.split(r"[_-]", re.sub(r"[\s_-]*\d*$", "", title))[-1]
    for text in (name, title):
        for item in types:
            if re.search(item.pattern, text, flags=re.IGNORECASE):
                return item.name
    return OTHER_TYPE


def group_contracts(contracts: list[Contract], near_duplicate: float, seed: int) -> list[int]:
    """
    Return a group number per contract; contracts of one company and near-copies share it.

    Groups are the connected components of both relations, numbered in order of appearance.
    """
    parent = list(range(len(contracts)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_of: dict[str, int] = {}
    for index, contract in enumerate(contracts):
        parent[find(index)] = find(first_of.setdefault(company_key(contract.title), index))
    hasher = MinHasher(NUM_PERMUTATIONS, seed)
    signatures = np.stack(
        [hasher.signature(shingle_hashes(item.text, SHINGLE_WORDS)) for item in contracts]
    )
    for index in range(len(contracts)):
        similarity = (signatures[index + 1 :] == signatures[index]).mean(axis=1)
        for other in np.flatnonzero(similarity >= near_duplicate):
            parent[find(index + 1 + int(other))] = find(index)
    numbers: dict[int, int] = {}
    return [numbers.setdefault(find(index), len(numbers)) for index in range(len(contracts))]


# ============= Drawing =============


def draw_split(corpus: Corpus, config: ContractsConfig) -> Split:
    """
    Assign every contract to a split.

    The official test set is kept. Other contracts in a group with a test contract are excluded.
    Whole groups are then moved to validation in a seeded order until it has the configured size.
    """
    settings = config.split
    groups = group_contracts(corpus.contracts, settings.near_duplicate, settings.seed)
    titles = [contract.title for contract in corpus.contracts]
    test_groups = {
        g for g, title in zip(groups, titles, strict=True) if title in corpus.official_test
    }
    sizes = Counter(g for g in groups if g not in test_groups)
    order = sorted(sizes)
    random.Random(settings.seed).shuffle(order)
    validation: set[int] = set()
    room = settings.validation_contracts
    for group in order:
        if sizes[group] <= room:
            validation.add(group)
            room -= sizes[group]
    if room:
        raise ValueError(f"validation is {room} contracts short")

    def name_of(title: str, group: int) -> SplitName:
        if title in corpus.official_test:
            return "test"
        if group in test_groups:
            return "excluded"
        return "validation" if group in validation else "train"

    rows = [
        SplitRow(
            contract.title,
            sha256_text(contract.text),
            name_of(contract.title, group),
            group,
            contract_type(contract.title, config.contract_types),
        )
        for contract, group in zip(corpus.contracts, groups, strict=True)
    ]
    return Split(config.source.sha256, tuple(sorted(rows, key=lambda row: row.title)))


# ============= File =============


def split_document(split: Split, config: ContractsConfig) -> dict[str, Any]:
    """Return the header of the split file: provenance, method, and counts."""
    counts = Counter(row.split for row in split.rows)
    return {
        "dataset": config.source.dataset,
        "license": config.source.license,
        "source_url": config.source.url,
        "source_sha256": split.source_sha256,
        "seed": config.split.seed,
        "method": (
            "Test is the official CUAD test set. Contracts are grouped by company and by estimated "
            f"Jaccard similarity of at least {config.split.near_duplicate} on 5-word shingles. "
            "Other contracts in a group with a test contract are excluded. Validation is drawn by "
            "group."
        ),
        "counts": {name: counts[name] for name in SPLIT_NAMES},
    }


def write_split(path: Path, split: Split, config: ContractsConfig) -> Path:
    """Write the split with one contract per line, so that changes are readable in a diff."""
    header = json.dumps(split_document(split, config), indent=2)[:-2]
    rows = ",\n".join(
        "    " + json.dumps(row.__dict__, ensure_ascii=False, sort_keys=True) for row in split.rows
    )
    return atomic_write_text(path, f'{header},\n  "contracts": [\n{rows}\n  ]\n}}\n')


def read_split(path: Path) -> Split:
    """Read a split file."""
    data = read_json(path)
    return Split(data["source_sha256"], tuple(SplitRow(**row) for row in data["contracts"]))


def contracts_in(corpus: Corpus, split: Split, name: SplitName) -> list[Contract]:
    """
    Return the contracts of a split, after checking every text against its checksum.

    Raises ``ValueError`` when the split file and the corpus differ.
    """
    rows = split.by_title()
    if rows.keys() != {contract.title for contract in corpus.contracts}:
        raise ValueError("the split file lists other contracts than the corpus")
    selected = []
    for contract in corpus.contracts:
        row = rows[contract.title]
        if row.sha256 != sha256_text(contract.text):
            raise ValueError(f"contract text differs from the split file: {contract.title}")
        if row.split == name:
            selected.append(contract)
    return selected
