"""Rebuild the JSON schemas in k8s/schemas from the upstream files pinned in sources.yaml.

The chart is validated against committed schemas, so the check needs no network. Descriptions are
removed because they do not affect validation and make up most of the size.
"""

import argparse
import hashlib
import json
import sys
from typing import Any

import httpx

from llmplatform.common.config import load_yaml
from llmplatform.common.io import atomic_write_text
from llmplatform.common.paths import repo_root

SCHEMA_DIR = "k8s/schemas"
TIMEOUT_SECONDS = 60.0


def without_descriptions(node: Any) -> Any:
    """Drop description texts. A property that is named ``description`` is a dict and stays."""
    if isinstance(node, dict):
        return {
            key: without_descriptions(value)
            for key, value in node.items()
            if not (key == "description" and isinstance(value, str))
        }
    if isinstance(node, list):
        return [without_descriptions(item) for item in node]
    return node


def main() -> int:
    """Download, verify, reduce, and write every pinned schema."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    folder = repo_root() / SCHEMA_DIR
    with httpx.Client(timeout=TIMEOUT_SECONDS) as client:
        for source in load_yaml(folder / "sources.yaml")["sources"]:
            for name, expected in source["files"].items():
                response = client.get(f"{source['url']}/{source['commit']}/{name}")
                response.raise_for_status()
                actual = hashlib.sha256(response.content).hexdigest()
                if actual != expected:
                    raise SystemExit(f"{name} has SHA-256 {actual}, sources.yaml has {expected}")
                text = json.dumps(without_descriptions(response.json()), sort_keys=True)
                atomic_write_text(folder / source["folder"] / name, text + "\n")
                print(f"{name}: {len(text)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
