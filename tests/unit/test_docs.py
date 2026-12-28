"""Documentation, Makefile, workflow, and job consistency checks."""

import re
from pathlib import Path

import pytest
import yaml

from llmplatform.common.compute import load_compute
from llmplatform.common.render import BLOCKS, HEADLINE, SCANNED_FILES, process, render_text

pytestmark = pytest.mark.unit

README_SECTIONS = [
    "## Headline results",
    "## Architecture",
    "## Quickstart",
    "## How it works",
    "## Evaluation",
    "## Design decisions",
    "## Limitations",
    "## Repository layout",
]
GENERATED_PATHS = {
    "configs/compute.local.yaml",
    "eval/judge_prompts.jsonl",
    "eval/agent_traces/traces.jsonl",
}
DOC_FILES = ["README.md", "DECISIONS.md", "SECURITY.md"]


def doc_paths(root: Path) -> list[Path]:
    return [root / name for name in DOC_FILES] + sorted((root / "docs").glob("*.md"))


def makefile_targets(root: Path) -> set[str]:
    text = (root / "Makefile").read_text()
    return set(re.findall(r"^([a-zA-Z0-9_-]+):", text, flags=re.MULTILINE))


# ============= README =============


def test_readme_follows_the_template(root: Path) -> None:
    text = (root / "README.md").read_text()
    positions = [text.index(section) for section in README_SECTIONS]
    assert positions == sorted(positions)
    assert text.index("# LLM Post-Training") == 0
    assert "```mermaid" in text and "make setup" in text
    platform = (root / "docs/platform.md").read_text()
    assert "```mermaid" in platform and "make up" in platform and "make demo" in platform


def test_every_experiment_has_one_block(root: Path) -> None:
    """The README holds the results of contract extraction, and other pages those of the rest."""
    texts = {name: (root / name).read_text() for name in SCANNED_FILES}
    for name in [HEADLINE, *BLOCKS]:
        in_readme = name == HEADLINE or name.startswith("contracts_")
        page = "README.md" if in_readme else "docs/platform.md"
        pages = {"docs/DATA.md" if name == "data_manifest" else page}
        if name == "contracts_demo_quality":
            # the card is uploaded with the model and has to say how good it is
            pages.add("demo/model_card.md")
        for marker in ("start", "end"):
            block = f"<!-- results:{name}:{marker} -->"
            assert {file: text.count(block) for file, text in texts.items()} == {
                file: int(file in pages) for file in texts
            }, name


def test_blocks_show_exactly_the_results_files(root: Path) -> None:
    assert process(root, root / "results", o_check=True) == []


def test_blocks_are_empty_without_results(root: Path, tmp_path: Path) -> None:
    for name in SCANNED_FILES:
        target = tmp_path / name
        target.parent.mkdir(exist_ok=True)
        target.write_text(render_text((root / name).read_text(), tmp_path / "results"))
        assert ":start -->\n<!-- results:" in target.read_text()
    assert process(tmp_path, tmp_path / "results", o_check=True) == []


def test_readme_contains_no_status_text_or_roadmap(root: Path) -> None:
    text = (root / "README.md").read_text().lower()
    for phrase in ("todo", "coming soon", "roadmap", "work in progress", "tbd", "placeholder"):
        assert phrase not in text, phrase


# ============= References =============


def test_make_targets_named_in_docs_exist(root: Path) -> None:
    targets = makefile_targets(root)
    missing = []
    for path in doc_paths(root):
        for target in re.findall(r"`make ([a-z0-9-]+)", path.read_text()):
            if target not in targets:
                missing.append(f"{path.name}: make {target}")
    assert missing == []


def test_paths_named_in_docs_exist(root: Path) -> None:
    pattern = re.compile(
        r"`((?:configs|scripts|jobs|src|docs|charts|k8s|k6|demo|space|envs|slurm|local|docker|eval|tests)"
        r"/[A-Za-z0-9_./-]+)`"
    )
    missing = []
    for path in doc_paths(root):
        for match in pattern.findall(path.read_text()):
            candidate = match.rstrip("/.")
            if "*" in candidate or candidate in GENERATED_PATHS:
                continue
            if not (root / candidate).exists():
                missing.append(f"{path.name}: {candidate}")
    assert missing == []


def test_jobs_used_by_make_are_defined(root: Path) -> None:
    compute = load_compute(root / "configs/compute.yaml")
    text = (root / "Makefile").read_text()
    for job in set(re.findall(r"\$\(RUN\) ([a-z0-9_]+)", text)):
        assert (root / "jobs" / f"{job}.sh").is_file(), job
        assert job in compute.jobs, job


def test_every_job_body_has_a_compute_entry(root: Path) -> None:
    compute = load_compute(root / "configs/compute.yaml")
    helpers = {"common", "lib"}
    for path in (root / "jobs").glob("*.sh"):
        if path.stem not in helpers:
            assert path.stem in compute.jobs, path.stem


def test_job_scripts_are_executable_and_source_common(root: Path) -> None:
    for path in (root / "jobs").glob("*.sh"):
        if path.stem in {"common", "lib"}:
            continue
        assert path.stat().st_mode & 0o111, path.name
        assert "common.sh" in path.read_text(), path.name


# ============= Workflows =============


def test_workflows_run_on_every_change(root: Path) -> None:
    for path in sorted((root / ".github/workflows").glob("*.yml")):
        data = yaml.safe_load(path.read_text())
        triggers = data.get(True, data.get("on"))
        assert set(triggers) >= {"push", "pull_request"}, path.name
        # work on a branch is tested without a pull request
        assert triggers["push"] == {"branches": ["**"]}, path.name


def test_ci_requires_every_launch_check(root: Path) -> None:
    """A missing engine source or harness must fail the launch job, not skip its tests."""
    jobs = yaml.safe_load((root / ".github/workflows/ci.yml").read_text())["jobs"]
    assert jobs["launch"]["env"]["LAUNCH_CHECKS_REQUIRED"] == "1"
    commands = "\n".join(step.get("run", "") for step in jobs["launch"]["steps"])
    assert "scripts/fetch_engine_sources.py" in commands and "tests/launch" in commands


def test_workflows_pin_actions_by_commit(root: Path) -> None:
    for path in sorted((root / ".github/workflows").glob("*.yml")):
        for line in path.read_text().splitlines():
            if "uses:" in line:
                assert re.search(r"@[0-9a-f]{40}", line), f"{path.name}: {line.strip()}"
