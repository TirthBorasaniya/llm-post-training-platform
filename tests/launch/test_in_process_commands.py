"""Commands and recipes built inside a running job match the pinned packages."""

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

from llmplatform.disagg.config import load_disagg
from llmplatform.disagg.launch import SETUPS, Ports, router_command, server_specs
from llmplatform.quantize.config import load_quantize
from llmplatform.serve.engines import build_command
from tests.launch.engine_source import declared_flags, used_flags

pytestmark = pytest.mark.unit


def router_flags(path: Path) -> set[str]:
    """Return the router's flags; it declares most of them as ``f"--{prefix}name"``."""
    flags = declared_flags([path])
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.JoinedStr) and isinstance(node.values[0], ast.Constant):
            parts = [item.value for item in node.values if isinstance(item, ast.Constant)]
            if str(parts[0]) == "--" and len(parts) == 2:
                flags.add("".join(str(part) for part in parts))
    return flags


@pytest.mark.parametrize("setup", SETUPS)
def test_split_serving_commands_use_declared_flags(
    setup: str, engine_source: Callable[[str], Path]
) -> None:
    config, ports = load_disagg(), Ports(20000, 20001, 20002, 20003)
    server = engine_source("sglang") / "srt"
    declared = declared_flags([server / "server_args.py", *(server / "arg_groups").rglob("*.py")])
    for spec in server_specs(setup, config, "/model", ports):
        assert used_flags(build_command(spec)) <= declared
    router = router_flags(engine_source("sglang-router") / "router_args.py")
    assert used_flags(router_command(setup, config, ports)) <= router


def class_fields(path: Path, name: str) -> set[str]:
    """Return the annotated fields of a class."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            }
    raise LookupError(f"{path} does not define {name}")


def test_awq_recipe_fields_exist(root: Path, engine_source: Callable[[str], Path]) -> None:
    base = engine_source("llmcompressor")
    declared = {
        "AWQModifier": class_fields(base / "modifiers/transform/awq/base.py", "AWQModifier"),
        "QuantizationModifier": class_fields(
            base / "modifiers/quantization/quantization/mixin.py", "QuantizationMixin"
        ),
    }
    parameters = next(
        node.args
        for node in ast.parse((base / "entrypoints/oneshot.py").read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "oneshot"
    )
    declared["oneshot"] = {item.arg for item in [*parameters.args, *parameters.kwonlyargs]}
    tree = ast.parse((root / "src/llmplatform/quantize/awq.py").read_text())
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in declared:
            name = node.func.id  # type: ignore[attr-defined]
            called.add(name)
            assert {item.arg for item in node.keywords} <= declared[name], name
    assert called == set(declared)
    assert load_quantize().gpu.awq.scheme.startswith("W4A16")
