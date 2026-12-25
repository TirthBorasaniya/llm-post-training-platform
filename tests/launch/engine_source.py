"""Read functions and flag declarations from the pinned engine sources without importing them."""

import ast
import logging
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

# ============= Functions =============


def load_functions(path: Path, *names: str) -> dict[str, Any]:
    """
    Execute the named top-level functions of a source file and return them.

    Only the functions are compiled, so the file's own imports are not needed. ``math``, ``np``,
    and a logger are provided because the length samplers use them.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    missing = set(names) - {node.name for node in body}
    if missing:
        raise LookupError(f"{path} does not define {sorted(missing)}")
    for node in body:
        node.decorator_list = []
        node.returns = None
        for argument in [*node.args.args, *node.args.kwonlyargs]:
            argument.annotation = None
    scope: dict[str, Any] = {"math": math, "np": np, "logger": logging.getLogger("engine")}
    module = ast.Module(body=[*body], type_ignores=[])
    exec(compile(module, str(path), "exec"), scope)
    return {name: scope[name] for name in names}


# ============= Flags =============


def declared_flags(paths: Iterable[Path]) -> set[str]:
    """
    Return every command-line flag declared in the given files.

    Flags are string literals passed to ``add_argument`` and annotated class fields, from which
    both engines derive ``--kebab-case`` options.
    """
    flags: set[str] = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
                flags.update(
                    argument.value
                    for argument in node.args
                    if isinstance(argument, ast.Constant)
                    and isinstance(argument.value, str)
                    and argument.value.startswith("--")
                )
            elif isinstance(node, ast.ClassDef):
                flags.update(
                    "--" + item.target.id.replace("_", "-")
                    for item in node.body
                    if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                )
    return flags


def used_flags(command: list[str]) -> set[str]:
    """Return the long options of a command line."""
    return {argument.split("=", 1)[0] for argument in command if argument.startswith("--")}
