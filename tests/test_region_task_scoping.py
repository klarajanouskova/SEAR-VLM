"""Static guard: the RegionContrastiveTask dataloader methods have no free names.

Why this exists
---------------
``_region_loaders`` was extracted out of ``build_dataloaders`` to share the collator
construction between the single-node and multi-node (``train_datasets``) paths. The
imports it needs — ``RegionCollator``, ``make_dataloader`` — were *local* to
``build_dataloaders``, and a method does not inherit the caller's local names, so the
extracted method raised ``NameError: name 'RegionCollator' is not defined`` at step 0
of a GPU run, after 3.5 minutes of annotation indexing.

A full ``build_dataloaders`` test would need synthetic region data plus a model, which
is heavy and slow. This class of bug — "moved code into a new function, lost a local
import" — is a pure *scoping* fault, so a static free-variable analysis catches it in
milliseconds with no fixtures: every Load-context name in the method body must resolve
to a parameter, a locally bound name (assignment / import / nested def), a builtin, or
a module-level attribute. Anything left over is a name that will ``NameError`` the
first time that line runs.
"""
from __future__ import annotations

import ast
import builtins
import inspect
import textwrap

import pytest

from finetune.tasks import region_contrastive as rc


def _unresolved_free_names(func) -> list[str]:
    """Names used (Load) in ``func`` that resolve to nothing in scope."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    used: set[str] = set()
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            (used if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.alias):
            bound.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
    module_level = set(dir(rc))
    ok = bound | set(dir(builtins)) | module_level | {"cls", "self"}
    return sorted(n for n in used - ok)


@pytest.mark.parametrize(
    "method",
    [
        rc.RegionContrastiveTask.build_dataloaders,
        rc.RegionContrastiveTask._region_loaders,
    ],
    ids=["build_dataloaders", "_region_loaders"],
)
def test_dataloader_method_has_no_free_names(method):
    unresolved = _unresolved_free_names(method)
    assert not unresolved, (
        f"{method.__qualname__} references unresolved name(s) {unresolved} — "
        "likely a local import that did not move with an extracted method "
        "(an earlier RegionCollator NameError)."
    )
