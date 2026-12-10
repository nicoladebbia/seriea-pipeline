"""A name a function imports is not read above the import.

2026-12-05: `run_full_pipeline.run_pipeline` did `import json` inside one
branch, 200 lines below `wrapper = json.load(f)`. An import anywhere in a
function makes the name local to ALL of it, so the read above raised
`UnboundLocalError` on every full run, inside `except Exception:`, and the
branch built for "the file could not be read" answered instead: the header the
engine had just written on predictions.json (model version, what stands behind
each 1X2, the weights) was replaced by a bare `{"predictions": [...]}`. An
earlier fix had patched the symptom (a missing `generated_at`) and blamed "a
bare wrapper that self-perpetuates". Ruff does not flag it: the module imports
`json` too, so the name always resolves to something on paper.

So this reads every module: a name bound in a function ONLY by import
statements must not be read on a line above the first of them.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("scripts", "features", "ml", "web", "scraper", "config", "parser", "storage", "models", "pipeline", "tests")
FUNC = (ast.FunctionDef, ast.AsyncFunctionDef)
SCOPE = (*FUNC, ast.Lambda, ast.ClassDef)


def _own_nodes(function: ast.AST):
    """The nodes of a function's own scope: nested functions, lambdas and
    classes have a scope of their own and are not walked into."""
    stack = list(ast.iter_child_nodes(function))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, SCOPE):
            stack.extend(ast.iter_child_nodes(node))


def read_above_their_import(src: str) -> list[tuple[int, str, str, int]]:
    """[(line, function, name, line of the import)] for one module."""
    found = []
    for function in (n for n in ast.walk(ast.parse(src)) if isinstance(n, FUNC)):
        imported: dict[str, int] = {}
        otherwise_bound: set[str] = {a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg)}
        declared_elsewhere: set[str] = set()
        reads: list[tuple[int, str]] = []
        for node in _own_nodes(function):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    name = (alias.asname or alias.name).split(".")[0]
                    imported[name] = min(imported.get(name, node.lineno), node.lineno)
            elif isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    reads.append((node.lineno, node.id))
                else:
                    otherwise_bound.add(node.id)
            elif isinstance(node, (ast.Global, ast.Nonlocal)):
                declared_elsewhere.update(node.names)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                otherwise_bound.add(node.name)
            elif isinstance(node, (*FUNC, ast.ClassDef)):
                otherwise_bound.add(node.name)
        for line, name in sorted(reads):
            first = imported.get(name)
            if first is not None and line < first and name not in otherwise_bound | declared_elsewhere:
                found.append((line, function.name, name, first))
    return found


def _modules() -> list[Path]:
    files = [ROOT / "cli.py"]
    for package in PACKAGES:
        files += sorted((ROOT / package).rglob("*.py"))
    return [f for f in files if f.exists() and "__pycache__" not in f.parts]


def test_the_check_sees_the_shape_that_emptied_the_header():
    src = (
        "import json\n"
        "def run(path, dry):\n"
        "    try:\n"
        "        wrapper = json.load(open(path))\n"
        "    except Exception:\n"
        "        wrapper = {}\n"
        "    if dry:\n"
        "        import json\n"
        "        json.dumps(wrapper)\n"
        "    return wrapper\n"
    )
    assert read_above_their_import(src) == [(4, "run", "json", 8)]
    namespace: dict = {}
    exec(compile(src, "shape", "exec"), namespace)  # noqa: S102 - the shape itself, run
    # the file is never opened: the read of `json` fails first, and is swallowed
    assert namespace["run"]("/nonexistent", dry=False) == {}


def test_what_is_bound_before_the_read_is_left_alone():
    quiet = [
        # imported above the read
        "def f():\n    import json\n    return json.dumps(1)\n",
        # the module's name, never imported in the function
        "import json\ndef f():\n    return json.dumps(1)\n",
        # an inner function reads the module's name; the outer one imports nothing
        "import json\ndef f():\n    def g():\n        return json.dumps(1)\n    return g\n",
        # an inner function imports it for itself
        "import json\ndef f():\n    x = json.dumps(1)\n    def g():\n        import json\n        return json\n    return x, g\n",
        # also assigned in the function: not this check's question
        "def f(flag):\n    if flag:\n        json = None\n    print(json)\n    import json\n",
        # a parameter of that name
        "def f(json):\n    json.dumps(1)\n    import json\n",
    ]
    for src in quiet:
        assert read_above_their_import(src) == [], src


@pytest.mark.parametrize("path", _modules(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_function_reads_a_name_above_its_own_import_of_it(path):
    found = read_above_their_import(path.read_text())
    assert not found, "\n".join(
        f"{path.relative_to(ROOT)}:{line} {function}() reads `{name}` above its own `import` of it (line {first}): "
        "UnboundLocalError when that line runs" for line, function, name, first in found)
