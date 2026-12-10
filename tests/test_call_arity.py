"""A call inside a module fits the function it calls.

2026-12-05: `step(num, total, name)` in `run_full_pipeline.py` became
`step(num, name)`. The thirty-four calls of the full run were changed and the
five of `run_pre_kickoff` were not: every T-30 run (the one path that commits a
bet) would have raised `TypeError: step() takes 2 positional arguments but 3
were given` at its first step. Ruff does not check arity, and mypy skips the
body of a function with no annotations, which is most of the scheduled code. The
commit's own check was "the tests of the files I touched", picked by name, and
`test_pre_kickoff_contracts.py` was not among them.

So this reads every module and checks each call to a function the module
defines itself against that function's signature. A name the calling scope
binds to something else (a parameter, an import, an assignment) is left alone,
and so is a call through `*args` / `**kwargs`, a decorated function, a method
and a name defined twice: the check must never cry wolf.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("scripts", "features", "ml", "web", "scraper", "config", "parser", "storage", "models", "tests")


FUNC = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _bound_in(scope: ast.AST) -> set[str]:
    """Names a scope binds itself: parameters, assignments, imports, loop and
    with targets (nested scopes included: over-cautious is fine here)."""
    names: set[str] = set()
    for node in ast.walk(scope):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def mismatched_calls(src: str) -> tuple[int, list[tuple[int, str, str]]]:
    """(calls checked, [(line, function, what is wrong)]) for one module's calls
    to functions it defines itself."""
    tree = ast.parse(src)
    parent: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    defs: dict[str, list] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.setdefault(node.name, []).append(node)
    # module level: a name bound outside every function and class body
    module_bound: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        module_bound |= _bound_in(node)
    bound_cache: dict[ast.AST, set[str]] = {}
    bad, n = [], 0
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        name = node.func.id
        if name not in defs or len(defs[name]) != 1 or name in module_bound:
            continue
        d = defs[name][0]
        if isinstance(parent.get(d), ast.ClassDef) or d.decorator_list:
            continue
        shadowed, up = False, parent.get(node)
        while up is not None:
            if isinstance(up, FUNC) and up is not d:
                if up not in bound_cache:
                    bound_cache[up] = _bound_in(up)
                if name in bound_cache[up] and not any(
                    isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x is d for x in ast.walk(up)
                ):
                    shadowed = True
                    break
            up = parent.get(up)
        a = d.args
        if shadowed or a.vararg or any(isinstance(x, ast.Starred) for x in node.args) \
                or any(k.arg is None for k in node.keywords):
            continue
        n += 1
        names = [x.arg for x in a.posonlyargs + a.args]
        required = names[: len(names) - len(a.defaults)]
        required += [x.arg for x, dflt in zip(a.kwonlyargs, a.kw_defaults) if dflt is None]
        kw = {k.arg for k in node.keywords if k.arg is not None}
        given = set(names[: len(node.args)]) | kw
        if len(node.args) > len(names):
            bad.append((node.lineno, name, f"{len(node.args)} positional, takes {len(names)}"))
        missing = [x for x in required if x not in given]
        if missing:
            bad.append((node.lineno, name, f"missing {missing}"))
        unknown = kw - set(names) - {x.arg for x in a.kwonlyargs}
        if unknown and not a.kwarg:
            bad.append((node.lineno, name, f"unknown keyword {sorted(unknown)}"))
    return n, bad


def _modules() -> list[Path]:
    files = [ROOT / "cli.py"]
    for package in PACKAGES:
        files += sorted((ROOT / package).rglob("*.py"))
    return [f for f in files if f.exists() and "__pycache__" not in f.parts]


def test_every_call_to_a_modules_own_function_fits_its_signature():
    wrong, checked = [], 0
    for path in _modules():
        n, bad = mismatched_calls(path.read_text())
        checked += n
        wrong += [f"{path.relative_to(ROOT)}:{line} {name}(): {what}" for line, name, what in bad]
    assert checked > 5000, f"only {checked} calls were checked: the walk found too little to mean anything"
    assert not wrong, "\n".join(wrong)


BROKEN = '''
def step(num, name):
    print(num, name)

def full_run():
    step(1, "odds")

def pre_kickoff():
    total = 5
    step(1, total, "odds")
'''


def test_the_check_sees_the_call_that_was_left_behind():
    assert mismatched_calls(BROKEN) == (2, [(10, "step", "3 positional, takes 2")])


@pytest.mark.parametrize("source, verdict", [
    ("def f(a, b=1): ...\nf(1)\nf(1, 2)\nf(a=1, b=2)\n", []),
    ("def f(a, b): ...\nf(1)\n", [(2, "f", "missing ['b']")]),
    ("def f(a): ...\nf(1, c=2)\n", [(2, "f", "unknown keyword ['c']")]),
    ("def f(a, *, key): ...\nf(1)\n", [(2, "f", "missing ['key']")]),
    # not this function: the caller's own parameter, an import, a second definition
    ("def f(a): ...\ndef g(f):\n    f(1, 2, 3)\n", []),
    ("def f(a): ...\ndef g():\n    from x import f\n    f(1, 2, 3)\n", []),
    ("def f(a): ...\ndef g():\n    def f(a, b, c): ...\n    f(1, 2, 3)\n", []),
    # cannot be counted: star arguments either side
    ("def f(*a): ...\nf(1, 2, 3)\n", []),
    ("def f(a): ...\nargs = (1,)\nf(*args)\n", []),
    ("def f(a, **kw): ...\nf(1, anything=2)\n", []),
])
def test_what_the_check_calls_wrong_and_what_it_leaves_alone(source, verdict):
    assert mismatched_calls(source)[1] == verdict
