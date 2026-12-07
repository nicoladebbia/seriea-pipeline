"""A season written into a path literal is a time bomb with an annual fuse.

Three instances paid for (CLAUDE.md): config.settings.SEASONS lagging the
calendar, two fixture filenames in web/app.py frozen on last season, and the
promoted-teams table in betting_unified that "goes stale every August". This
guard fails the suite in the exact week the fuse would otherwise burn silently.
"""
import ast
import re
from pathlib import Path

from config.settings import get_current_season

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"tests", "data", "logs", ".git", ".claude", ".plans", "node_modules", "legacy", ".venv", "venv"}

# A season literal inside a string that names a file. Backtest artifacts for a
# FINISHED season are legitimately fixed; each allowed site names its reason.
_PATH_LITERAL = re.compile(r'["\'][^"\']*20\d{2}[_-]20\d{2}[^"\']*\.(?:json|parquet|csv|html)["\']')
ALLOWED_PATH_LITERALS = {
    "web/app.py": "backtest_2023-2024 / backtest_2024-2025 are finished-season artifacts",
}


def _py_files():
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        yield rel, path


def test_no_season_literal_in_a_path_outside_the_allowlist():
    offenders = []
    for rel, path in _py_files():
        if str(rel) in ALLOWED_PATH_LITERALS:
            continue
        for i, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if _PATH_LITERAL.search(line) and not line.lstrip().startswith("#"):
                offenders.append(f"{rel}:{i}: {line.strip()[:90]}")
    assert not offenders, (
        "season literal in a path — derive it from config.settings.get_current_season() "
        "(or the one helper that already builds that filename):\n  " + "\n  ".join(offenders)
    )


def test_the_betting_path_keeps_no_table_by_season():
    """It kept two, by hand: the promoted clubs of each league per season, for
    a table that moved the edge bar by situation (deleted 2026-12-05: no entry
    held on the walk-forward). A season missing from them was silent; a season
    key coming back fails here."""
    import re

    import scripts.betting.betting_unified as bu
    src = Path(bu.__file__).read_text()
    assert "_PROMOTED_TEAMS" not in src
    keyed = [m.group(0) for m in re.finditer(r'"20\d\d-20\d\d"\s*:', src)]
    assert keyed == [], f"betting_unified.py keys a table on a season again: {keyed}"


_SEASON = re.compile(r"20\d\d-20\d\d")


def _typed_season(node) -> str | None:
    """The season a node spells out ("2026-2027"), None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _SEASON.fullmatch(node.value):
        return node.value
    return None


def _typed_season_defaults(rel, path) -> list[str]:
    """`def f(season="2026-2027")`, `add_argument("--season", default="2026-2027")`
    and `args.get("season", "2026-2027")`."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(errors="replace"))):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            positional = node.args.posonlyargs + node.args.args
            pairs = list(zip(positional[len(positional) - len(node.args.defaults):], node.args.defaults, strict=True))
            pairs += [(a, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True) if d is not None]
            found += [
                f"{rel}:{node.lineno}: {node.name}(season={_typed_season(default)!r})"
                for arg, default in pairs
                if arg.arg == "season" and _typed_season(default)
            ]
        elif isinstance(node, ast.Call) and node.args:
            first = node.args[0]
            if isinstance(first, ast.Constant) and first.value in ("season", "--season"):
                fallbacks = list(node.args[1:]) + [k.value for k in node.keywords if k.arg == "default"]
                found += [
                    f"{rel}:{node.lineno}: {first.value!r} falls back to {_typed_season(f)!r}"
                    for f in fallbacks
                    if _typed_season(f)
                ]
    return found


def test_no_season_argument_defaults_to_a_typed_season():
    """The fourth form of the same fuse. `refresh_transfers --season` (a
    launchd job that passes none), three dashboard routes and seven functions
    behind them defaulted to "2026-2027": from the summer of 2027 the job would
    have re-read last season's squads twice a day, outside every transfer
    window, and the pages would have shown them. A season that names a fixed
    point in history (the first season a backtest scores) is not called
    `season`; the one a caller works on is derived (config.settings:
    get_current_season, transfer_season) or passed."""
    offenders = [line for rel, path in _py_files() for line in _typed_season_defaults(rel, path)]
    assert not offenders, "a `season` that defaults to a typed one:\n  " + "\n  ".join(offenders)
