"""A season written into a path literal is a time bomb with an annual fuse.

Three instances paid for (CLAUDE.md): config.settings.SEASONS lagging the
calendar, two fixture filenames in web/app.py frozen on last season, and the
promoted-teams table in betting_unified that "goes stale every August". This
guard fails the suite in the exact week the fuse would otherwise burn silently.
"""
import ast
import re
from pathlib import Path

import pytest

from config.settings import get_current_season

ROOT = Path(__file__).resolve().parent.parent
# Folders of the repository's ROOT that hold no production code ...
SKIP_TOP = {"tests", "data", "logs", "legacy"}
# ... and folders that are never code of ours, wherever they are.
SKIP_ANYWHERE = {".git", ".claude", ".plans", "node_modules", ".venv", "venv", "__pycache__"}

# A season literal inside a string that names a file, in each of the three
# spellings ("2026-2027", "2026_2027", "2026_27"). Until 2026-12-06 the short
# one passed (the fantacalcio files are all spelled that way) and so did a
# spreadsheet.
_FILE_LITERAL = re.compile(r'["\']([^"\']*\.(?:json|parquet|csv|html|xlsx))["\']')
_YEARS_IN_NAME = re.compile(r"(20\d\d)[_-](20\d\d|\d\d)")


def _names_a_season(file_name: str) -> bool:
    """"2026_2027" is a season; "2026_27" is one because 27 follows 26, which
    is what tells it from the month of a date ("history_2026-12-05.json")."""
    return any(
        len(second) == 4 or int(second) == (int(first) + 1) % 100
        for first, second in _YEARS_IN_NAME.findall(file_name)
    )


# (module, the file name it types) -> why that one is fixed. Per LINE, never per
# module: web/app.py was allowed whole for two backtest files it had stopped
# naming, and any season typed into its 6,000 lines since would have passed.
_AUCTION_2026 = (
    "the 2026 auction's own tool (TARGET_YEAR 2026, hand-set overrides per player); it reads "
    "Understat's player table, which is gone, and is rebuilt on a new source before the next auction"
)
ALLOWED_PATH_LITERALS = {
    ("scripts/fantacalcio/build_auction_board.py", "listone_2026_2027.xlsx"): _AUCTION_2026,
    ("scripts/fantacalcio/backtest.py", "listone_2026_2027.xlsx"): _AUCTION_2026,
    ("scripts/fantacalcio/build_auction_page.py", "stats_2025_26.parquet"): _AUCTION_2026,
    ("scripts/fantacalcio/build_auction_page.py", "round_2025_26_*.parquet"): _AUCTION_2026,
}


def _py_files():
    """Every production module. Until 2026-12-06 a file was skipped when ANY
    folder on its path was called `data`: nothing under `scripts/data/` was
    read, the transfer job this guard was extended for included."""
    for path in ROOT.rglob("*.py"):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in SKIP_TOP or any(part in SKIP_ANYWHERE for part in rel.parts):
            continue
        yield rel, path


def test_the_guard_reads_the_modules_it_was_written_for():
    scanned = {str(rel) for rel, _ in _py_files()}
    # Every module of every code folder, found by a second walk that knows
    # nothing of the skip lists (the skip lists are where the hole was). Not a
    # count: a typed floor of 180 failed the day a module was deleted and
    # would have passed with a whole folder unread while the tree was larger.
    code_folders = [d for d in ROOT.iterdir() if d.is_dir() and (d / "__init__.py").exists() and d.name != "tests"]
    assert {d.name for d in code_folders} >= {"config", "features", "ml", "scraper", "scripts", "web"}
    on_disk = {
        str(path.relative_to(ROOT))
        for folder in code_folders
        for path in folder.rglob("*.py")
        if "__pycache__" not in path.parts
    }
    assert not on_disk - scanned, f"not read by the season guard: {sorted(on_disk - scanned)[:10]}"
    for module in (
        "scripts/data/refresh_transfers.py",
        "scripts/data/rumor_history.py",
        "scripts/data/transfer_change_detector.py",
        "scripts/data/build_espn_record.py",
        "scraper/wiki_transfers.py",
        "web/app.py",
        "cli.py",
    ):
        assert module in scanned, f"{module} is not read by the season guard"
    assert not [s for s in scanned if s.startswith(("tests/", "data/", ".venv/"))]


def _season_paths(rel, source: str) -> list[tuple[int, str]]:
    """(line number, line) of every line that types a season into a file name."""
    return [
        (i, line)
        for i, line in enumerate(source.splitlines(), 1)
        if not line.lstrip().startswith("#") and any(_names_a_season(name) for name in _FILE_LITERAL.findall(line))
    ]


def test_no_season_literal_in_a_path_outside_the_allowlist():
    offenders, used = [], set()
    for rel, path in _py_files():
        for i, line in _season_paths(rel, path.read_text(errors="replace")):
            allowed = [key for key in ALLOWED_PATH_LITERALS if key[0] == str(rel) and key[1] in line]
            used.update(allowed)
            if not allowed:
                offenders.append(f"{rel}:{i}: {line.strip()[:90]}")
    assert not offenders, (
        "season literal in a path — derive it from config.settings.get_current_season() "
        "(or the one helper that already builds that filename):\n  " + "\n  ".join(offenders)
    )
    stale = sorted(set(ALLOWED_PATH_LITERALS) - used)
    assert not stale, f"allowed season paths no module types any more (delete the entry): {stale}"


@pytest.mark.parametrize(
    "line",
    [
        'P = ROOT / "data/external/sofascore/fixtures_2026_2027.json"',
        "P = ROOT / 'data/betting/backtest_2024-2025.csv'",
        'VOTI = ROOT / "data/fantacalcio/voti/stats_2025_26.parquet"',
        'frames = sorted(VOTI_DIR.glob("round_2026_27_*.parquet"))',
        'L = load(ROOT / "data/fantacalcio/listone_2026_2027.xlsx")',
    ],
)
def test_the_path_guard_reads_every_spelling_of_a_season(line):
    assert _season_paths("x.py", line), line


@pytest.mark.parametrize(
    "line",
    [
        'P = DATA_DIR / f"fixtures_{season_file_suffix(season)}.json"',
        '# was "fixtures_2025_2026.json" until the rollover',
        'P = ROOT / "data/betting/history_2026-12-05.json"',
        'log.info("season 2026-2027 has no calendar")',
    ],
)
def test_the_path_guard_leaves_a_derived_name_and_a_date_alone(line):
    assert _season_paths("x.py", line) == [], line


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


# "2026-2027", "2026_2027", "2026-27": the three ways this repository spells a season.
_SEASON = re.compile(r"20\d\d[-_](?:20)?\d\d")
_SEASON_NAMES = {"season", "current_season", "--season", "-s"}


def _is_season_name(name: object) -> bool:
    return isinstance(name, str) and name.lower() in _SEASON_NAMES


def _typed_season(node, constants: dict[str, str] | None = None) -> str | None:
    """The season a node spells out ("2026-2027"), None for anything else.

    A name is followed to the module-level constant it stands for: `SEASON =
    "2026-2027"` then `def f(season=SEASON)` is the same default written twice.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _SEASON.fullmatch(node.value):
        return node.value
    if isinstance(node, ast.Name) and constants:
        return constants.get(node.id)
    return None


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level names bound to a typed season, whatever they are called."""
    out: dict[str, str] = {}
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        value = getattr(node, "value", None)
        season = _typed_season(value) if value is not None else None
        for target in targets:
            if season and isinstance(target, ast.Name):
                out[target.id] = season
    return out


def _mentions_season(node) -> bool:
    """`x.get("season")`, `os.environ.get("SEASON")`, `args.season`, a bare `season`."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and _is_season_name(sub.value):
            return True
        if isinstance(sub, ast.Name) and _is_season_name(sub.id):
            return True
        if isinstance(sub, ast.Attribute) and _is_season_name(sub.attr):
            return True
    return False


def _typed_season_defaults(rel, source: str) -> list[str]:
    """Every way a `season` gets a typed one when nobody passes it.

    `def f(season="2026-2027")` (also keyword-only, and in a lambda),
    `add_argument("-s", "--season", default="2026-2027")`,
    `args.get("season", "2026-2027")`, `x.get("season") or "2026-2027"`,
    a dataclass field or a module constant called `season` / `SEASON` /
    `CURRENT_SEASON`, and a default that names such a constant.
    """
    tree = ast.parse(source)
    constants = _module_constants(tree)
    found = []

    def typed(node):
        return _typed_season(node, constants)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            name = getattr(node, "name", "lambda")
            positional = node.args.posonlyargs + node.args.args
            pairs = list(zip(positional[len(positional) - len(node.args.defaults):], node.args.defaults, strict=True))
            pairs += [(a, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True) if d is not None]
            found += [
                f"{rel}:{node.lineno}: {name}(season={typed(default)!r})"
                for arg, default in pairs
                if _is_season_name(arg.arg) and typed(default)
            ]
        elif isinstance(node, ast.Call):
            named = [a.value for a in node.args if isinstance(a, ast.Constant) and _is_season_name(a.value)]
            if named:
                fallbacks = [a for a in node.args if not (isinstance(a, ast.Constant) and _is_season_name(a.value))]
                fallbacks += [k.value for k in node.keywords if k.arg == "default"]
                found += [f"{rel}:{node.lineno}: {named[0]!r} falls back to {typed(f)!r}" for f in fallbacks if typed(f)]
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            seasons = [typed(v) for v in node.values[1:] if typed(v)]
            if seasons and _mentions_season(node.values[0]):
                found.append(f"{rel}:{node.lineno}: a season that is missing becomes {seasons[0]!r}")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if value is None or not typed(value) or isinstance(value, ast.Name):
                continue
            found += [
                f"{rel}:{node.lineno}: {target.id} = {typed(value)!r}"
                for target in targets
                if isinstance(target, ast.Name) and _is_season_name(target.id)
            ]
    return found


CAUGHT = {
    "a default": 'def a(season="2027-2028"): ...',
    "a keyword-only default": 'def b(*, season: str = "2027-2028"): ...',
    "a lambda": 'f = lambda season="2027-2028": season',
    "a command-line default": 'ap.add_argument("--season", default="2027-2028")',
    "a short flag first": 'ap.add_argument("-s", "--season", default="2027-2028")',
    "a mapping's fallback": 'x = args.get("season", "2027-2028")',
    "the environment's fallback": 'x = os.environ.get("SEASON", "2027-2028")',
    "an or": 'x = args.get("season") or "2027-2028"',
    "a dataclass field": 'class Job:\n    season: str = "2027-2028"',
    "a module constant": 'SEASON = "2027-28"',
    "the file spelling": 'def a(season="2027_2028"): ...',
    "a default by way of a constant": 'THIS_YEAR = "2027-2028"\ndef a(season=THIS_YEAR): ...',
}
NOT_CAUGHT = {
    "a derived default": "def a(season=None):\n    season = season or transfer_season()",
    "a fixed point in history": 'FIRST_SCORED_SEASON = "2017-2018"',
    "a season in a list": 'SEASONS = ["2025-2026", "2026-2027"]',
    "a comparison": 'five_subs = season >= "2020-2021"',
    "a season passed": 'refresh(season="2027-2028")',
}


@pytest.mark.parametrize("form", sorted(CAUGHT))
def test_the_guard_catches_every_way_a_season_is_typed_as_a_default(form):
    assert _typed_season_defaults("x.py", CAUGHT[form]), CAUGHT[form]


@pytest.mark.parametrize("form", sorted(NOT_CAUGHT))
def test_the_guard_leaves_a_season_that_is_not_a_default_alone(form):
    assert _typed_season_defaults("x.py", NOT_CAUGHT[form]) == [], NOT_CAUGHT[form]


def test_no_season_argument_defaults_to_a_typed_season():
    """The fourth form of the same fuse. `refresh_transfers --season` (a
    launchd job that passes none), three dashboard routes and seven functions
    behind them defaulted to "2026-2027": from the summer of 2027 the job would
    have re-read last season's squads twice a day, outside every transfer
    window, and the pages would have shown them. A season that names a fixed
    point in history (the first season a backtest scores) is not called
    `season`; the one a caller works on is derived (config.settings:
    get_current_season, transfer_season) or passed."""
    offenders = [
        line for rel, path in _py_files() for line in _typed_season_defaults(rel, path.read_text(errors="replace"))
    ]
    assert not offenders, "a `season` that defaults to a typed one:\n  " + "\n  ".join(offenders)
