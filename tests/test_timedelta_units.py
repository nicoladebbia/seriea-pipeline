"""A time span is built with its unit: `pd.Timedelta(7, unit="D")`.

2026-12-06: one suite run printed 3,800 copies of "The 'generic' unit for NumPy
timedelta is deprecated, and will raise an error in the future". All of them
came from ten lines of ours (two more sat on paths no test runs) that built a
span by keyword, `pd.Timedelta(days=7)`. Under numpy 2.5, pandas 2.3 takes the
keyword form and the string form (`pd.Timedelta("7D")`) through numpy's
unit-less timedelta; the value-and-unit form does not go there. A numpy that
raises on that path would have stopped the line-up xG leg at start-up
(`features/player_xg_model.py`) and a health check.

The suite turns that warning into an error (pyproject, `filterwarnings`), which
covers the lines a test runs. This file reads the rest.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("scripts", "features", "ml", "web", "scraper", "config", "parser", "storage", "models", "pipeline", "tests")


def spans_built_without_a_unit(src: str) -> list[tuple[int, str]]:
    """[(line, why)] for every `Timedelta(...)` call given by keyword or as a
    string. `Timedelta(value, unit)` and `Timedelta(value, unit=...)` pass; so
    does a call handed one non-literal (another span, a `datetime.timedelta`)."""
    found = []
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if name != "Timedelta":
            continue
        by_keyword = sorted(k.arg for k in node.keywords if k.arg not in ("unit", "value", None))
        if by_keyword:
            found.append((node.lineno, f"given by keyword ({', '.join(by_keyword)})"))
        elif len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            found.append((node.lineno, f"given as the string {node.args[0].value!r}"))
    return found


def _modules() -> list[Path]:
    files = [ROOT / "cli.py"]
    for package in PACKAGES:
        files.extend(p for p in (ROOT / package).rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(f for f in files if f.exists())


def test_the_reader_tells_the_forms_apart():
    src = (
        "import pandas as pd\n"
        "a = pd.Timedelta(days=7)\n"
        "b = pd.Timedelta('7D')\n"
        "c = pd.Timedelta(7, unit='D')\n"
        "d = pd.Timedelta(7, 'D')\n"
        "e = pd.Timedelta(hours=1, minutes=30)\n"
        "f = pd.Timedelta(other)\n"
    )
    assert spans_built_without_a_unit(src) == [
        (2, "given by keyword (days)"),
        (3, "given as the string '7D'"),
        (6, "given by keyword (hours, minutes)"),
    ]


def test_no_time_span_is_built_by_keyword_or_from_a_string():
    files = _modules()
    assert len(files) > 300, "the scan found too few modules to mean anything"
    found = []
    for path in files:
        if path == Path(__file__).resolve():
            continue  # the examples above
        for line, why in spans_built_without_a_unit(path.read_text()):
            found.append(f"{path.relative_to(ROOT)}:{line} {why}")
    assert not found, 'write pd.Timedelta(<value>, unit="D"):\n  ' + "\n  ".join(found)


@pytest.mark.parametrize("value, unit", [(365, "D"), (36, "h"), (1, "D")])
def test_the_form_the_code_uses_takes_no_deprecated_path(value, unit):
    """What the rule above rests on, on the numpy and pandas installed."""
    stamp = pd.Timestamp("2026-12-06")
    days = pd.Series(pd.to_datetime(["2026-12-01", "2026-12-06"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        span = pd.Timedelta(value, unit=unit)
        assert stamp - span < stamp
        assert (days >= days.max() - span).any()
        assert len((days - stamp).abs() <= span) == 2


def test_the_lineup_xg_leg_starts_with_warnings_as_errors(tmp_path):
    """The line that would have stopped the engine: the default eleven's
    one-year cutoff, taken when the predictor is built."""
    from features.player_xg_model import LineupXGPredictor

    rows = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-01", "2026-11-08", "2024-01-01"]),
            "team": ["Inter", "Inter", "Empoli"],
            "player_name": ["A", "A", "B"],
            "minutes": [90, 90, 90],
            "is_starter": [1, 1, 1],
        }
    )
    path = tmp_path / "player_match_stats.parquet"
    rows.to_parquet(path)
    predictor = LineupXGPredictor.__new__(LineupXGPredictor)
    predictor.recent_xi = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        predictor._load_recent_xi(path)
    assert predictor.recent_xi == {"Inter": ["A"]}, "a club last seen over a year ago has no recent eleven"
