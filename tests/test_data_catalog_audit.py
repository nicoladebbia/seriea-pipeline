"""The per-file audit of DATA_CATALOG.md is taken from the files on disk.

Until 2026-12-06 the audit was 4,500 lines generated once in April and patched
by hand: 51 of its 90 sections described a file that was no longer there.
`scripts/diagnostics/data_catalog_audit.py` writes it now; these tests hold
what it says about a tree of their own (never the repo's `data/`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.diagnostics import data_catalog_audit as audit


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    """A small data folder and a project root with one module that reads it."""
    data = tmp_path / "data"
    (data / "parsed").mkdir(parents=True)
    (data / "external" / "injuries").mkdir(parents=True)
    (data / "betting" / "archive" / "old").mkdir(parents=True)
    (data / "features").mkdir()
    pd.DataFrame(
        {
            "match_id": ["a", "b", "c", "d"],
            "season": ["2025-2026"] * 2 + ["2026-2027"] * 2,
            "referee": ["Rossi", "", None, "Bianchi"],
            "home_score": [1.0, 2.0, None, 0.0],
        }
    ).to_parquet(data / "parsed" / "matches.parquet")
    for day in ("2026-12-04", "2026-12-05", "2026-12-06"):
        pd.DataFrame({"player": ["x"], "team": ["Inter"]}).to_parquet(
            data / "external" / "injuries" / f"injuries_{day}.parquet"
        )
    (data / "betting" / "bet_journal.json").write_text(json.dumps({"bets": {"1": {"odds": 2.0}}, "metadata": {}}))
    (data / "betting" / "bet_journal.json.pre-settle").write_text("{}")
    (data / "betting" / "archive" / "old" / "gone.json").write_text("{}")
    (data / "betting" / ".journal.lock").write_text("")
    (data / "features" / "features_serie_a.parquet").write_bytes((data / "parsed" / "matches.parquet").read_bytes())
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "reader.py").write_text(
        'JOURNAL = "bet_journal.json"\nFRAME = f"features_{league}.parquet"\nDAY = f"injuries_{day}.parquet"\n'
    )
    return data, root


def test_a_dated_family_is_one_entry_and_a_backup_or_an_archive_is_not_an_entry(tmp_path):
    data, _ = _tree(tmp_path)
    disk = audit.scan(data)
    keys = [e.key for e in disk.entries]
    assert "external/injuries/injuries_{date}.parquet" in keys
    family = next(e for e in disk.entries if e.key.startswith("external/injuries"))
    assert len(family.files) == 3
    assert family.newest.name == "injuries_2026-12-06.parquet"
    # a family of one keeps its own name
    assert "parsed/matches.parquet" in keys
    assert "betting/bet_journal.json" in keys
    assert [p.name for p in disk.backups] == ["bet_journal.json.pre-settle"]
    assert list(disk.collapsed) == ["betting/archive"]
    assert not any("archive" in k or ".lock" in k for k in keys)


def test_a_family_of_one_is_described_by_its_familys_line(tmp_path, monkeypatch):
    """Next season the file has another name: its line must not name the season."""
    data = tmp_path / "data"
    (data / "external").mkdir(parents=True)
    (data / "external" / "squad_snapshot_2031_2032.json").write_text("{}")
    monkeypatch.setitem(audit.DESCRIPTIONS, "external/squad_snapshot_{season}.json", "The squads as last seen.")
    block = audit.render(data, tmp_path / "no_code")
    entry = block.split("### `data/external/squad_snapshot_2031_2032.json`")[1].split("### ")[0]
    assert "The squads as last seen." in entry
    assert "No line in `DESCRIPTIONS`" not in entry


def test_an_empty_string_is_not_a_filled_cell(tmp_path):
    data, _ = _tree(tmp_path)
    lines = audit.parquet_lines(data / "parsed" / "matches.parquet")
    referee = next(line for line in lines if "`referee`" in line)
    # 4 rows: two names, one "" and one null
    assert "| 50.0% |" in referee
    assert "| 2 |" in referee
    score = next(line for line in lines if "`home_score`" in line)
    assert "| 75.0% |" in score


def test_the_block_names_every_entry_and_who_names_it_in_code(tmp_path):
    data, root = _tree(tmp_path)
    block = audit.render(data, root)
    assert block.startswith(audit.BEGIN) and block.rstrip().endswith(audit.END)
    assert audit.audited_keys(block) == {e.key for e in audit.scan(data).entries}
    journal = block.split("### `data/betting/bet_journal.json`")[1].split("### ")[0]
    assert "`scripts/reader.py`" in journal
    # a name the code puts together at run time is found by its constant part
    frame = block.split("### `data/features/features_serie_a.parquet`")[1].split("### ")[0]
    assert "`scripts/reader.py`" in frame
    injuries = block.split("### `data/external/injuries/injuries_{date}.parquet`")[1].split("### ")[0]
    assert "`scripts/reader.py`" in injuries
    assert "3 files" in injuries
    # a file nothing names says so, and is not said to be read by this module
    matches = block.split("### `data/parsed/matches.parquet`")[1].split("### ")[0]
    assert "nothing by this name" in matches


def test_the_generator_is_never_a_reader_of_the_files_it_describes():
    code = audit.read_code(audit.PROJECT_ROOT, roots=("scripts/diagnostics",))
    assert code, "the diagnostics folder holds modules"
    assert "scripts/diagnostics/data_catalog_audit.py" not in code


def test_a_wide_table_with_the_columns_of_an_earlier_one_is_compared_not_repeated(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "WIDE", 3)
    data = tmp_path / "data"
    (data / "features").mkdir(parents=True)
    inputs = {f"input_{i}": [0.1 * i, 0.2 * i] for i in range(10)}
    played = pd.DataFrame({"match_id": ["a", "b"], **inputs, "home_score": [1.0, 2.0]})
    played.to_parquet(data / "features" / "features_serie_a.parquet")
    fixture = played.head(1).assign(match_id="c", home_score=None, built_by="abc")
    fixture.to_parquet(data / "features" / "upcoming_features_serie_a.parquet")
    block = audit.render(data, tmp_path / "no_code")
    first = block.split("### `data/features/features_serie_a.parquet`")[1].split("### ")[0]
    assert "| 1 | `match_id` |" in first, "the first wide table is printed column by column"
    second = block.split("### `data/features/upcoming_features_serie_a.parquet`")[1].split("### ")[0]
    assert "| 1 | `match_id` |" not in second
    assert "`data/features/features_serie_a.parquet`" in second
    assert "**Only here:** `built_by`" in second
    assert "**Blank on every row here, filled there (1):** `home_score`" in second


def test_check_names_a_file_the_audit_does_not_hold_and_one_that_is_gone(tmp_path):
    data, root = _tree(tmp_path)
    catalog = tmp_path / "CATALOG.md"
    catalog.write_text(f"# head\n\n{audit.BEGIN}\n{audit.END}\n\n## tail\n")
    audit.write(data, catalog, root)
    assert audit.check(data, catalog) == []
    (data / "parsed" / "new_table.json").write_text("[]")
    (data / "betting" / "bet_journal.json").unlink()
    assert audit.check(data, catalog) == [
        "on disk and not in the audit: data/parsed/new_table.json",
        "in the audit and no longer on disk: data/betting/bet_journal.json",
    ]


def test_a_rewrite_keeps_every_line_outside_the_markers(tmp_path):
    data, root = _tree(tmp_path)
    catalog = tmp_path / "CATALOG.md"
    catalog.write_text(f"# head\nhand-written\n\n{audit.BEGIN}\nold audit\n{audit.END}\n\n## tail\nkept\n")
    n = audit.write(data, catalog, root)
    text = catalog.read_text()
    assert n == len(audit.scan(data).entries)
    assert text.startswith("# head\nhand-written\n\n" + audit.BEGIN)
    assert text.endswith(audit.END + "\n\n## tail\nkept\n")
    assert "old audit" not in text
    # twice in a row: the same entries, nothing doubled
    audit.write(data, catalog, root)
    assert catalog.read_text().count(audit.BEGIN) == 1
    assert catalog.read_text().count("### `data/parsed/matches.parquet`") == 1


@pytest.mark.parametrize(
    "text",
    ["no markers at all", f"{audit.END}\n{audit.BEGIN}", f"{audit.BEGIN}\n{audit.BEGIN}\n{audit.END}"],
)
def test_a_catalogue_without_both_markers_in_order_is_not_rewritten(tmp_path, text):
    data, root = _tree(tmp_path)
    catalog = tmp_path / "CATALOG.md"
    catalog.write_text(text)
    with pytest.raises(ValueError, match="audit markers"):
        audit.write(data, catalog, root)
    assert catalog.read_text() == text


def test_a_file_the_audit_cannot_open_is_said_and_the_rest_is_written(tmp_path):
    data, root = _tree(tmp_path)
    (data / "parsed" / "broken.parquet").write_bytes(b"not a parquet file")
    (data / "parsed" / "broken.json").write_text("{not json")
    block = audit.render(data, root)
    assert "Could not be audited" in block.split("### `data/parsed/broken.parquet`")[1].split("### ")[0]
    assert "Could not be read as JSON" in block.split("### `data/parsed/broken.json`")[1].split("### ")[0]
    assert "### `data/parsed/matches.parquet`" in block


def test_the_catalogue_on_file_can_be_rewritten():
    """The live document holds the two markers once, in order: the generator
    refuses a catalogue it cannot place its block in."""
    if not audit.CATALOG.exists():
        pytest.skip("no DATA_CATALOG.md in this checkout")
    head, block, tail = audit.split_catalog(audit.CATALOG.read_text(encoding="utf-8"))
    assert "## 1. Ground truth" in head
    assert "## Fantacalcio" in tail
    assert audit.audited_keys(block), "the audit block on file names no data file: run the generator"
