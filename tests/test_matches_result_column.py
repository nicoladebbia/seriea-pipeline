"""The main ingest wrote scores but never the `result` column.

`update_matches_parquet` — the Sofascore path that ingests almost every row —
built each row with scores, half-time scores and 40+ team stats and simply
omitted `result`. Only `_fallback_ingest_from_results` (the results.json
recovery path) ever set it.

That is invisible until you notice what reads it. Every consumer that filters
`result.notna()` silently drops the row: `feedback_analyzer` grades against
exactly that filter, so a match with a perfectly good 3-0 on disk was treated
as never played.

Measured 2026-09-07: 141 finished matches carried scores and a null result --
premier_league 2025-26 (71) and 2026-27 (30), serie_a 2025-26 (30) and 2026-27
(10), every one of them `data_source == "sofascore"`, spanning 2026-04-10 to
2026-09-06. The whole of EPL 2026-27 was ungradable.

`result` is "H"/"A"/"D" here (11,877 existing rows, no other spelling).

2026-12-05, the same hole a second time: the table was rebuilt from the ESPN
record (`build_espn_record.update_matches`) and the new writer had no `result`
column at all. The two live-file tests below did not fail: they read the
column inside `try/except (OSError, ValueError): pytest.skip`, and a missing
column is an `ArrowInvalid`, which is a ValueError. "The column is gone" was
filed as "the file is not available". They skip on an absent file only now.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from scripts.data.build_espn_record import match_results
from scripts.data.matchday_updater import _result_from_scores

LIVE_MATCHES = Path("data/parsed/matches.parquet")


def _live_matches() -> pd.DataFrame:
    """The live table, or a skip when there is none. A table that is there and
    cannot be read, or has lost a column, is a failure, not a skip."""
    if not LIVE_MATCHES.exists():
        pytest.skip("matches.parquet not available")
    frame = pd.read_parquet(LIVE_MATCHES)
    missing = {"home_score", "away_score", "result"} - set(frame.columns)
    assert not missing, f"matches.parquet has no {sorted(missing)} column: nothing can be graded"
    return frame


class TestResultFromScores:
    @pytest.mark.parametrize("hs,aw,expected", [
        (3, 0, "H"), (0, 1, "A"), (2, 2, "D"), (0, 0, "D"),
        (3.0, 0.0, "H"),          # the ingest carries floats
    ])
    def test_derives_the_existing_spelling(self, hs, aw, expected):
        assert _result_from_scores(hs, aw) == expected

    @pytest.mark.parametrize("hs,aw", [
        (None, None), (1, None), (None, 1), (float("nan"), 1), (1, float("nan")),
    ])
    def test_an_unplayed_match_has_no_result(self, hs, aw):
        """A fixture with no score must stay None, not become a phantom draw."""
        assert _result_from_scores(hs, aw) is None


def test_the_table_writer_and_the_row_writer_derive_the_same_result():
    """Two writers, one spelling: the ESPN record derives the whole column at
    once (`match_results`), the row writers one match at a time."""
    scores = [(3, 0), (0, 1), (2, 2), (0, 0), (3.0, 0.0), (None, None), (1, None),
              (None, 1), (float("nan"), 1), (1, float("nan"))]
    frame = pd.DataFrame(scores, columns=["home_score", "away_score"])
    column = match_results(frame)
    assert [None if pd.isna(v) else v for v in column] == [_result_from_scores(h, a) for h, a in scores]
    assert column.tolist()[:5] == ["H", "A", "D", "D", "H"]


def test_a_table_that_lost_the_column_fails_instead_of_skipping(tmp_path, monkeypatch):
    """The 2026-12 shape: the file is there, `result` is not."""
    path = tmp_path / "matches.parquet"
    pd.DataFrame({"home_score": [1.0], "away_score": [0.0]}).to_parquet(path, index=False)
    monkeypatch.setattr("tests.test_matches_result_column.LIVE_MATCHES", path)
    with pytest.raises(AssertionError, match="result"):
        _live_matches()


def test_the_spelling_matches_what_is_already_on_disk():
    """Guard against introducing a second convention ("HOME"/"1"/...)."""
    m = _live_matches()
    spellings = set(m["result"].dropna().unique())
    assert spellings <= {"H", "A", "D"}, f"unexpected result spellings: {spellings}"
    assert {_result_from_scores(1, 0), _result_from_scores(0, 1),
            _result_from_scores(0, 0)} <= spellings


def test_no_finished_match_is_left_without_a_result():
    """The regression itself: scores present, result absent."""
    m = _live_matches()
    orphan = m[m.home_score.notna() & m.away_score.notna() & m.result.isna()]
    assert orphan.empty, (
        f"{len(orphan)} finished matches have scores but no result — every "
        "consumer filtering result.notna() drops them silently")


# --- Grader join window -------------------------------------------------
#
# A prediction is archived pre-kickoff against the fixture date known at the
# time, and Serie A moves kickoffs afterwards. The grader joined on the date
# with a ±1-day fallback, so a fixture that shifted by two days stayed
# permanently ungraded: measured 2026-09-07 across the whole archive, 185
# entries land on the exact day, 10 at ±1 and 4 at ±2 — those 4 never graded.
#
# ±3 is safe because a Serie A ordered pair (home, away) plays once per season:
# ZERO archive entries had more than one candidate for the same pair even
# within ±30 days.

def _seed_grader(tmp_path, monkeypatch, pred_date: str, actual_date: str):
    import json as _json
    import pandas as pd
    from scripts.analysis import feedback_analyzer as fa

    (tmp_path / "upcoming").mkdir(parents=True, exist_ok=True)
    (tmp_path / "parsed").mkdir(parents=True, exist_ok=True)
    arc = tmp_path / "upcoming" / "predictions_archive.json"
    mp = tmp_path / "parsed" / "matches.parquet"
    arc.write_text(_json.dumps({
        f"{pred_date}_Inter_Roma": {
            "home_team": "Inter", "away_team": "Roma", "date": pred_date,
            "predicted_outcome": "HOME", "confidence": 0.5,
        }
    }))
    pd.DataFrame([{
        "match_date": actual_date, "home_team": "Inter", "away_team": "Roma",
        "home_score": 2, "away_score": 0, "result": "H", "league": "serie_a",
    }]).to_parquet(mp, index=False)
    monkeypatch.setattr(fa, "ARCHIVE_PATH", arc)
    monkeypatch.setattr(fa, "MATCHES_PATH", mp)
    return fa


def test_a_kickoff_that_moved_two_days_is_still_graded(tmp_path, monkeypatch):
    """The true positive: ±2 is outside the old ±1 window, so this test fails
    against the previous grader rather than passing vacuously."""
    from datetime import date, timedelta
    pred = date(2026, 4, 10)
    actual = pred + timedelta(days=2)
    assert abs((actual - pred).days) == 2, "the drift under test must exceed the old ±1 window"
    fa = _seed_grader(tmp_path, monkeypatch, pred.isoformat(), actual.isoformat())
    rows = fa.match_predictions_to_results(league=None)
    assert len(rows) == 1, "a two-day kickoff shift must not leave the prediction ungraded"
    assert rows[0]["actual_outcome"] == "HOME"


def test_the_exact_day_still_grades(tmp_path, monkeypatch):
    fa = _seed_grader(tmp_path, monkeypatch, "2026-04-10", "2026-04-10")
    assert len(fa.match_predictions_to_results(league=None)) == 1


def test_a_fixture_a_fortnight_away_is_not_silently_matched(tmp_path, monkeypatch):
    """The window widened to 3 days, not to 'any fixture with the same pair' —
    a date that far off is a data defect (the archive holds one 2026-05-04 that
    was really 2026-04-05, a day/month transposition) and must stay visible."""
    fa = _seed_grader(tmp_path, monkeypatch, "2026-05-04", "2026-04-05")
    assert fa.match_predictions_to_results(league=None) == []
