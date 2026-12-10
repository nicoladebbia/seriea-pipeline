"""Pipeline-built feature rows for upcoming fixtures (P1, 2026-08-31).

The models used to be served a row the engine put together from each club's
last played match (the pre-match state of its PREVIOUS game), which reproduced
8/126 training features exactly. These tests pin the path that replaced it:
fixtures shaped like matches.parquet rows (canonical match_id, NaN scores,
their own matchweek), no step cache, and an engine that reads the row the
pipeline built for a fixture, hands every number of it on untouched, leaves a
blank out, and has no row of its own for a fixture the pipeline built none for.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from features import build as fb_mod
from features.build import (
    FeaturePipeline,
    FeaturePlugin,
    FeatureState,
    _fixture_frame,
    upcoming_features_path,
)


def _historical():
    return pd.DataFrame({
        "match_id": ["2026-08-23_Inter_Torino", "2026-08-30_Milan_Lecce"],
        "home_team": ["Inter", "Milan"],
        "away_team": ["Torino", "Lecce"],
        "match_date": pd.to_datetime(["2026-08-23", "2026-08-30"]),
        "season": ["2026-2027", "2026-2027"],
        "matchweek": [1, 2],
        "home_score": [5.0, 1.0],
        "away_score": [0.0, 1.0],
        "league": ["serie_a", "serie_a"],
        "league_name": ["Serie A", "Serie A"],
        "referee": ["Doveri", "Massa"],
    })


def test_fixture_frame_shapes_fixtures_like_played_rows():
    fixtures = pd.DataFrame({
        "home_team": ["Genoa"], "away_team": ["Como"],
        "match_date": pd.to_datetime(["2026-09-04"]), "season": ["2026-2027"],
    })
    combined = _fixture_frame(fixtures, _historical(), "serie_a")

    assert len(combined) == 3
    fx = combined[combined["home_team"] == "Genoa"].iloc[0]
    # canonical key — without it every downstream merge joined NaN to NaN and
    # a 10-fixture build exploded to 1,008,000 rows
    assert fx["match_id"] == "2026-09-04_Genoa_Como"
    assert np.isnan(fx["home_score"]) and np.isnan(fx["away_score"])
    assert fx["league"] == "serie_a" and fx["league_name"] == "Serie A"
    # ppg_pace = league_points / matchweek: the home side's first league match
    assert fx["matchweek"] == 1
    # every historical column exists on the fixture row (NaN where unknown)
    assert pd.isna(fx["referee"])
    assert list(combined["match_date"]) == sorted(combined["match_date"])


def test_a_fixture_of_a_round_already_begun_is_not_the_round_after():
    """A played row's matchweek is the home side's n-th league match of the
    season. A fixture's was "the last matchweek played in the season, plus
    one": right until the round's first match is played, one too many for
    every other fixture of the round from then on (Monza v Como, the day after
    the round's opener: served at 15, 10 points / 15; trained at 14)."""
    historical = _historical()  # Inter, Torino, Milan, Lecce have each played once
    played_friday = pd.DataFrame({
        "match_id": ["2026-09-04_Inter_Milan"], "home_team": ["Inter"], "away_team": ["Milan"],
        "match_date": pd.to_datetime(["2026-09-04"]), "season": ["2026-2027"], "matchweek": [2],
        "home_score": [1.0], "away_score": [0.0], "league": ["serie_a"], "league_name": ["Serie A"], "referee": ["Guida"],
    })
    historical = pd.concat([historical, played_friday], ignore_index=True)
    fixtures = pd.DataFrame({
        "home_team": ["Torino", "Lecce"], "away_team": ["Lecce", "Inter"],
        "match_date": pd.to_datetime(["2026-09-05", "2026-09-12"]), "season": ["2026-2027"] * 2,
    })
    combined = _fixture_frame(fixtures, historical, "serie_a").set_index("match_id")
    assert combined.loc["2026-09-05_Torino_Lecce", "matchweek"] == 2   # Torino's second; the season's max is already 2
    assert combined.loc["2026-09-12_Lecce_Inter", "matchweek"] == 3    # Lecce's third: its fixture of the 5th counts


def test_a_fixture_keeps_the_matchweek_its_calendar_gives():
    """The calendar's count is the record's own (the same function numbers
    both); the count from the rows is for a fixture that comes without one."""
    fixtures = pd.DataFrame({
        "home_team": ["Genoa", "Como"], "away_team": ["Como", "Genoa"],
        "match_date": pd.to_datetime(["2026-09-04", "2026-09-11"]), "season": ["2026-2027"] * 2,
        "matchweek": [3, None],
    })
    combined = _fixture_frame(fixtures, _historical(), "serie_a").set_index("match_id")
    assert combined.loc["2026-09-04_Genoa_Como", "matchweek"] == 3
    assert combined.loc["2026-09-11_Como_Genoa", "matchweek"] == 2


def test_the_calendar_loader_hands_a_fixture_its_matchweek(tmp_path):
    import json
    from datetime import UTC, datetime

    from scripts.utils import match_timing

    kickoff = datetime(2026, 12, 6, 19, 45, tzinfo=UTC).timestamp()
    calendar = tmp_path / "fixtures_2026_2027.json"
    calendar.write_text(json.dumps([
        {"startTimestamp": kickoff, "homeTeam": {"name": "Milan"}, "awayTeam": {"name": "Parma"}, "roundInfo": {"round": 14}},
        {"startTimestamp": kickoff, "homeTeam": {"name": "Roma"}, "awayTeam": {"name": "Genoa"}, "roundInfo": {"round": None}},
        {"startTimestamp": kickoff, "homeTeam": {"name": "Lazio"}, "awayTeam": {"name": "Pisa"}},
    ]))
    out = match_timing._load_sofascore_fixtures(datetime(2026, 12, 6, 12, tzinfo=UTC), files=[(calendar, "serie_a")])
    assert [f["matchweek"] for f in out] == [14, None, None]


def test_fixture_frame_new_season_starts_at_matchweek_one():
    fixtures = pd.DataFrame({
        "home_team": ["Genoa"], "away_team": ["Como"],
        "match_date": pd.to_datetime(["2027-08-21"]), "season": ["2027-2028"],
    })
    combined = _fixture_frame(fixtures, _historical(), "serie_a")
    assert combined.iloc[-1]["matchweek"] == 1


class _StubPlugin(FeaturePlugin):
    name = "stub_step"
    version = "1.0"

    def apply(self, state: FeatureState) -> FeatureState:
        state.feature_df = state.matches.assign(stub=1.0)
        return state


def test_pipeline_has_no_step_cache(tmp_path, monkeypatch):
    # The step cache was deleted 2026-09-06: a build never reads or writes
    # data/cache/features (a cache hit used to replace the whole frame and
    # discard every earlier recomputed step).
    from config import settings
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    pipe = FeaturePipeline(league="testleague")
    pipe.register(_StubPlugin())
    out = pipe.build(FeatureState(matches=_historical()))
    assert (out.feature_df["stub"] == 1.0).all()
    assert not (tmp_path / "cache").exists()
    assert not hasattr(pipe, "_cache_dir") and not hasattr(pipe, "_load_cache")


def test_upcoming_features_path_is_per_league():
    assert upcoming_features_path("serie_a").name == "upcoming_features_serie_a.parquet"
    assert upcoming_features_path("premier_league").name != upcoming_features_path("serie_a").name


# ---------------------------------------------------------------- engine side

from scripts.prediction import ensemble_prediction_engine as eng  # noqa: E402


def _prebuilt_parquet(tmp_path):
    rows = pd.DataFrame({
        "home_team": ["Genoa", "Roma"], "away_team": ["Como", "Lazio"],
        "match_date": pd.to_datetime(["2026-09-04", "2026-09-05"]),
        "season": ["2026-2027"] * 2, "match_id": ["a", "b"],
        "home_elo": [1480.0, 1610.0], "away_elo": [1520.0, np.nan],
        "home_roll_5_points_mean": [1.2, 2.0],
        "home_score": [np.nan, np.nan],
    })
    p = tmp_path / "upcoming_features_serie_a.parquet"
    rows.to_parquet(p, index=False)
    return p


def _rows_on(monkeypatch, p):
    monkeypatch.setattr(fb_mod, "upcoming_features_path", lambda league: p)
    return eng.FixtureRows(league="serie_a")


def test_the_engine_reads_a_fixtures_own_row_and_leaves_a_blank_out(tmp_path, monkeypatch):
    rows = _rows_on(monkeypatch, _prebuilt_parquet(tmp_path))
    assert rows.load()

    row = rows.row_for("Genoa", "Como", "2026-09-04")
    assert len(row) == 1
    assert row["home_elo"].iloc[0] == 1480.0 and row["home_roll_5_points_mean"].iloc[0] == 1.2
    # identity and target columns are not inputs
    assert not {"match_id", "home_team", "home_score", "season", "match_date"} & set(row.columns)
    # a blank is "not known for this match": left out, and each predictor writes
    # into it what its own trainer wrote into a blank (fill_blanks_as_trained)
    roma = rows.row_for("Roma", "Lazio", pd.Timestamp("2026-09-05T18:45:00Z"))
    assert "away_elo" not in roma.columns and roma["home_elo"].iloc[0] == 1610.0
    # another day, the sides swapped, no date: not this fixture, and no row is made up for it
    for home, away, day in (("Genoa", "Como", "2026-09-05"), ("Como", "Genoa", "2026-09-04"),
                            ("Genoa", "Como", None), ("Genoa", "Como", "not a date")):
        assert rows.row_for(home, away, day) is None and not rows.holds(home, away, day)
    assert rows.holds("Genoa", "Como", "2026-09-04")


def test_with_no_rows_on_file_no_fixture_has_a_row(tmp_path, monkeypatch):
    rows = _rows_on(monkeypatch, tmp_path / "missing.parquet")
    assert rows.load() is False
    assert rows.row_for("Genoa", "Como", "2026-09-04") is None and not rows.holds("Genoa", "Como", "2026-09-04")


def test_a_rows_file_that_cannot_be_read_is_an_error_and_no_row(tmp_path, monkeypatch, caplog):
    p = tmp_path / "upcoming_features_serie_a.parquet"
    p.write_bytes(b"PAR1 half a file")
    rows = _rows_on(monkeypatch, p)
    with caplog.at_level("ERROR"):
        assert rows.load() is False
    assert "could not be read" in caplog.text and p.name in caplog.text
    assert rows.row_for("Genoa", "Como", "2026-09-04") is None


def test_a_reload_forgets_the_rows_of_the_file_before(tmp_path, monkeypatch):
    p = _prebuilt_parquet(tmp_path)
    rows = _rows_on(monkeypatch, p)
    assert rows.load() and rows.holds("Genoa", "Como", "2026-09-04")
    p.unlink()
    assert rows.load() is False and not rows.holds("Genoa", "Como", "2026-09-04")


def test_a_flag_reaches_the_models_as_a_number(tmp_path, monkeypatch):
    """A boolean column of the frame (is_derby) is an input like any other."""
    p = tmp_path / "upcoming_features_serie_a.parquet"
    pd.DataFrame({
        "home_team": ["Inter"], "away_team": ["Milan"], "match_date": pd.to_datetime(["2026-12-20"]),
        "is_derby": [True], "home_elo": [1700.0], "home_manager": ["Somebody"],
    }).to_parquet(p, index=False)
    rows = _rows_on(monkeypatch, p)
    assert rows.load()
    row = rows.row_for("Inter", "Milan", "2026-12-20")
    assert row["is_derby"].iloc[0] == 1.0 and row["is_derby"].dtype.kind == "f"
    assert "home_manager" not in row.columns                 # a name is not a number


# ------------------------------------- every number of the row, untouched (real data)

_UPCOMING_PARQUET = fb_mod.DATA_DIR / "features" / "upcoming_features_serie_a.parquet"


def test_every_number_of_a_served_row_reaches_the_models_as_the_pipeline_wrote_it():
    """Measured 2026-12-04 on the 19 served fixtures: the form file's Elo replaced
    the frame's on 19 of 19 (elo_diff -262.9 -> -251.0), the engine's own
    head-to-head on 15, its five-match form on 7. The code that did it is gone
    (2026-12-06); this holds the rows on file to that, cell for cell."""
    if not _UPCOMING_PARQUET.exists():
        pytest.skip("no fixture rows on file")
    served = pd.read_parquet(_UPCOMING_PARQUET)
    if served.empty:
        pytest.skip("the fixture rows file holds no fixture (a break in the calendar)")
    rows = eng.FixtureRows(league="serie_a")
    assert rows.load()
    numeric = [c for c in served.columns
               if served[c].dtype.kind in "fiub" and c not in eng.FixtureRows._NOT_INPUTS]
    assert len(numeric) > 500
    for _, fixture in served.iterrows():
        row = rows.row_for(fixture["home_team"], fixture["away_team"], fixture["match_date"])
        assert row is not None, f"{fixture['home_team']} v {fixture['away_team']}"
        known = fixture[numeric].dropna()
        assert set(row.columns) == set(known.index)          # nothing added, no blank filled
        assert np.array_equal(row.iloc[0][list(known.index)].to_numpy(dtype=float), known.to_numpy(dtype=float))


def test_build_upcoming_features_returns_only_the_fixture_rows(monkeypatch):
    """Exercises the whole function with the feature pipeline stubbed out —
    the tail that selects fixture rows out of the combined frame once referenced
    a name that no longer existed (caught by ruff after a green suite)."""
    calls = {}

    def fake_pipeline(matches, season, league):
        calls.update(league=league, n=len(matches))
        return matches.assign(home_elo=1500.0)

    monkeypatch.setattr(fb_mod, "_build_features_for_matches", fake_pipeline)
    fixtures = pd.DataFrame({
        "home_team": ["Genoa", "Roma"], "away_team": ["Como", "Lazio"],
        "match_date": ["2026-09-04", "2026-09-05"], "season": ["2026-2027"] * 2,
    })
    out = fb_mod.build_upcoming_features(fixtures, league="serie_a", historical=_historical())

    assert calls == {"league": "serie_a", "n": 4}
    assert len(out) == 2
    assert sorted(out["match_id"]) == ["2026-09-04_Genoa_Como", "2026-09-05_Roma_Lazio"]
    assert out["home_score"].isna().all() and (out["home_elo"] == 1500.0).all()


# ── the frame's column set follows from the code, not from the day's rows ──


def _noisy_frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n)
    return pd.DataFrame({
        "form": base,
        "form_rescaled": base * 3.0,                           # r = 1.0, not a copy
        "form_nearly": base + rng.normal(scale=1e-3, size=n),  # r > 0.999, not a copy
        "form_copy": base.copy(),
        "name": ["x"] * n,
    })


def test_a_column_that_only_correlates_with_another_is_kept():
    """The old rule dropped the later of two columns at |r| >= 0.999 on a 2,000-row
    sample: home_form_points_5 left the frame between two builds of the same code."""
    df = _noisy_frame()
    assert df["form"].corr(df["form_nearly"]) > 0.999
    assert fb_mod.identical_columns(df) == ["form_copy"]


def test_a_copy_is_recognised_across_dtypes_and_blanks():
    df = pd.DataFrame({
        "shots": [3, 0, 7, 2],
        "shots_float": [3.0, -0.0, 7.0, 2.0],            # int vs float, 0 vs -0.0
        "xg": [0.4, np.nan, 1.1, np.nan],
        "xg_again": [0.4, np.nan, 1.1, np.nan],          # same blanks
        "xg_fuller": [0.4, 0.0, 1.1, np.nan],            # same where both are filled, one blank fewer
    })
    assert fb_mod.identical_columns(df) == ["shots_float", "xg_again"]


def test_adding_rows_never_takes_a_column_away():
    """The fixture rows are built from the played rows plus the unplayed ones. A
    column the training frame keeps must survive that build: on 2026-12-04 the
    training frame held odds_AvgH and the fixture rows held odds_PSH."""
    played = _noisy_frame(seed=1)
    kept_on_played = set(played.columns) - set(fb_mod.identical_columns(played))
    fixtures = pd.DataFrame({c: [np.nan] * 19 for c in played.columns if c != "name"}).assign(name="x")
    for extra in (fixtures, played.sample(500, random_state=3), _noisy_frame(n=40, seed=9)):
        combined = pd.concat([played, extra], ignore_index=True)
        kept = set(combined.columns) - set(fb_mod.identical_columns(combined))
        assert kept_on_played <= kept


# ---- the served rows follow the frame, whoever rebuilt it -------------------

_fixtures_without_a_row = fb_mod.fixtures_without_a_row   # the rule itself: the `files` fixture stands it down


@pytest.fixture
def files(tmp_path, monkeypatch):
    """The frame, the served rows and predictions.json in a temp folder, each
    written `hours_ago` hours ago by ``touch(name, hours_ago)``."""
    import os
    import time

    from scripts.pipeline import run_full_pipeline as rfp

    import features.european_congestion as cups

    paths = {
        "frame": tmp_path / "features" / "features_serie_a.parquet",
        "rows": tmp_path / "features" / "upcoming_features_serie_a.parquet",
        "predictions": tmp_path / "upcoming" / "predictions.json",
        "european": tmp_path / "parsed" / "european_matches.json",
        "coppa": tmp_path / "parsed" / "coppa_italia_matches.json",
        "model_1x2": tmp_path / "models" / "universal" / "catboost_no_odds.cbm",
        "model_ou": tmp_path / "models" / "universal" / "over_under" / "ou_2_5_catboost_latest.cbm",
        "quantiles": tmp_path / "models" / "universal" / "feature_quantiles.json",
    }
    monkeypatch.setattr(fb_mod, "features_path", lambda league=None: paths["frame"])
    monkeypatch.setattr(fb_mod, "upcoming_features_path", lambda league: paths["rows"])
    monkeypatch.setattr(cups, "EUROPEAN_PATH", paths["european"])
    monkeypatch.setattr(cups, "COPPA_PATH", paths["coppa"])
    monkeypatch.setattr(rfp, "DATA_DIR", tmp_path)
    # the frame here is a file with a date, not a parquet with a signature:
    # whether it is behind its CODE is the tests' to say (default: it is not)
    monkeypatch.setattr(rfp, "_frame_behind_its_code", lambda frame: "")
    # ... and so is whether the calendar lists a fixture the rows lack (default:
    # it does not; the files here are dates, and the live calendar is not theirs)
    monkeypatch.setattr(fb_mod, "fixtures_without_a_row", lambda league="serie_a", now=None: [])

    def touch(name: str, hours_ago: float, built_by: str | None = "today") -> None:
        path = paths[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        if name == "rows":
            # the one file whose CONTENT the rule reads: the code that built it
            rows = pd.DataFrame({"match_id": ["2026-12-13_Inter_Torino", "2026-12-13_Lazio_Roma"]})
            if built_by is not None:
                rows["built_by"] = fb_mod.feature_code_signature() if built_by == "today" else built_by
            rows.to_parquet(path, index=False)
        else:
            path.write_text("{}")
        stamp = time.time() - hours_ago * 3600
        os.utime(path, (stamp, stamp))

    return touch


def test_the_served_rows_are_stale_the_moment_the_frame_is_rewritten(files):
    """The settlement job rebuilt the frame at 16:44 with the day's last result
    and every prediction until the next day was served from the 14:32 rows: the
    rule was "the run that asks rebuilt the frame itself, or the rows are a day old"."""
    assert fb_mod.upcoming_rows_stale("serie_a") == "no served rows on file"
    files("frame", hours_ago=5)
    files("rows", hours_ago=3)
    assert fb_mod.upcoming_rows_stale("serie_a") is None  # built after the frame, today
    files("frame", hours_ago=1)  # a result was ingested: by this run or any other
    assert fb_mod.upcoming_rows_stale("serie_a") == "the frame has been rebuilt since"
    files("frame", hours_ago=40)
    files("rows", hours_ago=30)
    assert fb_mod.upcoming_rows_stale("serie_a") == "built 30h ago (limit 24h)"
    assert fb_mod.upcoming_rows_stale("serie_a", max_age_hours=48) is None


def test_rows_built_by_earlier_feature_code_are_stale(files, tmp_path, caplog):
    """The feature modules are a source like the frame. The matchweek fix of
    2026-12-06 was on disk at noon and every fixture was still served the rows
    of the code before it: nothing but a result or the clock asked for a rebuild."""
    files("frame", hours_ago=5)
    files("rows", hours_ago=3)
    assert fb_mod.upcoming_rows_stale("serie_a") is None
    files("rows", hours_ago=3, built_by="0123456789ab")  # a feature module was edited since
    assert fb_mod.upcoming_rows_stale("serie_a") == "built by earlier feature code"
    files("rows", hours_ago=3, built_by=None)  # written before rows were signed
    assert fb_mod.upcoming_rows_stale("serie_a") == "built by earlier feature code"
    # a file nobody can read is not vouched for either, and the log says which file
    rows = tmp_path / "features" / "upcoming_features_serie_a.parquet"
    rows.write_text("{}")
    with caplog.at_level("WARNING"):
        assert fb_mod.upcoming_rows_stale("serie_a") == "built by earlier feature code"
    assert "upcoming_features_serie_a.parquet cannot be read for its code signature" in caplog.text


def test_a_build_signs_its_rows_and_hands_the_calendars_matchweek_on(monkeypatch, tmp_path):
    """So the rule above stands down after ONE rebuild (unsigned rows would be
    asked for again at every five-minute tick), and the fixture is built on the
    matchweek its calendar gives, not on one counted here."""
    import scraper.weather as weather

    from scripts.utils import match_timing

    out = tmp_path / "features" / "upcoming_features_serie_a.parquet"
    monkeypatch.setattr(fb_mod, "upcoming_features_path", lambda league: out)
    monkeypatch.setattr(fb_mod, "features_path", lambda league=None: tmp_path / "features" / "features_serie_a.parquet")
    monkeypatch.setattr(match_timing, "_load_sofascore_fixtures", lambda now, horizon_days=10: [
        {"home_team": "Milan", "away_team": "Parma", "date": "2026-12-06", "league": "serie_a", "matchweek": 14},
        {"home_team": "Udinese", "away_team": "Frosinone", "date": "2026-12-11", "league": "serie_a", "matchweek": 15},
    ])
    monkeypatch.setattr(weather, "fetch_forecast_weather_for_fixtures", lambda fx, now=None: None)
    played = pd.DataFrame({"home_team": ["Inter"], "away_team": ["Roma"], "match_date": pd.to_datetime(["2026-12-05"]),
                           "season": ["2026-2027"], "home_score": [1.0], "away_score": [0.0], "matchweek": [14]})
    monkeypatch.setattr(fb_mod, "_load_historical_matches", lambda league: played)
    asked = []

    def pipeline(fixtures, league="serie_a", historical=None):
        asked.append(fixtures.copy())
        return pd.DataFrame({"match_id": ["2026-12-06_Milan_Parma", "2026-12-11_Udinese_Frosinone"],
                             "home_team": fixtures["home_team"].to_numpy(),
                             "away_team": fixtures["away_team"].to_numpy(),
                             "match_date": fixtures["match_date"].to_numpy(), "home_elo": [1600.0, 1500.0]})

    monkeypatch.setattr(fb_mod, "build_upcoming_features", pipeline)
    monkeypatch.setattr(fb_mod, "archive_served_rows", lambda *a, **k: 0)
    assert fb_mod.build_upcoming_feature_rows() == {"serie_a": 2}
    assert asked[0]["matchweek"].tolist() == [14, 15]
    rows = pd.read_parquet(out)
    assert set(rows["built_by"]) == {fb_mod.feature_code_signature()}
    assert fb_mod._rows_built_by(out) == fb_mod.feature_code_signature()
    assert fb_mod.upcoming_rows_stale("serie_a") is None


def test_the_served_rows_are_stale_when_a_cup_tie_is_listed_or_played(files):
    """A fixture row counts the cup nights before it, and no result of the
    league has to land for one to be drawn, moved or played."""
    files("frame", hours_ago=6)
    files("european", hours_ago=5)
    files("coppa", hours_ago=5)
    files("rows", hours_ago=3)
    assert fb_mod.upcoming_rows_stale("serie_a") is None
    files("coppa", hours_ago=1)  # the draw for the next round
    assert fb_mod.upcoming_rows_stale("serie_a") == "a cup match has been listed or played since"
    files("rows", hours_ago=0)
    assert fb_mod.upcoming_rows_stale("serie_a") is None


def _calendar(monkeypatch, *fixtures):
    from scripts.utils import match_timing

    listed = [{"home_team": h, "away_team": a, "date": day, "league": league} for h, a, day, league in fixtures]
    monkeypatch.setattr(match_timing, "_load_sofascore_fixtures", lambda now, **k: list(listed))


def _rows_for(tmp_path, *fixtures):
    path = tmp_path / "features" / "upcoming_features_serie_a.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "home_team": [h for h, _, _ in fixtures], "away_team": [a for _, a, _ in fixtures],
        "match_date": pd.to_datetime([day for _, _, day in fixtures]),
        "built_by": fb_mod.feature_code_signature(),
    }).to_parquet(path, index=False)
    return path


def test_the_served_rows_are_stale_when_a_fixture_has_come_inside_the_horizon(files, monkeypatch, tmp_path):
    """The rows are built for the next ten days as of the build, and the
    horizon moves with the clock. The engine put a row together itself for a
    fixture that came inside it between two builds; it has none now, so the
    calendar is a source of the rows like the frame."""
    monkeypatch.setattr(fb_mod, "fixtures_without_a_row", _fixtures_without_a_row)
    files("frame", hours_ago=5)
    _rows_for(tmp_path, ("Inter", "Torino", "2026-12-13"), ("Lazio", "Roma", "2026-12-14"))

    _calendar(monkeypatch, ("Inter", "Torino", "2026-12-13", "serie_a"), ("Lazio", "Roma", "2026-12-14", "serie_a"))
    assert fb_mod.fixtures_without_a_row() == [] and fb_mod.upcoming_rows_stale("serie_a") is None

    _calendar(monkeypatch, ("Inter", "Torino", "2026-12-13", "serie_a"), ("Lazio", "Roma", "2026-12-14", "serie_a"),
              ("Milan", "Como", "2026-12-16", "serie_a"))
    assert fb_mod.fixtures_without_a_row() == ["Milan vs Como"]
    assert fb_mod.upcoming_rows_stale("serie_a") == "1 fixture(s) inside the horizon have no row (Milan vs Como)"

    # another league's fixture is not this file's to hold
    _calendar(monkeypatch, ("Inter", "Torino", "2026-12-13", "serie_a"), ("Arsenal", "Chelsea", "2026-12-13", "premier_league"))
    assert fb_mod.upcoming_rows_stale("serie_a") is None
    # the same two clubs on another day are another fixture; the return leg is another too
    _calendar(monkeypatch, ("Inter", "Torino", "2026-12-20", "serie_a"), ("Roma", "Lazio", "2026-12-14", "serie_a"))
    assert fb_mod.fixtures_without_a_row() == ["Inter vs Torino", "Roma vs Lazio"]
    # a break in the calendar, or one nobody can read, names nobody
    _calendar(monkeypatch)
    assert fb_mod.fixtures_without_a_row() == [] and fb_mod.upcoming_rows_stale("serie_a") is None


def test_rows_that_do_not_say_whose_they_are_hold_no_fixture(files, monkeypatch, tmp_path):
    monkeypatch.setattr(fb_mod, "fixtures_without_a_row", _fixtures_without_a_row)
    _calendar(monkeypatch, ("Inter", "Torino", "2026-12-13", "serie_a"))
    assert fb_mod.fixtures_without_a_row() == ["Inter vs Torino"]                      # no file
    files("rows", hours_ago=1)                                                         # match_id and nothing else
    assert fb_mod.fixtures_without_a_row() == ["Inter vs Torino"]
    (tmp_path / "features" / "upcoming_features_serie_a.parquet").write_text("{half a file")
    assert fb_mod.fixtures_without_a_row() == ["Inter vs Torino"]


def test_the_engine_finds_a_row_by_the_key_the_stale_rule_counts_it_by():
    """One definition: "the rows hold this fixture" cannot mean one thing to
    the rule that rebuilds them and another to the engine that reads them."""
    for home, away, day in (("Inter", "Torino", "2026-12-13"), ("Inter", "Torino", pd.Timestamp("2026-12-13T19:45:00Z")),
                            ("Inter", "Torino", None), ("Inter", "Torino", "soon"), ("Inter", "Torino", pd.NaT)):
        assert eng.FixtureRows._key(home, away, day) == fb_mod.fixture_row_key(home, away, day)
    assert fb_mod.fixture_row_key("Inter", "Torino", pd.Timestamp("2026-12-13T19:45:00Z")) == ("Inter", "Torino", "2026-12-13")
    assert fb_mod.fixture_row_key("Inter", "Torino", None) is None and fb_mod.fixture_row_key("Inter", "Torino", pd.NaT) is None


def test_a_fixture_inside_the_horizon_gets_its_row_and_then_its_prediction(files, follow, monkeypatch):
    """Through the five-minute follow: nothing else is behind, and the fixture
    is built and predicted without waiting for the rows to turn a day old."""
    call, done = follow
    files("frame", hours_ago=6)
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    assert call()["predictions"] == 0 and done == []

    missing = ["Milan vs Como"]
    monkeypatch.setattr(fb_mod, "fixtures_without_a_row", lambda league="serie_a", now=None: list(missing))
    real_build = fb_mod.build_upcoming_feature_rows

    def build(leagues=None):
        missing.clear()                      # the build makes the row
        return real_build(leagues)

    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", build)
    out = call()
    assert done == ["rows", "predictions", "goals"] and "error" not in out

    # a fixture the build cannot make a row for is said, and not tried at every tick
    done.clear()
    missing.append("Milan vs Como")
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", real_build)
    out = call()
    assert done[0] == "rows" and "Milan vs Como" in out["error"]
    done.clear()
    assert "waiting" in call() and "rows" not in done


def test_only_stale_rows_are_built_again(files, monkeypatch):
    built = []
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: built.append(leagues) or {"serie_a": 10})
    files("frame", hours_ago=5)
    files("rows", hours_ago=3)
    assert fb_mod.refresh_upcoming_feature_rows() == {} and built == []
    files("frame", hours_ago=1)
    assert fb_mod.refresh_upcoming_feature_rows() == {"serie_a": 10} and built == [["serie_a"]]


@pytest.fixture
def follow(files, monkeypatch):
    """predictions_follow_the_frame with the three writers stubbed; returns (call, log)."""
    from scripts.models import over_under_model
    from scripts.pipeline import run_full_pipeline as rfp
    from scripts.prediction import ensemble_prediction_engine

    done: list[str] = []

    def rebuild_rows(leagues=None):
        done.append("rows")
        files("rows", hours_ago=0)
        return {"serie_a": 10}

    def predict(use_ensemble=True):
        done.append("predictions")
        files("predictions", hours_ago=0)
        return {"predictions": [{}] * 10}

    from scripts.utils import match_timing

    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", rebuild_rows)
    monkeypatch.setattr(ensemble_prediction_engine, "run_ensemble_predictions", predict)
    monkeypatch.setattr(over_under_model, "refresh_from_predictions", lambda: done.append("goals") or 10)
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: 10)  # a matchweek inside the horizon
    return rfp.predictions_follow_the_frame, done


def test_a_rebuilt_frame_is_followed_by_the_rows_and_then_both_prediction_files(files, follow):
    call, done = follow
    files("frame", hours_ago=6)
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    assert call() == {"upcoming_features_built": {}, "predictions": 0, "goal_predictions": 0} and done == []

    files("frame", hours_ago=1)  # the settlement job ingested a result
    out = call()
    assert done == ["rows", "predictions", "goals"]  # the engine archives what it writes, itself
    assert out == {"upcoming_features_built": {"serie_a": 10}, "predictions": 10, "goal_predictions": 10}

    done.clear()
    assert call()["predictions"] == 0 and done == []  # nothing is behind any more


def test_rows_somebody_else_rebuilt_still_get_their_predictions(files, follow):
    """Keyed on the files: the rows were built by another run and the
    predictions on file are from before them."""
    call, done = follow
    files("frame", hours_ago=6)
    files("predictions", hours_ago=4)
    files("rows", hours_ago=1)
    assert call()["predictions"] == 10 and done == ["predictions", "goals"]


def test_a_released_model_is_followed_by_both_prediction_files(files, follow):
    """The predictions are made from the rows AND the models. Only the rows
    counted, so a release was followed by whoever remembered to run the engine
    (the retrain did, on rows of before the frame it had just rebuilt)."""
    call, done = follow
    files("frame", hours_ago=6)
    files("rows", hours_ago=5)
    files("model_1x2", hours_ago=4.5)
    files("model_ou", hours_ago=4.5)
    files("predictions", hours_ago=4)
    assert call()["predictions"] == 0 and done == []

    files("model_ou", hours_ago=1)  # the matchweek retrain promoted O/U 2.5
    out = call()
    assert done == ["predictions", "goals"]  # the rows stand: only what the model feeds is made again
    assert out["predictions"] == 10 and out["goal_predictions"] == 10

    done.clear()
    assert call()["predictions"] == 0 and done == []


def test_a_file_the_engine_writes_beside_the_models_is_not_a_release(files, follow):
    """feature_quantiles.json lives in the models folder and is written by
    every prediction run: as a source it would put the predictions behind
    themselves."""
    call, done = follow
    files("frame", hours_ago=6)
    files("rows", hours_ago=5)
    files("model_1x2", hours_ago=5)
    files("predictions", hours_ago=4)
    files("quantiles", hours_ago=1)
    assert call()["predictions"] == 0 and done == []


def test_a_release_the_engine_cannot_serve_waits_like_any_other(files, follow, monkeypatch):
    from scripts.prediction import ensemble_prediction_engine

    call, done = follow
    tries = []
    monkeypatch.setattr(ensemble_prediction_engine, "run_ensemble_predictions", lambda use_ensemble=True: tries.append(1) or {})
    files("frame", hours_ago=6)
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("model_1x2", hours_ago=1)
    assert call()["error"] == "the prediction run wrote no predictions.json" and "goals" not in done
    _later(monkeypatch, 5)
    out = call()
    assert tries == [1] and "a model has been released since" in out["waiting"]
    files("model_1x2", hours_ago=0)  # another release: tried at once
    call()
    assert tries == [1, 1]


def test_a_frame_of_earlier_code_is_built_again_by_the_follow_whatever_the_calendar(files, follow, monkeypatch, caplog):
    """Only the incremental run built a frame again for its code, and no
    scheduled job is an incremental run. After a change under features/ the
    replay and the served-vs-trained check waited for the next result to be
    ingested (two weeks, in a winter break) and said OK meanwhile. The follow
    runs every five minutes with the settlement job."""
    import logging

    import features.build as fb
    from scripts.pipeline import run_full_pipeline as rfp
    from scripts.utils import match_timing

    call, done = follow
    behind = {"why": "built by earlier feature code"}
    monkeypatch.setattr(rfp, "_frame_behind_its_code", lambda frame: behind["why"])

    def build():
        done.append("frame")
        files("frame", hours_ago=0)
        behind["why"] = ""

    monkeypatch.setattr(fb, "build_features", build)
    monkeypatch.setattr(fb, "feature_code_on_disk", lambda: "0123456789ab")
    files("frame", hours_ago=6)
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    out = call()
    assert done == ["frame", "rows", "predictions", "goals"]      # and what the new frame leaves behind follows it
    assert out["frame_rebuilt"] == "built by earlier feature code" and "frame_error" not in out

    # a break in the calendar: no fixture to serve, and the frame is still built
    done.clear()
    behind["why"] = "built by code nobody signed"
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: 0)
    out = call()
    assert done == ["frame"] and out["frame_rebuilt"] == "built by code nobody signed" and "idle" in out

    # a build that raises leaves it behind: said once, tried again after FOLLOW_RETRY_MIN, not at every tick
    done.clear()
    behind["why"] = "built by earlier feature code"

    def broken():
        done.append("frame")
        raise RuntimeError("matches.parquet unreadable")

    monkeypatch.setattr(fb, "build_features", broken)
    with caplog.at_level(logging.WARNING):
        out = call()
    assert done == ["frame"] and "RuntimeError: matches.parquet unreadable" in out["frame_error"]
    assert "Training frame not brought up to its feature code" in caplog.text
    out = call()                                                  # five minutes later
    assert done == ["frame"] and "frame_waiting" in out
    _later(monkeypatch, rfp.FOLLOW_RETRY_MIN + 1)
    call()
    assert done == ["frame", "frame"]
    # another change to the code is another input: tried at once
    monkeypatch.setattr(fb, "feature_code_on_disk", lambda: "ba9876543210")
    _later(monkeypatch, rfp.FOLLOW_RETRY_MIN + 2)
    call()
    assert done == ["frame", "frame", "frame"]


def test_a_break_in_the_calendar_leaves_nothing_behind(files, follow, monkeypatch, caplog):
    """20 December to 2 January is thirteen days and the horizon is ten: after
    the last result of the year the frame is rebuilt, the rows cannot be (there
    is no fixture to build one for) and every half hour said "fixture rows
    still behind after a rebuild". Nothing is behind: there is nothing to serve."""
    import logging

    from scripts.utils import match_timing

    call, done = follow
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: 0)
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: done.append("rows") or {})
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("frame", hours_ago=1)
    files("model_1x2", hours_ago=1)
    with caplog.at_level(logging.WARNING):
        out = call()
    assert out == {"upcoming_features_built": {}, "predictions": 0, "goal_predictions": 0,
                   "idle": "no fixture inside the serving horizon"}
    assert done == [] and not caplog.records


def test_a_calendar_nobody_can_read_is_not_a_break(files, follow, monkeypatch):
    """None is not 0: with no calendar the build is still asked, and says what
    it could not do."""
    from scripts.utils import match_timing

    call, done = follow
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: None)
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: done.append("rows") or {})
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("frame", hours_ago=1)
    out = call()
    assert done == ["rows"] and "fixture rows still behind" in out["error"]


def test_fixtures_due_counts_the_calendar_inside_the_horizon(tmp_path, monkeypatch):
    import json
    from datetime import datetime

    from scripts.utils import match_timing

    def fixture(day: str, home: str, away: str) -> dict:
        return {"startTimestamp": datetime.fromisoformat(f"{day}T19:45:00+00:00").timestamp(),
                "homeTeam": {"name": home}, "awayTeam": {"name": away}}

    def at(day: str) -> datetime:
        return datetime.fromisoformat(f"{day}T12:00:00+00:00")

    calendar = tmp_path / "fixtures_2026_2027.json"
    calendar.write_text(json.dumps([
        fixture("2026-12-19", "Inter", "Lecce"), fixture("2026-12-20", "Roma", "Genoa"),
        fixture("2027-01-02", "Milan", "Torino"),
    ]))
    monkeypatch.setattr(match_timing, "_sofascore_fixture_files", lambda: [(calendar, "serie_a")])

    assert match_timing.fixtures_due(now=at("2026-12-15")) == 2
    assert match_timing.fixtures_due(now=at("2026-12-21")) == 0  # the winter break: thirteen days, horizon ten
    assert match_timing.fixtures_due(now=at("2026-12-24")) == 1
    assert match_timing.fixtures_due(league="premier_league", now=at("2026-12-15")) is None  # no calendar of that league
    calendar.write_text("not json")
    assert match_timing.fixtures_due(now=at("2026-12-15")) is None
    calendar.unlink()
    assert match_timing.fixtures_due(now=at("2026-12-15")) is None


def _later(monkeypatch, minutes: float) -> None:
    """Move the pipeline module's clock forward."""
    from datetime import UTC, datetime, timedelta

    from scripts.pipeline import run_full_pipeline as rfp

    at = datetime.now(UTC) + timedelta(minutes=minutes)
    monkeypatch.setattr(rfp, "now_utc", lambda: at)


def test_a_prediction_run_that_fails_is_said_once_and_waits_before_it_is_tried_again(files, follow, monkeypatch, caplog):
    """The job that asks runs every five minutes. A run that raised left
    predictions.json older than the rows, so every tick archived the file and
    started the whole engine again, for as long as it kept failing."""
    import logging

    from scripts.prediction import ensemble_prediction_engine

    call, done = follow
    tries = []

    def broken(use_ensemble=True):
        tries.append(1)
        raise RuntimeError("model file unreadable")

    monkeypatch.setattr(ensemble_prediction_engine, "run_ensemble_predictions", broken)
    files("frame", hours_ago=6)
    files("predictions", hours_ago=4)
    files("rows", hours_ago=1)
    with caplog.at_level(logging.WARNING):
        out = call()
    assert out["error"] == "RuntimeError: model file unreadable" and "goals" not in done
    assert "predictions not refreshed" in caplog.text and tries == [1]

    # five minutes later, the same rows: not tried, and it says so
    _later(monkeypatch, 5)
    out = call()
    assert tries == [1] and "error" not in out and "predictions" in out["waiting"]
    assert "goals" not in done
    # half an hour later it is
    _later(monkeypatch, 31)
    assert call()["error"] == "RuntimeError: model file unreadable" and tries == [1, 1]
    # ... and at once when the rows it failed on are replaced by new ones
    _later(monkeypatch, 33)
    files("rows", hours_ago=0)
    call()
    assert tries == [1, 1, 1]

    # a run that works clears the wait: the next rebuild is followed immediately
    monkeypatch.setattr(ensemble_prediction_engine, "run_ensemble_predictions",
                        lambda use_ensemble=True: files("predictions", hours_ago=0) or {"predictions": [{}] * 3})
    _later(monkeypatch, 70)
    out = call()
    assert out["predictions"] == 3 and out["goal_predictions"] == 10 and "error" not in out


def test_a_prediction_run_that_writes_nothing_does_not_re_stamp_the_goals_file(files, follow, monkeypatch):
    """The engine returns without writing when it has no fixture to predict.
    goal_predictions.json is made FROM predictions.json: refreshing it then
    stamped the old numbers as new, at every tick."""
    from scripts.prediction import ensemble_prediction_engine

    call, done = follow
    monkeypatch.setattr(ensemble_prediction_engine, "run_ensemble_predictions", lambda use_ensemble=True: {})
    files("frame", hours_ago=6)
    files("predictions", hours_ago=4)
    files("rows", hours_ago=1)
    out = call()
    assert out["error"] == "the prediction run wrote no predictions.json"
    assert out["goal_predictions"] == 0 and "goals" not in done


def test_an_incremental_run_counts_a_refresh_only_when_the_engine_wrote_predictions(monkeypatch):
    """The incremental run set `predictions_updated` and made the goals file
    again whatever the engine handed back: with an engine that scores a
    fixture on its own row or not at all, "nothing" is an answer it gives."""
    from scripts.pipeline import run_full_pipeline as rfp
    from scripts.prediction import ensemble_prediction_engine

    goals: list[str] = []
    said: list[str] = []
    monkeypatch.setattr(rfp, "_goal_predictions_follow", lambda context: goals.append(context) or 10)
    monkeypatch.setattr(rfp.log, "error", lambda *a, **k: said.append("error"))
    monkeypatch.setattr(rfp.log, "warning", lambda *a, **k: said.append("warning"))

    def engine_answers(result):
        monkeypatch.setattr(ensemble_prediction_engine, "run_ensemble_predictions", lambda: result)
        summary: dict = {"errors": [], "predictions_updated": False}
        return rfp._predict_again(summary, "incremental refresh"), summary

    made, summary = engine_answers({"predictions": [{"match": "Inter vs Torino"}]})
    assert made == [{"match": "Inter vs Torino"}]
    assert summary == {"errors": [], "predictions_updated": True} and goals == ["incremental refresh"]

    assert said == []

    # no model loaded, or no fixture with a row: the file on disk is the run before's
    made, summary = engine_answers({})
    assert made == [] and summary == {"errors": ["Predictions: the run wrote none"], "predictions_updated": False}
    assert goals == ["incremental refresh"]                  # the goals file is not made again from it
    assert said == ["error"]

    # a break in the calendar: nothing is owed and nothing is wrong
    made, summary = engine_answers({"idle": ensemble_prediction_engine.IDLE_NO_FIXTURE})
    assert made == [] and summary == {"errors": [], "predictions_updated": False}
    assert goals == ["incremental refresh"] and said == ["error"]


def test_a_rows_build_that_leaves_the_rows_behind_waits_before_it_is_tried_again(files, follow, monkeypatch):
    """A build that raises for a league is caught inside the builder and
    writes nothing: the rows stayed stale and every five-minute tick spent a
    minute, and a weather forecast per fixture, building them again."""
    call, done = follow
    builds = []
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: builds.append(1) or {})
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("frame", hours_ago=1)
    out = call()
    assert builds == [1] and out["error"] == "fixture rows still behind after a rebuild: the frame has been rebuilt since"
    assert out["predictions"] == 0 and done == []      # predictions are not behind the rows on file

    _later(monkeypatch, 5)
    out = call()
    assert builds == [1] and "fixture rows" in out["waiting"] and "error" not in out
    _later(monkeypatch, 31)
    call()
    assert builds == [1, 1]
    # a frame rebuilt again is a new input: tried at once
    _later(monkeypatch, 33)
    files("frame", hours_ago=0)
    call()
    assert builds == [1, 1, 1]


def test_a_step_left_behind_is_forgotten_once_its_file_is_brought_up_by_anybody(files, follow, monkeypatch):
    """The state file is the retry clock AND what the health check reads. A
    mark was cleared only by the follow's own successful try: rows a full run
    built in the meantime left "the fixture rows are behind" on file for good."""
    import json

    call, done = follow
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: {})
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("frame", hours_ago=1)
    call()
    state = tmp_state(files)
    kept = json.loads(state.read_text())
    assert set(kept) == {"rows"} and kept["rows"]["why"] == "the frame has been rebuilt since"

    # somebody else (the morning run) builds the rows and the predictions
    files("rows", hours_ago=0.2)
    files("predictions", hours_ago=0.1)
    _later(monkeypatch, 5)
    out = call()
    assert "error" not in out and "waiting" not in out
    assert json.loads(state.read_text()) == {}


def test_a_break_in_the_calendar_forgets_what_was_left_behind(files, follow, monkeypatch):
    """With no fixture inside the horizon nothing is behind: a mark of the
    last matchweek would be a warning for the whole winter break."""
    import json

    from scripts.utils import match_timing

    call, done = follow
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: {})
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("frame", hours_ago=1)
    call()
    assert "rows" in json.loads(tmp_state(files).read_text())
    monkeypatch.setattr(match_timing, "fixtures_due", lambda *a, **k: 0)
    assert call()["idle"]
    assert json.loads(tmp_state(files).read_text()) == {}


def tmp_state(files):
    """The follow's state file in the `files` fixture's folder."""
    from scripts.pipeline import run_full_pipeline as rfp

    return rfp._follow_state_path()


def test_the_health_check_names_a_served_file_a_rebuild_left_behind(files, follow, monkeypatch):
    """The engine scores a fixture on its own row or not at all, and a run
    that can score nothing writes no file: the last predictions.json stays on
    disk and every check that reads it finds a healthy file. The follow's own
    record of what it could not bring up is the one place that knows."""
    from scripts.pipeline import health_check as hc
    from scripts.pipeline import run_full_pipeline as rfp

    monkeypatch.setattr(hc, "DATA_DIR", rfp.DATA_DIR)
    assert hc.check_served_follow()["status"] == "OK"          # no state file yet

    call, done = follow
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows", lambda leagues=None: {})
    files("rows", hours_ago=5)
    files("predictions", hours_ago=4)
    files("frame", hours_ago=1)
    call()                                                     # the real writer of the state the check reads
    said = hc.check_served_follow()
    assert said["status"] == "WARNING" and set(said["behind"]) == {"rows"}
    assert "the fixture rows: the frame has been rebuilt since" in said["detail"]

    # ... and it is quiet again once the rows are up
    monkeypatch.setattr(fb_mod, "build_upcoming_feature_rows",
                        lambda leagues=None: files("rows", hours_ago=0) or {"serie_a": 10})
    _later(monkeypatch, 31)
    call()
    assert hc.check_served_follow() == {"status": "OK", "behind": {},
                                        "detail": "no rebuild has left a served file behind"}


def test_a_follow_state_nobody_can_read_is_said_not_taken_for_nothing_behind(files, monkeypatch):
    from scripts.pipeline import health_check as hc
    from scripts.pipeline import run_full_pipeline as rfp

    monkeypatch.setattr(hc, "DATA_DIR", rfp.DATA_DIR)
    state = rfp._follow_state_path()
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text('{"rows": {"basis": 1.0, "tried_at"')      # cut off mid-write
    said = hc.check_served_follow()
    assert said["status"] == "WARNING" and "could not be read" in said["detail"]
    state.write_text("[]")
    assert hc.check_served_follow()["status"] == "WARNING"


def test_the_settlement_ingest_brings_the_served_rows_up_to_the_frame_even_when_it_ingested_nothing(monkeypatch):
    """Whichever path got to the final whistle first rebuilt the frame; the
    job that follows asks the files, not its own summary."""
    from scripts.data import matchday_updater
    from scripts.pipeline import run_full_pipeline as rfp
    from scripts.pipeline import scheduler

    calls = []
    monkeypatch.setattr(matchday_updater, "run_matchday_update", lambda **kw: {"new_matches_detected": 0})
    monkeypatch.setattr(rfp, "predictions_follow_the_frame", lambda: calls.append(1) or {"predictions": 16})
    result = scheduler.run_post_matchday_ingest()
    assert calls == [1] and result["served"] == {"predictions": 16}

    def broken():
        raise OSError("disk full")

    monkeypatch.setattr(rfp, "predictions_follow_the_frame", broken)
    assert scheduler.run_post_matchday_ingest() == {"new_matches_detected": 0}  # the ingest is still reported
