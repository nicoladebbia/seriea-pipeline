"""build_espn_record.refresh(): the daily ingest, in the order that makes it correct."""
from __future__ import annotations

import pytest

import scraper.espn_archive as ea
import scripts.data.build_espn_record as ber


@pytest.fixture
def stubs(monkeypatch):
    """Every network and disk step replaced; `calls` records the order."""
    calls: list[tuple] = []
    state = {"athletes_fetched": 0, "builds": [{"seasons": 1, "parsed_now": 2, "matches_parquet": {"new_rows": 1}},
                                              {"seasons": 1, "parsed_now": 0, "matches_parquet": {"new_rows": 0}}]}

    def archive_season(client, season, root=None):
        calls.append(("archive", season))
        return {"summaries_fetched": 2}

    def archive_schedules(client, seasons, root=None):
        calls.append(("schedules", tuple(seasons)))
        return {"fetched": 1}

    def archive_athletes(client, ids, root=None):
        calls.append(("athletes", tuple(ids)))
        return {"players": len(ids), "fetched": state["athletes_fetched"], "missing": 0}

    def build(full=False, root=None):
        calls.append(("build", full))
        return dict(state["builds"][min(sum(1 for c in calls if c[0] == "build") - 1, 1)])

    monkeypatch.setattr(ea, "archive_season", archive_season)
    monkeypatch.setattr(ea, "archive_schedules", archive_schedules)
    monkeypatch.setattr(ea, "archive_athletes", archive_athletes)
    monkeypatch.setattr(ea, "_roster_player_ids", lambda root=None: [7, 9])
    monkeypatch.setattr(ber, "build", build)
    return calls, state


def test_fetch_then_parse_then_profiles_and_the_counts_are_the_first_builds(stubs, tmp_path):
    calls, _ = stubs
    out = ber.refresh(season="2026-2027", root=tmp_path, client=object())
    assert calls == [("archive", "2026-2027"), ("schedules", ("2026-2027",)), ("build", False), ("athletes", (7, 9))]
    assert out["source"] == "espn" and out["fetch_error"] is None
    assert out["new_matches"] == 2 and out["matches_added"] == 1


def test_a_new_players_profile_reaches_the_directory_in_the_same_run(stubs, tmp_path):
    calls, state = stubs
    state["athletes_fetched"] = 3
    out = ber.refresh(season="2026-2027", root=tmp_path, client=object())
    assert [c[0] for c in calls] == ["archive", "schedules", "build", "athletes", "build"]
    # the second build parses nothing: the run's counts are still what the first one ingested
    assert out["new_matches"] == 2 and out["matches_added"] == 1


@pytest.mark.parametrize("exc", [ea.EspnRefused, ea.EspnUnavailable])
def test_a_refused_espn_stops_the_fetch_never_the_build(stubs, tmp_path, monkeypatch, exc):
    calls, _ = stubs

    def refused(client, season, root=None):
        calls.append(("archive", season))
        raise exc("HTTP 403")

    monkeypatch.setattr(ea, "archive_season", refused)
    out = ber.refresh(season="2026-2027", root=tmp_path, client=object())
    assert [c[0] for c in calls] == ["archive", "build"], "no further request after a refusal, the build still runs"
    assert out["fetch_error"] == f"{exc.__name__}: HTTP 403"
    assert out["new_matches"] == 2, "what was already on disk is still parsed"
