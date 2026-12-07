"""The refresh skipped wholesale outside the window, and its dates were literals.

Two defects in `scripts/data/refresh_transfers`:

1. `WINDOW_RANGES` was written as ("2026-06-01", "2026-09-05") /
   ("2027-01-01", "2027-02-05") — correct for exactly one season and then
   silently wrong forever, the same annual fuse CLAUDE.md documents for
   season-stamped filenames. The failure mode is the worst kind: a job that
   skips every run while logging that nothing is wrong.

2. Outside the window the whole run exited. Squad MEMBERSHIP is frozen then --
   that is what a closed window means -- but market values and contract dates
   keep moving, and `detect_changes` reports both. Observed 2026-09-07:
   /rosters' "Recent Changes" newest entry was 2026-09-02 (deadline day) while
   the job ran twice a day saying "outside transfer window — skipping".
"""

from __future__ import annotations

from datetime import date

import pytest

from scripts.data import refresh_transfers as rt


class TestWindowIsDerivedNotLiteral:
    def test_summer_and_winter_land_in_the_seasons_own_years(self):
        assert rt._window_ranges("2026-2027") == [
            (date(2026, 6, 1), date(2026, 9, 5)),
            (date(2027, 1, 1), date(2027, 2, 5)),
        ]

    def test_a_later_season_moves_with_it(self):
        """The literal version answered False for every date of this season."""
        assert rt._in_window(date(2030, 7, 15), "2030-2031") is True
        assert rt._in_window(date(2031, 1, 20), "2030-2031") is True
        assert rt._in_window(date(2030, 11, 1), "2030-2031") is False

    def test_deadline_day_slack_is_kept(self):
        assert rt._in_window(date(2026, 9, 5), "2026-2027") is True
        assert rt._in_window(date(2026, 9, 6), "2026-2027") is False

    def test_a_day_is_judged_against_the_season_it_falls_in(self):
        """The season defaulted to the literal "2026-2027": every day from
        6 February 2027 on was outside "the" window, the summer of 2027 and
        each one after it included."""
        from datetime import timedelta

        day = date(2026, 1, 1)
        while day < date(2030, 1, 1):
            month_day = (day.month, day.day)
            expected = (1, 1) <= month_day <= (2, 5) or (6, 1) <= month_day <= (9, 5)
            assert rt._in_window(day) is expected, day
            day += timedelta(days=1)


class TestOffWindowStillTracksSquadChanges:
    @pytest.fixture
    def spy(self, monkeypatch, tmp_path):
        calls: list[str] = []
        monkeypatch.setattr(rt, "_run_change_detection", lambda a: calls.append("changes"))

        import scraper.transfermarkt as tm
        monkeypatch.setattr(tm, "current_league_teams", lambda s, l: {"Inter"})
        monkeypatch.setattr(tm, "scrape_squad_market_values",
                            lambda **k: calls.append("squad") or __import__("pandas").DataFrame())
        for name in ("scrape_transfers", "scrape_rumors"):
            monkeypatch.setattr(tm, name,
                                lambda *a, **k: calls.append("WINDOW_ONLY") or __import__("pandas").DataFrame())
        # Added to the job on 2026-12-05 and, unstubbed, it asked Transfermarkt
        # for the league's managers page from inside this test (twice a suite
        # run) and then tried to touch the live history file.
        monkeypatch.setattr(tm, "refresh_manager_history", lambda league, members=None: calls.append("managers") or {
            "rows": 3906, "fetched": [], "changed": [], "unparsed": [], "unconfirmed": [], "unmapped": [],
            "missing": [], "blocked": False, "error": None, "confirmed": True})

        # The in-window run goes on past the two scrapers above: the rumor
        # history and the Wikipedia cross-check. Left as they were, this test
        # fetched en.wikipedia.org for real and wrote two parquets into the
        # live data/external/transfermarkt/. The history runs for real against
        # tmp_path; the network step is a spy like the rest.
        import scraper.wiki_transfers as wk
        import scripts.data.rumor_history as rh
        monkeypatch.setattr(rh, "TM_DIR", tmp_path)
        monkeypatch.setattr(wk, "WIKI_DIR", tmp_path)
        monkeypatch.setattr(wk, "scrape_wiki_transfers",
                            lambda season, clubs=None: calls.append("WIKI") or __import__("pandas").DataFrame())
        monkeypatch.setattr(wk, "enrich_transfers_with_wiki", lambda season: None)
        return calls

    def _run(self, monkeypatch, today, argv=("--season", "2026-2027")):
        monkeypatch.setattr(rt.sys, "argv", ["refresh_transfers", *argv])

        # Freeze EVERY clock the module reads, not just the one the gate uses:
        # _log() calls datetime.now(UTC).isoformat() on the same name, so a stub
        # that only answers .date() blows up inside the logging, not the branch
        # under test. Return a real datetime and both callers are satisfied.
        import datetime as _dt
        frozen = _dt.datetime(today.year, today.month, today.day, 12, 0,
                              tzinfo=_dt.timezone.utc)

        class _D(_dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return frozen
        monkeypatch.setattr(rt, "datetime", _D)
        return rt.main()

    def test_outside_the_window_the_squad_and_changes_still_run(self, spy, monkeypatch):
        assert self._run(monkeypatch, date(2026, 11, 15)) == 0
        assert "squad" in spy, "squad values froze for four months"
        assert "changes" in spy, "Recent Changes froze at deadline day"
        assert "WINDOW_ONLY" not in spy, "window-only sources must not be scraped off-window"
        assert "WIKI" not in spy, "Wikipedia's window page is closed off-window"
        assert spy.count("managers") == 1, "a manager is sacked in November as easily as in July"

    def test_inside_the_window_everything_runs(self, spy, monkeypatch):
        assert self._run(monkeypatch, date(2026, 7, 1)) == 0
        assert "squad" in spy and "changes" in spy
        assert "WINDOW_ONLY" in spy, "the full run must still fetch transfers + rumors"
        assert "WIKI" in spy, "the full run must still reach the Wikipedia cross-check"
        assert spy.count("managers") == 1

    def test_a_run_with_no_season_works_on_the_one_whose_window_is_open(self, spy, monkeypatch):
        """launchd passes no --season. With the typed default the July 2027 run
        asked for the clubs of 2026-27 and called itself outside the window."""
        import scraper.transfermarkt as tm

        asked: list[str] = []
        monkeypatch.setattr(tm, "current_league_teams", lambda s, l: asked.append(s) or {"Inter"})
        assert self._run(monkeypatch, date(2027, 7, 1), argv=()) == 0
        assert asked == ["2027-2028"]
        assert "WINDOW_ONLY" in spy and "WIKI" in spy, "July is inside the summer window"

    def test_wikipedia_is_still_read_when_transfermarkt_names_no_clubs(self, spy, monkeypatch):
        """The cross-check is the second source: on the day Transfermarkt is
        refused it was handed no clubs and read nothing. The season's clubs are
        on file (the calendar, the match table)."""
        import scraper.transfermarkt as tm
        import scraper.wiki_transfers as wk
        from scripts.utils import match_timing

        handed: list = []
        monkeypatch.setattr(tm, "current_league_teams", lambda s, l: None)
        monkeypatch.setattr(match_timing, "clubs_of_season", lambda season=None, league="serie_a": {"Inter", "Milan"})
        monkeypatch.setattr(
            wk,
            "scrape_wiki_transfers",
            lambda season, clubs=None: handed.append((season, clubs)) or __import__("pandas").DataFrame(),
        )
        assert self._run(monkeypatch, date(2026, 7, 1)) == 0
        assert handed == [("2026-2027", {"Inter", "Milan"})]

    def test_a_run_with_no_season_stays_on_the_season_being_played_in_winter(self, spy, monkeypatch):
        import scraper.transfermarkt as tm

        asked: list[str] = []
        monkeypatch.setattr(tm, "current_league_teams", lambda s, l: asked.append(s) or {"Inter"})
        assert self._run(monkeypatch, date(2028, 1, 20), argv=()) == 0
        assert asked == ["2027-2028"]
        assert "WINDOW_ONLY" in spy, "20 January is inside the winter window"
