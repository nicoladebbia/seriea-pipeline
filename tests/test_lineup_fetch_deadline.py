"""A lineup fetch bounds itself: a deadline, and partial results returned.

Measured 2026-08-30 08:00: a refused source burned its whole retry ladder on
every match (5 matches = 3.5 min), and the scheduler's 180s subprocess kill
then discarded even the sheets that WERE confirmed. Every source's loop stops
at a wall-clock deadline and returns what it has. (The Sofascore loop this was
first written for is gone with that source, 2026-12-05.)
"""

from datetime import UTC, datetime, timedelta


def test_espn_deadline_returns_the_sheets_it_already_has(monkeypatch):
    import scraper.espn_lineups as es
    import scripts.utils.match_timing as mt

    monkeypatch.setattr(mt, "classify_match_window", lambda ct, now=None: "imminent")
    pairs = [("Roma", "Atalanta"), ("Milan", "Parma"), ("Inter", "Torino")]
    odds = {f"{h} vs {a}": {"commence_time": "2026-12-05T19:45:00Z"} for h, a in pairs}

    def side(team: str, where: str) -> dict:
        return {"homeAway": where, "team": {"displayName": team}}

    board = {"events": [{"id": str(i), "competitions": [{"competitors": [side(h, "home"), side(a, "away")]}]}
                        for i, (h, a) in enumerate(pairs)]}

    def roster(team: str) -> dict:
        return {"team": {"displayName": team}, "formation": "4-3-3",
                "roster": [{"starter": True, "athlete": {"displayName": f"{team} {n}"}} for n in range(11)]}

    clock = {"now": datetime(2026, 12, 5, 19, 0, tzinfo=UTC)}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ARG003 - datetime.now's signature
            return clock["now"]

    def get(url, params, timeout=15.0):  # noqa: ARG001
        if url.endswith("/scoreboard"):
            return board
        clock["now"] += timedelta(seconds=100)  # each summary "costs" 100s
        h, a = pairs[int(params["event"])]
        return {"rosters": [roster(h), roster(a)]}

    monkeypatch.setattr(es, "datetime", Clock)
    monkeypatch.setattr(es, "_get", get)
    out = es.fetch_lineups_espn(odds, deadline_sec=150.0)
    # t=0 ok (->100), t=100 ok (->200), t=200 > 150 -> stop with two sheets
    assert sorted(out) == ["Milan vs Parma", "Roma vs Atalanta"]
    assert out["Roma vs Atalanta"]["home_lineup"][0] == "Roma 0"


def test_footballdata_deadline_bounds_the_loop(monkeypatch):
    """Deadline must stop the fd.org loop AND the partial-return log must not crash.

    Pins two things: (a) the 6.5s/match loop stops once the deadline passes,
    (b) the deadline log line references the real accumulator (`confirmed`) —
    the original patch said `len(result)` (NameError swallowed by the caller,
    dropping the whole backup source exactly when its budget ran low).
    Empty odds_data legally bypasses the imminence filter, so the loop runs
    without coupling this test to the team-name normalizers.
    """
    import scraper.footballdata_lineups as fd

    monkeypatch.setenv("FOOTBALLDATA_KEY", "test-key")
    matches = [{"id": i, "utcDate": "2026-08-30T12:00:00Z",
                "homeTeam": {"name": f"H{i}"}, "awayTeam": {"name": f"A{i}"}}
               for i in range(5)]
    monkeypatch.setattr(fd, "_api_get", lambda *a, **k: {"matches": matches})

    seen = []
    real_sleep = fd.time.sleep
    t = {"v": 0.0}
    monkeypatch.setattr(fd.time, "monotonic", lambda: t["v"])

    def fake_sleep(sec):
        seen.append(sec)
        t["v"] += sec

    monkeypatch.setattr(fd.time, "sleep", fake_sleep)
    try:
        result = fd.fetch_lineups_footballdata({}, deadline_sec=10.0)
    finally:
        monkeypatch.setattr(fd.time, "sleep", real_sleep)
    # 6.5s sleep per match: match 0 (t=0->6.5), match 1 (t=6.5->13), then
    # t=13 > 10 -> deadline log fires (must not NameError) -> break.
    assert len(seen) == 2
    assert result == {}  # partial dict returned, no exception propagated
