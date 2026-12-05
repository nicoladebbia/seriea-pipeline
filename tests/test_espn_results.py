"""Settlement results come from ESPN's free scoreboard, in the shape The Odds
API /scores returned, and never cost a credit.

The settlement job fires every five minutes. Until 2026-12 each run with a
"pending" row bought a /scores call (2 credits), and twelve stale `superseded`
rows kept it pending for months. The free plan cannot pay that, and a free
feed deserves a polite client:

  * nothing journaled and past its final whistle -> no request at all;
  * `superseded` is not an unsettled bet and never triggers a request;
  * one request per (league, day), a second apart, four days a call at most;
  * a final already delivered is served from disk;
  * a match ESPN has not finished is asked again on a doubling interval.

Specimens (real ESPN payloads, trimmed): 2026-11-29 has four finished matches,
2026-09-05 has two finished and Roma-Atalanta in the 42nd minute.
"""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import config.leagues as leagues_cfg
import scripts.betting.bet_journal as bet_journal
import scripts.betting.picks as picks
import scripts.data.live_espn as live_espn
import scripts.data.results_fetcher as rf
import scripts.utils.match_timing as mt

FIXTURES = Path(__file__).parent / "fixtures" / "espn"
ODDS_API_SCORES_KEYS = {"id", "commence_time", "completed", "home_team", "away_team", "scores"}


def _board(day: str) -> dict:
    return json.loads((FIXTURES / f"scoreboard_ita1_{day}.json").read_text())


class Espn:
    """The scoreboard endpoint: one board per YYYYMMDD, every request recorded."""

    def __init__(self):
        self.boards: dict[str, dict | None] = {}
        self.requests: list[tuple[str, str]] = []

    def scoreboard(self, slug, date=None):
        self.requests.append((slug, date))
        return self.boards.get(date)


class Journals:
    def __init__(self, folder: Path):
        self.paths = {name: folder / f"{name}_journal.json" for name in ("real", "paper", "picks")}

    def write(self, name: str, *bets: dict) -> None:
        rows = {
            f"{b['date']}_{b['match']}_{i}": {"market": "O/U 2.5", "selection": "OVER 2.5", "status": "pending", **b}
            for i, b in enumerate(bets)
        }
        self.paths[name].write_text(json.dumps({"metadata": {}, "bets": rows}))


@pytest.fixture
def espn(monkeypatch, tmp_path):
    """Results fetcher on tmp journals, a tmp store, a frozen clock and a
    recorded scoreboard. Serie A is the only active league."""
    feed = Espn()
    journals = Journals(tmp_path)
    clock = {"now": datetime(2026, 11, 30, 9, 0, tzinfo=UTC)}
    naps: list[float] = []

    monkeypatch.setattr(live_espn, "_scoreboard", feed.scoreboard)
    monkeypatch.setattr(live_espn, "_get_json", lambda url: pytest.fail(f"real ESPN request: {url}"))
    monkeypatch.setattr(rf, "ESPN_RESULTS_FILE", tmp_path / "cache" / "espn_results.json")
    monkeypatch.setattr(rf, "MATCH_RECORD_FILE", tmp_path / "parsed" / "matches.parquet")  # none unless a test writes one
    monkeypatch.setattr(rf, "now_utc", lambda: clock["now"])
    monkeypatch.setattr(rf.time, "sleep", naps.append)
    monkeypatch.setattr(bet_journal, "JOURNAL_PATH", journals.paths["real"])
    monkeypatch.setattr(bet_journal, "PAPER_JOURNAL_PATH", journals.paths["paper"])
    monkeypatch.setattr(picks, "PICKS_JOURNAL_PATH", journals.paths["picks"])
    monkeypatch.setattr(mt, "DATA_DIR", tmp_path / "data")  # no fixture calendar unless a test writes one
    monkeypatch.setattr(leagues_cfg, "ACTIVE_LEAGUES", ["serie_a"])

    feed.journals, feed.clock, feed.naps, feed.tmp = journals, clock, naps, tmp_path
    return feed


def _calendar(espn, *kickoffs: tuple[str, str, datetime]) -> None:
    path, _league = mt._sofascore_fixture_files()[0]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            [
                {"startTimestamp": int(ko.timestamp()), "homeTeam": {"name": home}, "awayTeam": {"name": away}}
                for home, away, ko in kickoffs
            ]
        )
    )


# ---------------------------------------------------------------------------
# Shape: the grader reads ESPN without knowing it is ESPN
# ---------------------------------------------------------------------------


def test_a_finished_day_parses_into_the_results_the_grader_takes(espn):
    espn.boards["20261129"] = _board("2026-11-29")
    events = live_espn.scores_events("serie_a", "2026-11-29")
    assert espn.requests == [("ita.1", "20261129")]
    assert all(ODDS_API_SCORES_KEYS <= set(e) for e in events)
    assert all(e["completed"] is True and e["_score_source"] == "espn" for e in events)

    results = rf.parse_scores(events)
    assert set(results) == {"Udinese vs Fiorentina", "Sassuolo vs Napoli", "Roma vs Monza", "Como vs Juventus"}
    assert results["Udinese vs Fiorentina"] == {
        "match": "Udinese vs Fiorentina",
        "home_team": "Udinese",
        "away_team": "Fiorentina",
        "home_score": 1,
        "away_score": 0,
        "result": "HOME",
        "total_goals": 1,
        "btts": False,
        "commence_time": "2026-11-29T11:30:00Z",  # the Odds API's own time format
        "day": "2026-11-29",                      # what a bet's date is held to
        "completed": True,
    }
    assert results["Sassuolo vs Napoli"]["result"] == "DRAW" and results["Sassuolo vs Napoli"]["total_goals"] == 0
    # ESPN says "AS Roma"; the journal says "Roma"
    assert (results["Roma vs Monza"]["home_score"], results["Roma vs Monza"]["away_score"]) == (4, 0)


def test_a_match_in_play_is_a_score_but_never_a_result(espn):
    espn.boards["20260905"] = _board("2026-09-05")
    events = {f"{e['home_team']} vs {e['away_team']}": e for e in live_espn.scores_events("serie_a", "20260905")}
    # ESPN says "Internazionale"; the journal says "Inter"
    assert set(events) == {"Fiorentina vs Torino", "Inter vs Napoli", "Roma vs Atalanta"}
    live = events["Roma vs Atalanta"]
    assert live["completed"] is False and live["_espn_status"] == "first_half" and live["_espn_minute"] == 42
    assert live["scores"] == [{"name": "Roma", "score": "0"}, {"name": "Atalanta", "score": "0"}]

    results = rf.parse_scores(list(events.values()))
    assert set(results) == {"Fiorentina vs Torino", "Inter vs Napoli"}
    assert results["Fiorentina vs Torino"]["result"] == "AWAY"
    assert results["Inter vs Napoli"]["btts"] is True and results["Inter vs Napoli"]["total_goals"] == 5


def test_a_match_that_was_called_off_is_neither_a_result_nor_live(espn):
    """No specimen of a postponed match is on disk; the rule is ESPN's own
    `completed` flag on a `post` event, so a `post` without it is nothing."""
    board = _board("2026-11-29")
    status = board["events"][0]["competitions"][0]["status"]["type"]
    status.update(name="STATUS_POSTPONED", completed=False)
    espn.boards["20261129"] = board
    called_off = live_espn.scores_events("serie_a", "2026-11-29")[0]
    assert called_off["completed"] is False and called_off["_espn_status"] is None
    assert "Udinese vs Fiorentina" not in rf.parse_scores([called_off])


def test_a_league_espn_does_not_carry_and_a_silent_espn_are_none_not_empty(espn):
    assert live_espn.scores_events("la_liga", "2026-11-29") is None and espn.requests == []
    assert live_espn.scores_events("serie_a", "2026-11-29") is None  # no board for that day: no answer
    espn.boards["20261129"] = {"events": []}
    assert live_espn.scores_events("serie_a", "2026-11-29") == []  # answered: no match that day


# ---------------------------------------------------------------------------
# Politeness: when a request is made at all
# ---------------------------------------------------------------------------


def test_nothing_journaled_means_no_request_and_no_file(espn):
    assert rf.fetch_scores() == []
    assert espn.requests == [] and not rf.ESPN_RESULTS_FILE.exists()
    assert rf.fetch_and_settle() == {"settled": 0, "message": "No scores available"}
    assert espn.requests == []


def test_a_pending_bet_past_its_final_whistle_asks_its_day_once(espn):
    espn.boards["20261129"] = _board("2026-11-29")
    espn.journals.write("real", {"match": "Como vs Juventus", "date": "2026-11-29", "league": "serie_a"})
    finals = rf.fetch_scores()
    assert espn.requests == [("ita.1", "20261129")]
    assert rf.parse_scores(finals)["Como vs Juventus"]["total_goals"] == 3

    # The pick may settle hours later (player stats land 14h+ after the whistle):
    # the final is served from disk for as long as the bet is pending.
    for minutes in (5, 60, 600):
        espn.clock["now"] += timedelta(minutes=minutes)
        again = rf.fetch_scores()
        assert rf.parse_scores(again)["Como vs Juventus"]["home_score"] == 3
    assert espn.requests == [("ita.1", "20261129")], "a delivered final was asked for again"


def test_a_match_still_being_played_is_not_polled(espn):
    kickoff = datetime(2026, 11, 29, 19, 45, tzinfo=UTC)
    _calendar(espn, ("Como", "Juventus", kickoff))
    espn.boards["20261129"] = _board("2026-11-29")
    espn.journals.write("real", {"match": "Como vs Juventus", "date": "2026-11-29", "league": "serie_a"})

    for minutes in (-30, 0, 45, rf.FINAL_WHISTLE_MIN - 1):
        espn.clock["now"] = kickoff + timedelta(minutes=minutes)
        assert rf.fetch_scores() == [] and espn.requests == [], f"asked at kickoff {minutes:+d} min"
    espn.clock["now"] = kickoff + timedelta(minutes=rf.FINAL_WHISTLE_MIN)
    assert "Como vs Juventus" in rf.parse_scores(rf.fetch_scores())
    assert len(espn.requests) == 1


def test_a_match_the_calendar_does_not_know_is_asked_once_its_day_is_over(espn):
    espn.boards["20261129"] = _board("2026-11-29")
    espn.journals.write("picks", {"match": "Como vs Juventus", "date": "2026-11-29"})  # no league: inferred
    espn.clock["now"] = datetime(2026, 11, 29, 23, 59, tzinfo=UTC)
    assert rf.fetch_scores() == [] and espn.requests == []
    espn.clock["now"] = datetime(2026, 11, 30, 0, 0, tzinfo=UTC)
    assert "Como vs Juventus" in rf.parse_scores(rf.fetch_scores())


def test_a_superseded_entry_is_not_an_unsettled_bet(espn):
    """The mutation this guards: a superseded row counted as awaiting a result.
    Twelve superseded rows from September kept the job polling for months."""
    espn.boards["20261129"] = _board("2026-11-29")
    stale = {"match": "Como vs Juventus", "date": "2026-11-29", "league": "serie_a", "status": "superseded"}
    for journal in ("real", "paper", "picks"):
        espn.journals.write(journal, stale)
    assert rf.fetch_scores() == [] and espn.requests == []
    assert rf.fetch_and_settle()["settled"] == 0 and espn.requests == []
    # the same row as a live bet is what a request is for
    espn.journals.write("paper", {**stale, "status": "pending"})
    assert rf.fetch_scores() and len(espn.requests) == 1


@pytest.mark.parametrize("status", ["won", "lost", "push", "void", "voided", "cancelled"])
def test_a_settled_entry_never_triggers_a_request(espn, status):
    espn.journals.write("real", {"match": "Como vs Juventus", "date": "2026-11-29", "status": status})
    assert rf.fetch_scores() == [] and espn.requests == []


def test_a_league_that_is_not_active_is_never_asked(espn):
    """A paper row on a gated league (Sunderland vs Arsenal sat in the paper
    journal when the Premier League was switched off) must not keep ESPN's
    eng.1 board on a five-minute poll forever."""
    espn.journals.write("paper", {"match": "Sunderland vs Arsenal", "date": "2026-11-29", "league": "premier_league"})
    espn.journals.write("picks", {"match": "Arsenal vs Chelsea", "date": "2026-11-29"})  # inferred: premier_league
    assert rf.fetch_scores() == [] and espn.requests == []


def _record(espn, *rows: tuple[str, str, str, float | None, float | None]) -> None:
    """The match record on disk: (day, home, away, home_score, away_score)."""
    import pandas as pd

    rf.MATCH_RECORD_FILE.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"match_date": pd.Timestamp(day), "kickoff_time": "18:45", "home_team": home, "away_team": away,
         "home_score": hs, "away_score": as_, "league": "serie_a"}
        for day, home, away, hs, as_ in rows
    ]).to_parquet(rf.MATCH_RECORD_FILE)


def test_espn_is_asked_days_from_back_and_no_further(espn):
    espn.boards["20261129"] = _board("2026-11-29")
    espn.journals.write("real", {"match": "Como vs Juventus", "date": "2026-11-29", "league": "serie_a"})
    espn.clock["now"] = datetime(2026, 12, 2, 23, 0, tzinfo=UTC)  # three days on: still inside
    assert rf.fetch_scores(days_from=3) and len(espn.requests) == 1

    espn.clock["now"] = datetime(2026, 12, 3, 0, 30, tzinfo=UTC)  # the day has left the window
    assert rf.fetch_scores(days_from=3) == [], "ESPN's final from outside the window was served"
    espn.journals.write("real", {"match": "Udinese vs Fiorentina", "date": "2026-11-29", "league": "serie_a"})
    rf.ESPN_RESULTS_FILE.unlink()
    assert rf.fetch_scores(days_from=3) == [] and len(espn.requests) == 1, "an orphaned bet re-opened the poll"


def test_a_bet_still_pending_after_the_window_takes_its_final_from_the_match_record(espn):
    """The system was off from 2026-09-30 to 2026-12: 39 journal entries came
    back older than three days and nothing could ever settle them."""
    espn.journals.write("real", {"match": "Lazio vs Milan", "date": "2026-09-12", "league": "serie_a"})
    espn.journals.write("picks", {"match": "Parma vs Genoa", "date": "2026-09-20", "league": "serie_a"},
                        {"match": "Atlantide vs Inter", "date": "2026-09-20", "league": "serie_a"})
    _record(espn, ("2026-03-15", "Lazio", "Milan", 1.0, 0.0),            # last season's meeting
            ("2026-09-12", "Lazio", "Milan", 2.0, 2.0),
            ("2026-09-20", "Parma", "Genoa", 2.0, 1.0),
            ("2026-12-06", "Atlantide", "Inter", None, None))            # not played

    raw = rf.fetch_scores(days_from=3)

    assert espn.requests == [], "an old day is read from disk, never asked of ESPN"
    assert set(raw[0]) >= ODDS_API_SCORES_KEYS
    results = rf.parse_scores(raw)
    assert set(results) == {"Lazio vs Milan", "Parma vs Genoa"}
    lazio = results["Lazio vs Milan"]
    assert (lazio["home_score"], lazio["away_score"], lazio["total_goals"]) == (2, 2, 4)
    assert lazio["day"] == "2026-09-12" and lazio["commence_time"] == "2026-09-12T18:45:00Z"


def test_the_record_gives_a_bet_the_final_of_its_own_day_or_none(espn):
    espn.journals.write("real", {"match": "Lazio vs Milan", "date": "2026-09-12", "league": "serie_a"})
    _record(espn, ("2026-03-15", "Lazio", "Milan", 1.0, 0.0))            # only last season's is on file
    assert rf.fetch_scores(days_from=3) == []

    _record(espn, ("2026-03-15", "Lazio", "Milan", 1.0, 0.0), ("2026-09-13", "Lazio", "Milan", 0.0, 3.0))
    (final,) = rf.fetch_scores(days_from=3)                              # journaled a day off: same match
    assert final["day"] == "2026-09-13" and final["scores"][1] == {"name": "Milan", "score": "3"}


def test_a_final_belongs_to_a_bet_only_on_its_own_day():
    final = {"day": "2026-03-15", "commence_time": "2026-03-15T19:45:00Z"}
    assert bet_journal.result_is_for_bet(final, "2026-03-15")
    assert bet_journal.result_is_for_bet(final, "2026-03-14")            # dated in another timezone
    assert not bet_journal.result_is_for_bet(final, "2026-09-12")        # the same pairing, next season
    assert bet_journal.result_is_for_bet({"commence_time": "2026-03-15T19:45:00Z"}, "2026-03-16")
    assert bet_journal.result_is_for_bet({}, "2026-09-12") and bet_journal.result_is_for_bet(final, None)


def test_days_are_asked_a_second_apart_and_four_a_call_at_most(espn):
    days = [f"2026-11-{d}" for d in (24, 25, 26, 27, 28, 29)]
    for day in days:
        espn.boards[day.replace("-", "")] = {"events": []}  # ESPN answers: nothing final that day
    espn.journals.write("real", *({"match": "Como vs Juventus", "date": day, "league": "serie_a"} for day in days))

    rf.fetch_scores(days_from=7)
    assert [date for _, date in espn.requests] == ["20261124", "20261125", "20261126", "20261127"]
    assert espn.naps == [rf.ESPN_REQUEST_GAP_S] * 3 and rf.ESPN_REQUEST_GAP_S >= 1.0
    rf.fetch_scores(days_from=7)  # the next run takes the days the first one left
    assert [date for _, date in espn.requests[4:]] == ["20261128", "20261129"]


# ---------------------------------------------------------------------------
# A final that is not there yet
# ---------------------------------------------------------------------------


def _roma_atalanta_pending(espn) -> datetime:
    """A bet on the match the 2026-09-05 specimen shows in the 42nd minute,
    with the clock past the point where it should have finished."""
    kickoff = datetime(2026, 9, 5, 18, 45, tzinfo=UTC)
    _calendar(espn, ("Roma", "Atalanta", kickoff))
    espn.boards["20260905"] = _board("2026-09-05")
    espn.journals.write("real", {"match": "Roma vs Atalanta", "date": "2026-09-05", "league": "serie_a"})
    espn.clock["now"] = kickoff + timedelta(minutes=rf.FINAL_WHISTLE_MIN)
    return kickoff


def test_a_final_not_on_espn_yet_is_asked_again_on_a_doubling_interval(espn):
    _roma_atalanta_pending(espn)
    asked_at = []
    start = espn.clock["now"]
    for minute in range(0, 6 * 60, rf.ESPN_RETRY_BASE_MIN):  # the settlement job, every five minutes for six hours
        espn.clock["now"] = start + timedelta(minutes=minute)
        before = len(espn.requests)
        finals = rf.parse_scores(rf.fetch_scores())
        assert "Roma vs Atalanta" not in finals, "a match in play came back as a result"
        assert {"Fiorentina vs Torino", "Inter vs Napoli"} <= set(finals)  # the day's real finals are served meanwhile
        if len(espn.requests) > before:
            asked_at.append(minute)
    assert asked_at == [0, 5, 15, 35, 75, 155, 315], asked_at  # gaps 5, 10, 20, 40, 80, 160
    assert len(espn.requests) == 7, "72 settlement runs made more than 7 requests"


def test_the_backoff_ends_at_a_day_and_ends_when_the_final_lands(espn):
    _roma_atalanta_pending(espn)
    store = {"days": {"serie_a|2026-09-05": {"events": [], "waiting": {"Roma vs Atalanta": 40}}}}
    rf.ESPN_RESULTS_FILE.parent.mkdir(parents=True)
    rf.ESPN_RESULTS_FILE.write_text(json.dumps(store))
    rf.fetch_scores()
    entry = json.loads(rf.ESPN_RESULTS_FILE.read_text())["days"]["serie_a|2026-09-05"]
    wait = datetime.fromisoformat(entry["next_at"]) - espn.clock["now"]
    assert wait == timedelta(minutes=rf.ESPN_RETRY_CAP_MIN) == timedelta(days=1)

    # full time: ESPN marks it completed, the next ask delivers it and the waiting ends
    board = copy.deepcopy(_board("2026-09-05"))
    comp = next(e for e in board["events"] if "Atalanta" in e["name"])["competitions"][0]
    comp["status"]["type"].update(name="STATUS_FULL_TIME", state="post", completed=True)
    espn.boards["20260905"] = board
    espn.clock["now"] += wait
    asked = len(espn.requests)
    assert "Roma vs Atalanta" in rf.parse_scores(rf.fetch_scores()) and len(espn.requests) == asked + 1
    entry = json.loads(rf.ESPN_RESULTS_FILE.read_text())["days"]["serie_a|2026-09-05"]
    assert entry["waiting"] == {} and "next_at" not in entry
    espn.clock["now"] += timedelta(minutes=5)
    rf.fetch_scores()
    assert len(espn.requests) == asked + 1


def test_a_silent_espn_keeps_the_finals_it_already_gave_and_backs_off(espn):
    _roma_atalanta_pending(espn)
    assert len(rf.fetch_scores()) == 2  # the two finals of the day
    espn.boards["20260905"] = None  # 403 / 429 / timeout: no answer
    espn.clock["now"] += timedelta(minutes=5)
    assert len(rf.fetch_scores()) == 2, "an unanswered request wiped the finals on file"
    assert len(espn.requests) == 2
    espn.clock["now"] += timedelta(minutes=9)
    rf.fetch_scores()
    assert len(espn.requests) == 2, "a silent ESPN was asked again inside the backoff"


def test_a_match_that_becomes_due_does_not_wait_for_another_matchs_backoff(espn):
    kickoff = _roma_atalanta_pending(espn)
    late = kickoff + timedelta(hours=2)
    _calendar(espn, ("Roma", "Atalanta", kickoff), ("Milan", "Como", late))
    for _ in range(4):  # Roma-Atalanta is now waiting on a 40-minute interval
        rf.fetch_scores()
        entry = json.loads(rf.ESPN_RESULTS_FILE.read_text())["days"]["serie_a|2026-09-05"]
        espn.clock["now"] = datetime.fromisoformat(entry["next_at"])
    asked = len(espn.requests)
    espn.journals.write(
        "real",
        {"match": "Roma vs Atalanta", "date": "2026-09-05", "league": "serie_a"},
        {"match": "Milan vs Como", "date": "2026-09-05", "league": "serie_a"},
    )
    espn.clock["now"] = late + timedelta(minutes=rf.FINAL_WHISTLE_MIN - 1)
    rf.fetch_scores()
    assert len(espn.requests) == asked + 1  # Roma-Atalanta's own retry, due by now
    espn.clock["now"] += timedelta(minutes=1)  # Milan-Como reaches its whistle inside the new backoff
    rf.fetch_scores()
    assert len(espn.requests) == asked + 2, "a newly finished match waited out another match's backoff"


# ---------------------------------------------------------------------------
# Through the settlement entry point
# ---------------------------------------------------------------------------


def test_fetch_and_settle_hands_espn_finals_to_the_unchanged_grader(espn, monkeypatch):
    espn.boards["20261129"] = _board("2026-11-29")
    espn.journals.write("real", {"match": "Roma vs Monza", "date": "2026-11-29", "league": "serie_a"})
    graded, saved = [], []
    monkeypatch.setattr(rf, "settle_bets", lambda results: graded.append(results) or {"settled": 1})
    monkeypatch.setattr(rf, "save_results", saved.append)
    monkeypatch.setattr(rf, "now_local", lambda: espn.clock["now"])

    assert rf.fetch_and_settle() == {"settled": 1}
    (results,) = graded
    assert results["Roma vs Monza"]["total_goals"] == 4 and results["Roma vs Monza"]["completed"] is True
    assert saved == [results]
    assert espn.requests == [("ita.1", "20261129")]


def test_an_answer_with_nothing_in_it_never_replaces_the_results_on_file(espn, monkeypatch):
    """The Odds API returned every recent score, asked or not. ESPN is asked
    only about days with an unsettled journaled match, so "nothing" is the
    common answer, and it is not saved over results.json."""
    saved = []
    monkeypatch.setattr(rf, "save_results", saved.append)
    monkeypatch.setattr(rf, "settle_bets", lambda results: {"settled": 0})

    assert rf.fetch_and_settle()["settled"] == 0  # nothing journaled: nothing asked
    assert saved == [] and espn.requests == []


def test_predictions_have_one_grader():
    """A second one ran inside the settlement job until 2026-12-05
    (prediction_tracker): it saw only the finals of days with a journaled bet
    and wrote a file nothing read. feedback_analyzer grades every archived
    prediction against the whole match table."""
    root = Path(rf.__file__).resolve().parents[2]
    assert not (root / "scripts" / "betting" / "prediction_tracker.py").exists()
    import scripts.betting.auto_settle as auto_settle

    assert "import prediction_tracker" not in Path(auto_settle.__file__).read_text()
    assert "from scripts.betting.prediction_tracker" not in Path(auto_settle.__file__).read_text()


def test_the_results_fetcher_no_longer_knows_the_odds_api():
    source = Path(rf.__file__).read_text()
    for gone in ("the-odds-api", "apiKey", "/scores/", "get_odds_api_key", "import requests"):
        assert gone not in source, f"results_fetcher still carries {gone!r}"
