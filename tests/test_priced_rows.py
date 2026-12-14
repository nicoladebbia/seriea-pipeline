"""The priced-row record (scripts/betting/priced_rows.py): every row the pick
engine priced at T-30, kept, graded by the pick journal's grader and reported
with a match as the unit.

Nothing here types a recorded row. The rows are written by the T-30 build
itself (``picks.build_picks(journal=True)``) from two real price captures:

- Udinese v Frosinone: the model rows are ``web.match_markets.build_match_markets``'s
  own (draw no bet, both teams to score, the Asian lines) and the prices the
  specimen of 2026-12-09 (``event_spreads_dnb_btts_20261209.json``);
- Lazio v Roma: the shots-on-target prices of the cut of 2026-12-13
  (``event_player_sot_whole_lines_20261213.json``: William Hill's whole lines
  beside 1xBet's), under player rows of the shape the model serves (group, bet
  type, selection, player, tier, skill, role, line-up basis, the basis of the
  number and the short-record flag: ``web.match_markets.build_match_markets``).
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from scripts.betting import picks as P
from scripts.betting import priced_rows as PR
from scripts.betting.extended_markets import compute_asian_handicap
from web.match_markets import build_match_markets

ROOT = Path(__file__).resolve().parents[1]
ODDS_FIXTURES = ROOT / "tests" / "fixtures" / "odds_api"
NODE = shutil.which("node")

# ---------------------------------------------------------------------------
# Udinese v Frosinone: real model rows, real prices
# ---------------------------------------------------------------------------
UDINESE = "Udinese vs Frosinone"
UDINESE_KICKOFF = datetime(2026, 12, 11, 19, 45, tzinfo=UTC)
UDINESE_T30 = datetime(2026, 12, 11, 19, 15, tzinfo=UTC)
UDINESE_PRED = {
    "match": UDINESE,
    "date": "2026-12-11",
    "league": "serie_a",
    "home_team": "Udinese",
    "away_team": "Frosinone",
    "probabilities": {"home": 0.31, "draw": 0.28, "away": 0.41},
    "home_xg": 1.1,
    "away_xg": 1.3,
}
UDINESE_PAYLOAD = build_match_markets(
    UDINESE,
    pred=UDINESE_PRED,
    goal_pred=None,
    ext={"asian_handicap": compute_asian_handicap(1.1, 1.3), "btts": {"yes": {"prob": 0.56}, "no": {"prob": 0.44}}},
    engine_bet=None,
    players=None,
    counts={"rows": [], "excluded": []},
)


def _udinese_event(fetched_at: str = "2026-12-11T19:05:00+00:00") -> dict:
    data = json.loads((ODDS_FIXTURES / "event_spreads_dnb_btts_20261209.json").read_text())
    return {
        "home": "Udinese",
        "away": "Frosinone",
        "home_raw": data["home_team"],
        "away_raw": data["away_team"],
        "commence": data["commence_time"],
        "fetched_at": fetched_at,
        "bookmakers": [{"title": bm["title"], "markets": copy.deepcopy(bm["markets"])} for bm in data["bookmakers"]],
    }


# ---------------------------------------------------------------------------
# Lazio v Roma: the real shots-on-target capture under player rows
# ---------------------------------------------------------------------------
LAZIO = "Lazio vs Roma"
LAZIO_KICKOFF = datetime(2026, 12, 13, 11, 30, tzinfo=UTC)
LAZIO_T30 = datetime(2026, 12, 13, 11, 0, tzinfo=UTC)  # the capture is of 10:47: thirteen minutes old
LAZIO_PRED = {"match": LAZIO, "date": "2026-12-13", "league": "serie_a", "home_team": "Lazio", "away_team": "Roma"}


def _lazio_event() -> dict:
    cut = json.loads((ODDS_FIXTURES / "event_player_sot_whole_lines_20261213.json").read_text())
    return copy.deepcopy(next(ev for ev in cut["events"].values() if ev["home"] == "Lazio"))


def _sot(player: str, team: str, line: float, pct: float, **kw) -> dict:
    """A shots-on-target row as the model serves one."""
    row = {
        "group": "Giocatori",
        "bet_type": "Tiri in porta",
        "selection": f"Over {line}",
        "player": player,
        "team": team,
        "probability_pct": pct,
        "tier": "A",
        "skill": 0.0377,
        "source": "player_floors",
        "basis": "model",
        "thin_history": False,
        "role": "starter",
        "lineup": "confirmed",
    }
    row.update(kw)
    return row


# The best price of each row in the capture is in the comment; a whole William
# Hill line is read as the half line above it (picks.WHOLE_LINE_MEANS).
LAZIO_PLAYERS = [
    _sot("Gustav Isaksen", "Lazio", 0.5, 73.0),  # 1.44 -> +5.1
    _sot("Gustav Isaksen", "Lazio", 1.5, 34.0),  # 3.10 -> +5.4
    _sot("Gustav Isaksen", "Lazio", 2.5, 9.0),  # 7.50: a long shot
    _sot("Mattia Zaccagni", "Lazio", 0.5, 55.0),  # 1.70 -> -6.5
    _sot("Mattia Zaccagni", "Lazio", 1.5, 28.0),  # 3.80 (William Hill's "Over 1.0") -> +6.4
    _sot("Tijani Noslin", "Lazio", 0.5, 66.0, role="sub", lineup="predicted", start_prob=0.31),  # 1.57 -> +3.6
    _sot("Davide Frattesi", "Roma", 0.5, 52.0, tier="B", skill=None, role="mixed", lineup="predicted", start_prob=0.62),
    _sot("Kenneth Taylor", "Roma", 0.5, 40.0, tier="C", skill=None, basis="position_base"),  # 2.40 -> -4.0
    _sot("Matteo Cancellieri", "Lazio", 0.5, 70.0),  # 1.50 -> +5.0
    _sot("Andrea Pinamonti", "Roma", 0.5, 69.0),  # 1.50 -> +3.5
    _sot("Albert Gudmundsson", "Roma", 0.5, 65.0),  # 1.60 -> +4.0
    _sot("Danilo Cataldi", "Lazio", 0.5, 36.0),  # 2.95 -> +6.2
    _sot("Luca Pellegrini", "Lazio", 0.5, 25.0),  # 4.20 -> +5.0
    _sot("Danilho Doekhi", "Roma", 0.5, 28.0),  # 3.75 -> +5.0
    _sot("Adam Marusic", "Lazio", 0.5, 24.0, thin_history=True),  # 4.40 -> +5.6
]
# the player model in use, as its pointer names it (player_model.read_pointer)
FIT = "2026-12-14T08:00:00+00:00"
PAYLOADS = {UDINESE: UDINESE_PAYLOAD, LAZIO: {"markets": [], "players": LAZIO_PLAYERS}}

# what each man did (shots on target); Noslin never entered
LAZIO_SOT = {
    "Gustav Isaksen": 2,
    "Mattia Zaccagni": 1,
    "Davide Frattesi": 0,
    "Kenneth Taylor": 1,
    "Matteo Cancellieri": 0,
    "Andrea Pinamonti": 3,
    "Albert Gudmundsson": 0,
    "Danilo Cataldi": 0,
    "Luca Pellegrini": 1,
    "Danilho Doekhi": 0,
    "Adam Marusic": 0,
}
RESULTS = {
    UDINESE: {"home_score": 2, "away_score": 1, "day": "2026-12-11", "commence_time": "2026-12-11T19:45:00Z"},
    LAZIO: {"home_score": 1, "away_score": 0, "day": "2026-12-13", "commence_time": "2026-12-13T11:30:00Z"},
}
AFTER = datetime(2026, 12, 14, 9, 0, tzinfo=UTC)


@pytest.fixture
def slate(tmp_path, monkeypatch):
    """The slate builder pointed at the two captures and at files in tmp_path.
    Returns the dict of files it reads, for a test to change a capture."""
    import web.match_markets as mm

    files = {
        "predictions.json": {"predictions": [UDINESE_PRED, LAZIO_PRED]},
        "odds_full.json": {"matches": {}},
        "pick_markets_raw.json": {"league": "serie_a", "events": {"u": _udinese_event(), "l": _lazio_event()}},
    }
    monkeypatch.setattr(P, "PICKS_FILE", tmp_path / "picks.json")
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    monkeypatch.setattr(P, "PMS_PATH", tmp_path / "player_match_stats.parquet")
    monkeypatch.setattr(P, "GOAL_TIMELINE", tmp_path / "goal_timeline.parquet")
    monkeypatch.setattr(P, "_read", lambda path, default: files.get(getattr(path, "name", ""), default))
    monkeypatch.setattr(mm, "assemble_market_inputs", lambda *a, **k: {})
    from scripts.betting import player_model

    monkeypatch.setattr(player_model, "read_pointer", lambda model_dir=None: {"current": {"trained_at": FIT}})
    monkeypatch.setattr(mm, "build_match_markets", lambda match_key, **k: copy.deepcopy(PAYLOADS[match_key]))
    return files


def _udinese_fixture(kickoff: datetime = UDINESE_KICKOFF, fetched_at: str = "2026-12-11T19:05:00+00:00") -> dict:
    """The fixture as ``build_picks`` hands it to ``record``, made by the same functions."""
    book = P.build_price_book(None, None, _udinese_event(fetched_at=fetched_at))
    rows = P.rank_candidates(P.price_rows(copy.deepcopy(UDINESE_PAYLOAD["markets"]), book), (3.0, 7.0))
    identity = {k: UDINESE_PRED[k] for k in ("match", "date", "league", "home_team", "away_team")}
    return {**identity, "kickoff": kickoff, "rows": rows, "book": book}


def _record_both() -> None:
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    P.build_picks("serie_a", journal=True, now=LAZIO_T30)


def _player_stats(path: Path) -> None:
    """The player table's rows of Lazio v Roma: both squads, Noslin in neither."""
    rows = [
        {"date": "2026-12-13", "team": "Lazio", "player_name": name, "goals": 0, "assists": 0, "total_shots": sot + 1,
         "shots_on_target": sot, "minutes": 90}
        for name, sot in LAZIO_SOT.items()
    ]  # fmt: skip
    rows += [
        {"date": "2026-12-13", "team": team, "player_name": f"{team} {i}", "goals": 0, "assists": 0, "total_shots": 0,
         "shots_on_target": 0, "minutes": 90}
        for team in ("Lazio", "Roma")
        for i in range(8)
    ]  # fmt: skip
    pd.DataFrame(rows).to_parquet(path)


def _graded_table() -> pd.DataFrame:
    _record_both()
    _player_stats(P.PMS_PATH)
    PR.grade_pending(RESULTS, now=AFTER)
    return PR.load_table()


def _by(table: pd.DataFrame, **where) -> pd.Series:
    sub = table
    for column, value in where.items():
        sub = sub[sub[column] == value]
    assert len(sub) == 1, (where, len(sub))
    return sub.iloc[0]


# ---------------------------------------------------------------------------
# Record
# ---------------------------------------------------------------------------


def test_the_t30_build_keeps_every_priced_row_of_the_fixtures_in_its_window(slate):
    out = P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    table = PR.load_table()

    # Udinese kicks off in half an hour; Lazio in two days: outside the window
    assert set(table["match"]) == {UDINESE}
    cfg_band = tuple(out["band"])
    book = P.build_price_book(None, None, _udinese_event())
    priced = P.rank_candidates(P.price_rows(copy.deepcopy(UDINESE_PAYLOAD["markets"]), book), cfg_band)
    assert len(table) == len(priced) > 15, "every row with a price is kept, not the handful on the card"
    assert out["priced_rows"]["rows"] == out["priced_rows"]["new"] == len(table)
    assert list(table["rank"]) == list(range(len(table))), "kept in the pick engine's own order"
    assert (table["status"] == "pending").all() and (table["n_captures"] == 1).all()
    assert (table["first_odds"] == table["odds"]).all() and (table["first_priced_at"] == table["priced_at"]).all()
    assert (table["kickoff_utc"] == UDINESE_KICKOFF.isoformat()).all()
    assert (table["fixture_id"] == "2026-12-11_Udinese_Frosinone").all() and (table["league"] == "serie_a").all()
    assert table["row_key"].is_unique

    # a row is the pick engine's own annotation: the same edge, refund included
    for cand in priced:
        row = _by(table, bet_type=cand["bet_type"], selection=cand["selection"])
        assert row["edge_pct"] == cand["edge_pct"] and row["odds"] == cand["odds"] and row["book"] == cand["book"]
        assert row["model_prob"] == pytest.approx(cand["probability_pct"] / 100.0)
        assert bool(row["in_band"]) == cand["in_band"] and row["tier"] == cand["tier"]
    dnb = _by(table, market="draw_no_bet", selection="1")
    assert dnb["push_prob"] == pytest.approx(0.28) and dnb["price_selection"] == "home"
    assert dnb["edge_pct"] == round((0.31 * dnb["odds"] + 0.28 - 1) * 100, 1)

    # both sides of draw no bet are priced: the other side and the margin taken out
    other = _by(table, market="draw_no_bet", selection="2")
    assert dnb["other_odds"] == other["odds"] and other["other_odds"] == dnb["odds"]
    assert dnb["fair_prob"] + other["fair_prob"] == pytest.approx(1.0)
    assert dnb["fair_prob"] < 1 / dnb["avg_odds"], "the margin came off"
    line = _by(table, market="spreads", selection="Casa -1.0")
    assert (line["side"], line["line"], line["price_point"], line["family"]) == ("home", -1.0, -1.0, "spreads||home")

    # the price can be taken: ten minutes old, from the live feed
    assert table["takeable"].all() and (table["price_source"] == P.LIVE_PICK_SOURCE).all()
    assert (table["priced_at"] == "2026-12-11T19:05:00+00:00").all()
    assert (table["recorded_at"] == UDINESE_T30.isoformat()).all()
    assert table["model_stamp"].isna().all(), "no match row says which model made it: blank, not a typed name"
    assert table["thin_history"].isna().all(), "a match row has no man's history: blank, not False"
    assert table["player"].isna().all() and table["start_prob"].isna().all()


def test_a_slate_that_is_not_the_t30_run_records_nothing(slate):
    out = P.build_picks("serie_a", journal=False, now=UDINESE_T30)
    assert "priced_rows" not in out and not PR.PRICED_ROWS_PATH.exists()


def test_player_rows_carry_what_the_model_said_of_the_man(slate):
    P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    table = PR.load_table()
    assert set(table["match"]) == {LAZIO}, "Udinese played two days ago: not in this run"
    assert len(table) == len(LAZIO_PLAYERS)

    noslin = _by(table, player="Tijani Noslin")
    assert (noslin["role"], noslin["lineup"], noslin["start_prob"]) == ("sub", "predicted", 0.31)
    assert (noslin["market"], noslin["side"], noslin["line"]) == ("player_shots_on_target", "over", 0.5)
    assert noslin["price_player"] == "tijani noslin" and noslin["team"] == "Lazio"
    taylor = _by(table, player="Kenneth Taylor")
    assert (taylor["tier"], taylor["basis"]) == ("C", "position_base") and pd.isna(taylor["skill"])

    # a number the learned model made is stamped with the fit in use; the
    # position's base rate is no fit's number
    assert pd.isna(taylor["model_stamp"])
    modelled = table[table["basis"] == "model"]
    assert len(modelled) == len(table) - 1 and (modelled["model_stamp"] == FIT).all()
    assert list(table[table["thin_history"] == True]["player"]) == ["Adam Marusic"]  # noqa: E712
    assert table["thin_history"].notna().all()

    # a player's line is priced on one side only: no margin is taken off by a guess
    assert table["fair_prob"].isna().all() and table["other_odds"].isna().all()

    # the three lines of one man's count are one outcome family
    isaksen = table[table["player"] == "Gustav Isaksen"]
    assert len(isaksen) == 3 and isaksen["family"].nunique() == 1
    assert bool(_by(isaksen, line=2.5)["longshot"]) and not bool(_by(isaksen, line=2.5)["in_band"])

    # Zaccagni's Over 1.5 is priced by William Hill's whole line, read as the half line above
    zaccagni = _by(table, player="Mattia Zaccagni", line=1.5)
    assert (zaccagni["book"], zaccagni["odds"], zaccagni["n_books"]) == ("William Hill", 3.8, 2)
    assert zaccagni["edge_pct"] == round((0.28 * 3.8 - 1) * 100, 1)


def test_a_later_run_before_kickoff_replaces_the_rows_and_keeps_each_keys_first_price(slate):
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    first = PR.load_table()

    # a second capture ten minutes on: draw no bet on Udinese drifts at every
    # book, and nobody quotes both teams to score any more
    later = _udinese_event(fetched_at="2026-12-11T19:20:00+00:00")
    for bm in later["bookmakers"]:
        bm["markets"] = [m for m in bm["markets"] if m["key"] != "btts"]
        for market in bm["markets"]:
            if market["key"] == "draw_no_bet":
                for outcome in market["outcomes"]:
                    if outcome["name"] == "Udinese":
                        outcome["price"] = round(outcome["price"] + 0.2, 2)
    slate["pick_markets_raw.json"]["events"]["u"] = later
    again = UDINESE_T30 + timedelta(minutes=10)
    out = P.build_picks("serie_a", journal=True, now=again)
    table = PR.load_table()

    was, now = _by(first, market="draw_no_bet", selection="1"), _by(table, market="draw_no_bet", selection="1")
    assert now["odds"] == pytest.approx(was["odds"] + 0.2) and now["first_odds"] == was["odds"]
    assert now["first_priced_at"] == "2026-12-11T19:05:00+00:00" and now["priced_at"] == "2026-12-11T19:20:00+00:00"
    assert now["first_recorded_at"] == UDINESE_T30.isoformat() and now["recorded_at"] == again.isoformat()
    assert now["n_captures"] == 2 and now["edge_pct"] > was["edge_pct"]

    # a line nobody moved is still a second capture, at the same price
    same = _by(table, market="spreads", selection="Casa -1.0")
    assert same["n_captures"] == 2 and same["odds"] == same["first_odds"]

    # what the newest run did not price is kept, dated, and out of every count
    gone = table[table["market"] == "btts"]
    assert len(gone) == 2 and gone["superseded"].all() and (gone["recorded_at"] == UDINESE_T30.isoformat()).all()
    assert not table.loc[table["market"] != "btts", "superseded"].any()
    assert len(table) == len(first), "replaced, not appended"
    summary = out["priced_rows"]
    assert (summary["new"], summary["superseded"], summary["rows"]) == (0, 2, len(first) - 2)
    assert summary["repriced"] >= 1
    assert PR.report(table)["table"] == {
        **PR.report(table)["table"],
        "rows": len(first) - 2,
        "superseded": 2,
        "pending": len(first) - 2,
    }


def test_a_run_that_priced_nothing_for_a_match_replaces_nothing(slate):
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    before = PR.PRICED_ROWS_PATH.read_bytes()
    slate["pick_markets_raw.json"]["events"].pop("u")  # the price file lost the event
    out = P.build_picks("serie_a", journal=True, now=UDINESE_T30 + timedelta(minutes=10))
    assert out["priced_rows"]["fixtures"] == 0 and PR.PRICED_ROWS_PATH.read_bytes() == before


def test_a_match_that_has_started_is_frozen(slate):
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    before = PR.PRICED_ROWS_PATH.read_bytes()
    after_kickoff = UDINESE_KICKOFF + timedelta(minutes=5)

    # the kickoff has passed: by the caller's own word ...
    done = PR.record([_udinese_fixture(fetched_at="2026-12-11T19:50:00+00:00")], now=after_kickoff)
    assert done["frozen"] == [UDINESE] and done["fixtures"] == 0
    # ... and by the rows on file, whatever kickoff the caller believes in
    moved = _udinese_fixture(UDINESE_KICKOFF + timedelta(hours=2), fetched_at="2026-12-11T19:50:00+00:00")
    done = PR.record([moved], now=after_kickoff)
    assert done["frozen"] == [UDINESE] and done["fixtures"] == 0
    assert PR.PRICED_ROWS_PATH.read_bytes() == before


def test_a_table_that_cannot_be_read_is_never_written_over(slate, caplog):
    PR.PRICED_ROWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PR.PRICED_ROWS_PATH.write_bytes(b"PAR1 this is not a parquet file")
    damaged = PR.PRICED_ROWS_PATH.read_bytes()

    with pytest.raises(PR.PricedRowsUnreadable, match="cannot be read"):
        PR.load_table()
    with pytest.raises(PR.PricedRowsUnreadable):
        PR.grade_pending(RESULTS, now=AFTER)
    table, problem = PR.read_table()
    assert table is None and "cannot be read" in problem

    # the T-30 run still writes its slate and its paper picks, and says what happened
    with caplog.at_level("ERROR"):
        out = P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    assert "PricedRowsUnreadable" in out["priced_rows"]["error"] and out["n_journaled"] >= 1
    assert any("Priced-row record not written" in r.message for r in caplog.records)
    assert json.loads(P.PICKS_FILE.read_text())["priced_rows"]["error"]
    assert PR.PRICED_ROWS_PATH.read_bytes() == damaged, "the damaged file is still there to be looked at"

    # a readable parquet that is some other table is not this table either
    pd.DataFrame({"match": ["A vs B"], "odds": [2.0]}).to_parquet(PR.PRICED_ROWS_PATH)
    with pytest.raises(PR.PricedRowsUnreadable, match="has no row_key"):
        PR.load_table()
    other = PR.PRICED_ROWS_PATH.read_bytes()
    with pytest.raises(PR.PricedRowsUnreadable):
        PR.record([_udinese_fixture()], now=UDINESE_T30)
    with pytest.raises(PR.PricedRowsUnreadable):
        PR.grade_pending(RESULTS, now=AFTER)
    assert PR.PRICED_ROWS_PATH.read_bytes() == other
    assert PR.board(UDINESE_T30)["problem"] and PR.board(UDINESE_T30)["markets"] is None


def test_no_table_is_nothing_recorded_not_an_error(slate):
    assert PR.read_table() == (None, None)
    assert PR.load_table().empty and list(PR.load_table().columns) == list(PR.COLUMNS)
    assert PR.grade_pending(RESULTS, now=AFTER)["due"] == 0
    board = PR.board(UDINESE_T30)
    assert board["problem"] is None and board["table"] is None and board["open"] == [] and board["markets"] == []


# ---------------------------------------------------------------------------
# Grade
# ---------------------------------------------------------------------------


def test_rows_are_graded_once_what_decides_them_is_on_file(slate):
    _record_both()

    # the results are in, the player table is not: the match rows are graded,
    # the player rows wait and are counted once
    first = PR.grade_pending(RESULTS, now=AFTER)
    table = PR.load_table()
    assert first["due"] == len(table) and first["ungradable"] == len(LAZIO_PLAYERS)
    assert first["graded"] == (table["match"] == UDINESE).sum()
    assert (table.loc[table["match"] == LAZIO, "status"] == "pending").all()

    def status(selection, market="spreads"):
        row = _by(table, market=market, selection=selection)
        return row["status"], row["actual"]

    # Udinese 2-1 Frosinone
    assert status("1", "draw_no_bet") == ("won", "2-1") and status("2", "draw_no_bet") == ("lost", "2-1")
    assert status("Sì", "btts") == ("won", "2-1") and status("No", "btts") == ("lost", "2-1")
    assert status("Casa -0.5") == ("won", "2-1") and status("Ospite +0.5") == ("lost", "2-1")
    assert status("Casa -1.0") == ("push", "2-1") and status("Ospite +1.0") == ("push", "2-1")
    assert status("Casa -1.5") == ("lost", "2-1") and status("Ospite +1.5") == ("won", "2-1")
    udinese = table[table["match"] == UDINESE]
    assert (udinese["result_score"] == "2-1").all() and (udinese["graded_at"] == AFTER.isoformat()).all()
    assert {k: first[k] for k in ("won", "lost", "push", "void")} == {
        s: int((udinese["status"] == s).sum()) for s in ("won", "lost", "push", "void")
    }

    # the player table lands: every man is graded on his own count
    _player_stats(P.PMS_PATH)
    later = AFTER + timedelta(hours=6)
    second = PR.grade_pending(RESULTS, now=later)
    table = PR.load_table()
    assert second["due"] == second["graded"] == len(LAZIO_PLAYERS) and second["ungradable"] == 0
    for player, line, expected in [
        ("Gustav Isaksen", 0.5, "won"),
        ("Gustav Isaksen", 1.5, "won"),
        ("Gustav Isaksen", 2.5, "lost"),
        ("Mattia Zaccagni", 0.5, "won"),
        ("Mattia Zaccagni", 1.5, "lost"),
        ("Davide Frattesi", 0.5, "lost"),
        ("Andrea Pinamonti", 0.5, "won"),
    ]:
        row = _by(table, player=player, line=line)
        assert (row["status"], row["actual"]) == (expected, str(LAZIO_SOT[player])), (player, line)
    noslin = _by(table, player="Tijani Noslin")
    assert (noslin["status"], noslin["actual"]) == ("void", "did not play")
    assert (table["status"] != "pending").all() and second["void"] == 1
    assert (table.loc[table["match"] == LAZIO, "graded_at"] == later.isoformat()).all()
    assert (table.loc[table["match"] == UDINESE, "graded_at"] == AFTER.isoformat()).all(), "graded once"

    # nothing left to do: a third pass asks nothing and writes nothing
    before = PR.PRICED_ROWS_PATH.read_bytes()
    assert PR.grade_pending(RESULTS, now=later + timedelta(hours=1))["due"] == 0
    assert PR.PRICED_ROWS_PATH.read_bytes() == before


def test_a_row_and_the_paper_pick_taken_on_it_are_graded_by_one_grader(slate):
    """The journal's pick and the table's row are one bet seen twice: both ask
    ``picks.SettlingRun``, and a pick's grade is its row's grade."""
    from scripts.betting.bet_journal import get_settled_bets

    _record_both()
    _player_stats(P.PMS_PATH)
    PR.grade_pending(RESULTS, now=AFTER)
    P.settle_picks(RESULTS)
    table = PR.load_table()
    settled = get_settled_bets(journal_path=P.PICKS_JOURNAL_PATH)
    assert len(settled) >= 10
    journal_word = {"won": "won", "lost": "lost", "push": "push", "void": "voided"}
    for bet in settled:
        extra = bet["extra"]
        rows = table[(table["match"] == bet["match"]) & (table["market"] == bet["market"])]
        if extra.get("player"):
            rows = rows[(rows["player"] == extra["player"]) & (rows["line"] == extra["line"])]
        else:
            rows = rows[rows["selection"] == bet["selection"]]
        assert len(rows) == 1, bet["selection"]
        assert journal_word[rows.iloc[0]["status"]] == bet["status"], bet["selection"]
        assert rows.iloc[0]["odds"] == bet["odds"], "the pick was taken at the row's own price"


def test_the_closing_price_is_a_later_capture_or_nothing(slate):
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    # between the row's price and the kickoff the feed sampled once more
    closing = _udinese_event(fetched_at="2026-12-11T19:40:00+00:00")
    for bm in closing["bookmakers"]:
        for market in bm["markets"]:
            if market["key"] == "draw_no_bet":
                for outcome in market["outcomes"]:
                    if outcome["name"] == "Udinese":
                        outcome["price"] = 2.0
    slate["pick_markets_raw.json"]["events"]["u"] = closing
    summary = PR.grade_pending({}, now=UDINESE_KICKOFF + timedelta(minutes=10))  # under way: nothing to grade on
    table = PR.load_table()
    dnb = _by(table, market="draw_no_bet", selection="1")
    assert (dnb["closing_odds"], dnb["closing_priced_at"]) == (2.0, "2026-12-11T19:40:00+00:00")
    assert dnb["odds"] > 2.0 and dnb["status"] == "pending"
    assert summary["graded"] == 0 and summary["closing_prices"] == len(table) == summary["ungradable"]
    assert table["closing_checked_at"].notna().all()

    # the close is read once: a capture after kickoff (the next round's file) changes nothing
    slate["pick_markets_raw.json"]["events"]["u"] = _udinese_event(fetched_at="2026-12-12T09:00:00+00:00")
    PR.grade_pending(RESULTS, now=AFTER)
    again = _by(PR.load_table(), market="draw_no_bet", selection="1")
    assert (again["closing_odds"], again["status"]) == (2.0, "won")


def test_a_row_priced_once_claims_no_closing_price(slate):
    """Its only price is its entry: writing it as the close would read as a line
    that did not move (the real journal's 58 closes equal to their own entry)."""
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    PR.grade_pending(RESULTS, now=AFTER)
    table = PR.load_table()
    assert table["closing_odds"].isna().all() and table["closing_priced_at"].isna().all()
    assert table["closing_checked_at"].notna().all()


def test_a_row_recorded_at_two_captures_closes_at_its_last_one_when_the_feed_is_gone(slate):
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    slate["pick_markets_raw.json"]["events"]["u"] = _udinese_event(fetched_at="2026-12-11T19:20:00+00:00")
    P.build_picks("serie_a", journal=True, now=UDINESE_T30 + timedelta(minutes=10))
    slate["pick_markets_raw.json"]["events"].pop("u")  # the next round's file by the time the match is settled
    PR.grade_pending(RESULTS, now=AFTER)
    row = _by(PR.load_table(), market="draw_no_bet", selection="1")
    assert (row["closing_odds"], row["closing_priced_at"]) == (row["odds"], "2026-12-11T19:20:00+00:00")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _expected_policy(rows: pd.DataFrame) -> tuple[int, float]:
    settled = rows[rows["status"].isin(["won", "lost", "push"])]
    profit = sum(r["odds"] - 1 if r["status"] == "won" else -1.0 if r["status"] == "lost" else 0.0
                 for _, r in settled.iterrows())  # fmt: skip
    return len(settled), round(profit, 2)


def test_the_report_adds_up_to_the_table(slate):
    table = _graded_table()
    rep = PR.report(table, now=AFTER)

    assert rep["table"]["rows"] == rep["table"]["graded"] == len(table) and rep["table"]["pending"] == 0
    assert rep["table"]["fixtures"] == rep["table"]["fixtures_graded"] == 2
    assert sum(m["all"]["rows"] for m in rep["markets"].values()) == len(table)
    assert set(rep["markets"]) == set(table["market"])
    for market, blocks in rep["markets"].items():
        rows = table[table["market"] == market]
        block = blocks["all"]
        assert block["won"] + block["lost"] + block["push"] + block["void"] == block["rows"] == len(rows)
        decided = rows[rows["status"].isin(["won", "lost"])]
        assert block["hit_rate"] == pytest.approx((decided["status"] == "won").mean(), abs=1e-4)
        for split, column in (
            ("by_tier", "tier"),
            ("by_role", "role"),
            ("by_lineup", "lineup"),
            ("by_fit", "model_stamp"),
        ):
            held = rows[column].notna().sum()
            assert sum(b["rows"] for b in blocks[split].values()) == held, (market, split)
        for name, mask in [
            ("edge_ge_0", rows["edge_pct"] >= 0),
            ("in_band", rows["in_band"] == True),  # noqa: E712
            ("in_band_takeable", (rows["in_band"] == True) & (rows["takeable"] == True)),  # noqa: E712
        ]:
            n, profit = _expected_policy(rows[mask])
            policy = block["policies"][name]
            assert (policy["rows"], policy["profit_units"] if n else None) == (n, profit if n else None), (market, name)
            if n:
                assert policy["roi_pct"] == round(100 * profit / n, 1)

    sot = rep["markets"]["player_shots_on_target"]
    assert set(sot["by_role"]) == {"starter", "sub", "mixed"} and set(sot["by_lineup"]) == {"confirmed", "predicted"}
    assert sot["by_role"]["sub"]["void"] == 1 and sot["by_role"]["sub"]["hit_rate"] is None, "a void is no miss"
    assert sot["all"]["families"] == 12 and sot["all"]["rows"] == 15, "the lines of one man's count are one outcome"
    # one-sided: no de-vigged price to score against, the raw price only
    assert sot["all"]["vs_fair_price"] is None and sot["all"]["vs_raw_price"]["rows"] == 14
    assert rep["markets"]["draw_no_bet"]["all"]["vs_fair_price"]["rows"] == 2
    # one match cannot say how much matches differ: no error bar, no z
    in_band = sot["all"]["policies"]["in_band"]
    assert in_band["fixtures"] == 1 and in_band["z"] is None and in_band["se_pp"] is None
    assert in_band["z_per_row"] is not None and "outcome families on 1 fixtures" in in_band["note"]

    # the players block is the player rows; the reliability table holds every decided one
    players = rep["players"]
    assert players["rows"] == len(LAZIO_PLAYERS) and sum(b["rows"] for b in players["reliability"]) == 14
    for bucket in players["reliability"]:
        assert bucket["from"] <= bucket["mean_model_prob"] <= bucket["to"]

    # the file the settlement wrote is this report
    on_file = json.loads(PR.REPORT_PATH.read_text())
    assert {k: v for k, v in on_file.items() if k != "generated_at"} == {
        k: v for k, v in json.loads(json.dumps(rep)).items() if k != "generated_at"
    }


def test_a_refund_is_in_the_probability_score_as_what_it_is(slate):
    """Draw no bet at 31% with a 28% refund is 43% of the matches that are
    decided: the score is taken on those, and a pushed row is in neither."""
    table = _graded_table()
    block = PR.report(table)["markets"]["draw_no_bet"]["all"]
    assert block["mean_model_prob"] == pytest.approx((0.31 / 0.72 + 0.41 / 0.72) / 2, abs=1e-4)
    spreads = PR.report(table)["markets"]["spreads"]["all"]
    assert spreads["push"] == 2 and spreads["won"] + spreads["lost"] == spreads["rows"] - 2
    assert spreads["policies"]["edge_ge_0"]["push"] == 0  # neither pushed line had an edge to take


def test_the_policy_z_counts_a_match_once():
    """Forty rows on two matches are two results. Per row the return looks
    certain; with the match as the unit two matches cannot carry a z of 6."""
    rows = []
    for fixture, status in (("2026-12-11_A_B", "won"), ("2026-12-13_C_D", "won"), ("2026-12-14_E_F", "lost")):
        for i in range(20):
            rows.append({"fixture_id": fixture, "status": status, "_odds": 2.0, "_family": f"{fixture}|f{i}",
                         "_profit": 1.0 if status == "won" else -1.0})  # fmt: skip
    policy = PR._policy(pd.DataFrame(rows))
    assert (policy["rows"], policy["fixtures"], policy["families"]) == (60, 3, 60)
    assert policy["roi_pct"] == pytest.approx(33.3, abs=0.05)
    assert policy["z_per_row"] > 2.5 > policy["z"] > 0, policy
    assert policy["z"] == pytest.approx(policy["roi_pct"] / policy["se_pp"], abs=0.02)


# ---------------------------------------------------------------------------
# The board: the Money page and Telegram /props
# ---------------------------------------------------------------------------


def test_the_board_lists_the_open_player_rows_best_first_and_asks_the_price_now(slate):
    P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    board = PR.board(LAZIO_T30 + timedelta(minutes=5))
    table = PR.load_table()

    positive = table[table["edge_pct"] > 0]
    assert len(board["open"]) == len(positive) == 12
    # the pick engine's order: inside the band first, then the measured tier, then the edge
    ranks = [int(_by(table, player=r["player"], selection=r["selection"])["rank"]) for r in board["open"]]
    assert ranks == sorted(ranks)
    top = board["open"][0]
    assert (top["player"], top["selection"], top["tier"], top["in_band"]) == ("Mattia Zaccagni", "Over 1.5", "A", True)
    assert top["fair_odds"] == round(1 / 0.28, 2) and top["odds"] == 3.8 and top["book"] == "William Hill"
    assert top["takeable"] is True and top["why_not_takeable"] is None and top["lineup"] == "confirmed"
    assert top["priced_at"] == _lazio_event()["fetched_at"] and top["kickoff_utc"] == LAZIO_KICKOFF.isoformat()
    assert board["open"][-1]["tier"] == "B", "the unmeasured blend comes after every measured row"
    assert board["table"]["graded"] == 0 and board["markets"] == [] and board["window_h"] == P.PICK_JOURNAL_WINDOW_H

    # a price that has aged since it was recorded is asked again, not read off the row
    stale = PR.board(LAZIO_KICKOFF - timedelta(seconds=1), promo_markets={})
    assert all(r["takeable"] for r in stale["open"]), "43 minutes old: still inside the three hours"
    late_capture = PR.open_rows(table, datetime(2026, 12, 13, 10, 50, tzinfo=UTC) + timedelta(hours=4))
    assert late_capture == [], "four hours on the match has kicked off: nothing is open"

    # once the match has started nothing of it is open
    assert PR.board(LAZIO_KICKOFF + timedelta(minutes=1))["open"] == []


def test_the_board_puts_each_markets_graded_rows_beside_its_paper_record(slate):
    from scripts.betting import market_promotion

    _graded_table()
    P.settle_picks(RESULTS)
    state = market_promotion.evaluate_promotions()
    board = PR.board(AFTER)
    by_key = {m["key"]: m for m in board["markets"]}

    assert [m["key"] for m in board["markets"]][0] == "player_shots_on_target", "the player markets first"
    sot = by_key["player_shots_on_target"]
    assert sot["player_market"] and sot["name"] == market_promotion.MARKET_NAMES_IT["player_shots_on_target"]
    paper = state["markets"]["player_shots_on_target"]["paper"]
    assert sot["gate"]["n"] == paper["n"] > 0 and sot["gate"]["distance"].startswith(f"{paper['n']}/50 settled")
    assert sot["gate"]["z"] == paper["z"] and sot["gate"]["n_fixtures"] == 1
    assert sot["record"]["rows"] == 15 and set(sot["by_role"]) == {"starter", "sub", "mixed"}
    assert board["bar"] == market_promotion.PROMOTION_BAR and board["players"]["rows"] == 15
    assert board["open"] == []

    # a market left out is counted, not shown (the Money page shows no 1X2)
    hidden = PR.board(AFTER, hide=("draw_no_bet",))
    assert hidden["hidden"] == 1 and "draw_no_bet" not in {m["key"] for m in hidden["markets"]}
    # with no promotion row for a market, its gate is blank, not a zero record
    assert PR.board(AFTER, promo_markets={})["markets"][0]["gate"] is None


def test_the_money_payload_carries_the_board_and_a_get_writes_nothing(slate, tmp_path, monkeypatch, ledger_in_tmp):
    import web.app as W
    from scripts.betting import market_promotion

    _graded_table()
    P.settle_picks(RESULTS)
    market_promotion.evaluate_promotions()
    monkeypatch.setattr(W, "_dashboard_payload", lambda: {"matches": []})
    monkeypatch.setattr(W, "_open_bets_payload", lambda strict=False: {"count": 0, "bets": [], "candidates": []})
    monkeypatch.setattr(W, "_status_verdict", lambda: {"level": "ok", "headline": "All checks pass", "issues": []})
    monkeypatch.setattr(W, "api_track_record", lambda: W.jsonify({"markets": []}))
    (tmp_path / "risk_state.json").write_text(json.dumps({"allow_betting": True}))
    monkeypatch.setattr(W, "BETTING_DIR", tmp_path)
    (ledger_in_tmp / "bet_journal.json").write_text(json.dumps({"metadata": {"initial_bankroll": 1000.0}, "bets": {}}))
    table_bytes, report_bytes = PR.PRICED_ROWS_PATH.read_bytes(), PR.REPORT_PATH.read_bytes()
    with W.app.test_client() as client:
        d = client.get("/api/money").get_json()

    board = d["paper_board"]
    assert "paper_board" not in d["problems"] and board["problem"] is None
    assert board["table"]["graded"] == len(PR.load_table())
    keys = [m["key"] for m in board["markets"]]
    assert keys[0] == "player_shots_on_target" and not set(keys) & {"h2h", "h2h_h1"}
    sot = board["markets"][0]
    assert sot["gate"]["distance"] and sot["record"]["policies"]["in_band"]["rows"] > 0
    assert PR.PRICED_ROWS_PATH.read_bytes() == table_bytes and PR.REPORT_PATH.read_bytes() == report_bytes

    # an unreadable table is said, and is not an empty record
    PR.PRICED_ROWS_PATH.write_bytes(b"not a table")
    PR._CACHE.clear()
    with W.app.test_client() as client:
        d = client.get("/api/money").get_json()
    assert "could not be read" in d["problems"]["paper_board"]
    assert d["paper_board"]["markets"] is None and d["paper_board"]["open"] is None


_N_STUB = """
const N = {
  esc: (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'),
  has: (x) => x !== null && x !== undefined && x !== '' && !(typeof x === 'number' && Number.isNaN(x)),
  pct: (x, d = 0) => (N.has(x) ? (x * 100).toFixed(d) : ''),
  signed: (x, d = 1) => (N.has(x) ? (x > 0 ? '+' : x < 0 ? '-' : '') + Math.abs(x).toFixed(d) : ''),
  priceStamp: (p) => `<span class="n-price">@ ${p.odds} | ${p.books} | ${p.source} | <span data-age="${p.priced_at}"></span> | ${p.takeable ? 'can be taken' : "can't be taken"}</span>`,
  tierChip: (tier, desc) => (N.has(tier) ? `<span class="n-tier" title="${desc || ''}">${tier}</span>` : ''),
};
"""
_BOARD_FUNCTIONS = (
    "pctSigned",
    "tone",
    "shortMatch",
    "rate",
    "roiCell",
    "zCell",
    "onMatches",
    "whyOutside",
    "boardOpen",
    "boardRecord",
    "boardCalibration",
    "boardBody",
    "boardSummary",
)


def _render_board(tmp_path, payloads: dict) -> dict:
    """The Money page's own board functions, run in node over real payloads."""
    import web.app as W
    from tests.test_page_scripts_parse import _function_source, _inline_scripts

    with W.app.test_client() as client:
        html = client.get("/money").get_data(as_text=True)
    script = "\n".join(b["body"] for b in _inline_scripts(html))
    assert 'id="f-board"' in html and 'id="b-board"' in html and 'id="s-board"' in html
    program = "\n".join(
        [
            _N_STUB,
            "let boardView = 'open', boardShown = 12;",
            "const BOARD_VIEWS = [['open', 'Open now'], ['record', 'Record'], ['calibration', 'Calibration']];",
            "const XI_WORDS = {confirmed: 'official XI', predicted: 'predicted XI', recent: 'last XI'};",
            *(_function_source(script, name) for name in _BOARD_FUNCTIONS),
            f"const payloads = {json.dumps(payloads)};",
            "const out = {};",
            "for (const [name, d] of Object.entries(payloads)) {",
            "  out[name] = {summary: boardSummary(d.paper_board)};",
            "  for (const [view] of BOARD_VIEWS) { boardView = view; out[name][view] = boardBody(d); }",
            "}",
            "process.stdout.write(JSON.stringify(out));",
        ]
    )
    path = tmp_path / "board.js"
    path.write_text(program)
    run = subprocess.run([NODE, str(path)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[:2000]
    return json.loads(run.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed: nothing to run the page's script with")
def test_the_money_page_draws_the_board_from_the_payload_alone(slate, tmp_path):
    from scripts.betting import market_promotion

    # before the kickoff: rows open, nothing graded
    P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    open_now = json.loads(json.dumps(PR.board(LAZIO_T30 + timedelta(minutes=5))))
    # after the round: graded, nothing open
    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    _player_stats(P.PMS_PATH)
    PR.grade_pending(RESULTS, now=AFTER)
    P.settle_picks(RESULTS)
    market_promotion.evaluate_promotions()
    graded = json.loads(json.dumps(PR.board(AFTER, hide=("h2h", "h2h_h1"))))
    PR.PRICED_ROWS_PATH.write_bytes(b"not a table")
    PR._CACHE.clear()
    unreadable = json.loads(json.dumps(PR.board(AFTER)))
    out = _render_board(
        tmp_path,
        {
            "open": {"paper_board": open_now},
            "graded": {"paper_board": graded},
            "unreadable": {"paper_board": unreadable},
            "empty": {"paper_board": {**open_now, "table": None, "open": [], "markets": [], "players": None}},
            "missing": {"paper_board": None},
        },
    )
    for name, views in out.items():
        for view, html in views.items():
            for junk in ("undefined", "NaN", "null", "[object"):
                assert junk not in html, (name, view, junk)

    rows = out["open"]["open"]
    assert out["open"]["summary"] == "12 open now · 0 graded on 0 matches"
    assert rows.count("<tr><td>") == 12 and rows.index("Mattia Zaccagni") < rows.index("Davide Frattesi")
    assert "Tiri in porta · Over 1.5 · Lazio v Roma" in rows and 'data-until="2026-12-13T11:30:00+00:00"' in rows
    assert "@ 3.8 | 2 | William Hill" in rows and f'data-age="{_lazio_event()["fetched_at"]}"' in rows
    assert "can be taken" in rows and "28%" in rows and "3.57" in rows and "+6.4%" in rows
    assert "predicted XI<small>starts 62%" in rows and "official XI" in rows
    assert "Walk-forward skill 0.0377" in rows and 'title=""' in rows, "a tier with no skill on file says none"
    assert "No recorded row has been graded yet" in out["open"]["record"]

    record = out["graded"]["record"]
    assert out["graded"]["summary"] == f"0 open now · {graded['table']['graded']} graded on 2 matches"
    sot = next(m for m in graded["markets"] if m["key"] == "player_shots_on_target")
    assert sot["name"] in record and sot["gate"]["distance"] in record
    assert f">{sot['record']['rows']}<small>1 match<" in record, "one match is not '1 matches'"
    in_band = sot["record"]["policies"]["in_band"]
    assert f"{abs(in_band['roi_pct']):.1f}%" in record and ">50<" not in record.replace("50 settled", "")
    for words in graded["policies"].values():
        assert words in record, "the policies are named by the payload, not by the page"
    assert "No player row with a positive edge is open" in out["graded"]["open"]
    calibration = out["graded"]["calibration"]
    assert "We said" in calibration and "Brier" in calibration and "one over the price" in calibration

    assert out["unreadable"]["summary"] == "the table could not be read"
    assert "could not be read" in out["unreadable"]["open"] and "<table" not in out["unreadable"]["record"]
    assert out["empty"]["summary"] == "nothing recorded yet" and "No priced row is on file yet" in out["empty"]["open"]
    assert out["missing"]["summary"] == "could not be built" and "could not be built" in out["missing"]["record"]


def test_props_is_the_board_as_a_card(slate):
    from scripts.betting import market_promotion
    from scripts.pipeline import telegram_bot as TB

    row = next(c for c in TB._COMMANDS if c["command"] == "props")
    assert row["in_menu"] and row["help"] and {"command": "props", "description": row["menu"]} in TB._MENU_COMMANDS

    assert "Nessuna riga" in TB._handle_props(), "no table yet: said, not an error"

    P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    card = PR.board_card(PR.board(LAZIO_T30 + timedelta(minutes=5)))
    assert "Aperte ora</b> (12 con margine positivo)" in card and card.count("\n• ") == 8 and "e altre 4" in card
    first = card.split("\n• ")[1]
    assert first.startswith("Mattia Zaccagni · Tiri in porta Over 1.5 @3.80 William Hill · noi 28% · +6.4% · [A]")
    assert "XI ufficiale" in first and "non prendibile" not in first

    _player_stats(P.PMS_PATH)
    PR.grade_pending(RESULTS, now=AFTER)
    P.settle_picks(RESULTS)
    state = market_promotion.evaluate_promotions()
    card = PR.board_card(PR.board(AFTER))
    name = market_promotion.MARKET_NAMES_IT["player_shots_on_target"]
    assert f"<b>{name}</b> 15 righe / 1 partite" in card
    assert f"carta {state['markets']['player_shots_on_target']['distance']}" in card
    assert "Nessuna riga aperta" in card and "soglia 50 carta" in card
    plain = PR.board_card(PR.board(AFTER), html=False)
    assert "<b>" not in plain and name in plain

    PR.PRICED_ROWS_PATH.write_bytes(b"not a table")
    PR._CACHE.clear()
    assert "non si legge" in TB._handle_props()


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_the_health_check_names_a_fixture_with_prices_and_no_row(slate):
    from scripts.pipeline import health_check as hc

    an_hour_in = UDINESE_KICKOFF + timedelta(hours=1)
    # prices were on file for Udinese v Frosinone and no T-30 run recorded it
    said = hc.check_priced_rows(an_hour_in)
    assert said["status"] == "WARNING" and said["unrecorded"] == [UDINESE]
    assert "no priced row recorded (Udinese vs Frosinone)" in said["detail"]

    # before the kickoff there is nothing to say yet; a day later it is no longer said
    assert hc.check_priced_rows(UDINESE_T30)["status"] == "OK"
    assert hc.check_priced_rows(UDINESE_KICKOFF + timedelta(hours=25))["unrecorded"] == []

    P.build_picks("serie_a", journal=True, now=UDINESE_T30)
    said = hc.check_priced_rows(an_hour_in)
    assert said["status"] == "OK" and said["n_rows"] == len(PR.load_table()) and said["unrecorded"] == []

    # last season's meeting of the same two clubs is not this fixture's row
    table = PR.load_table()
    assert PR.holds_fixture(table, UDINESE, UDINESE_KICKOFF)
    assert not PR.holds_fixture(table, UDINESE, UDINESE_KICKOFF + timedelta(days=364))


def test_the_health_check_names_rows_that_could_be_graded_and_are_not(slate):
    from scripts.pipeline import health_check as hc

    P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    two_days_on = LAZIO_KICKOFF + timedelta(hours=40)
    slate["pick_markets_raw.json"]["events"].clear()

    # the player table is not in: the rows wait, and that is not this check's finding
    said = hc.check_priced_rows(two_days_on)
    assert said["status"] == "OK" and said["overdue_waiting"] == len(LAZIO_PLAYERS) and said["overdue_gradable"] == 0

    # it is in and the rows are still pending: the settlement's step is not running
    _player_stats(P.PMS_PATH)
    said = hc.check_priced_rows(two_days_on)
    assert said["status"] == "WARNING" and said["overdue_gradable"] == len(LAZIO_PLAYERS)
    assert "can be graded and are still pending (Lazio vs Roma)" in said["detail"]
    assert hc.check_priced_rows(LAZIO_KICKOFF + timedelta(hours=30))["status"] == "OK", "inside the 36 hours"
    assert hc.check_priced_rows(LAZIO_KICKOFF + timedelta(days=15))["status"] == "OK", "an old fixture ages out"

    PR.grade_pending(RESULTS, now=two_days_on)
    assert hc.check_priced_rows(two_days_on)["status"] == "OK"


def test_the_health_check_says_a_table_it_cannot_read_and_the_report_carries_it(slate, monkeypatch):
    from scripts.pipeline import health_check as hc
    from tests.test_health_report import _all_quiet

    PR.PRICED_ROWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PR.PRICED_ROWS_PATH.write_bytes(b"not a table")
    said = hc.check_priced_rows(AFTER)
    assert said["status"] == "WARNING" and "cannot be read" in said["detail"]

    _all_quiet(monkeypatch)
    monkeypatch.setattr(hc, "check_priced_rows", lambda: said)
    report = hc.run_health_check()
    assert report["overall_status"] != "HEALTHY"
    assert [line for line in report["issues"] if "Priced rows" in str(line)]


# ---------------------------------------------------------------------------
# The paper journal's fan-out
# ---------------------------------------------------------------------------


def test_the_journal_takes_every_in_band_row_of_the_whole_list_one_line_a_count(slate):
    """Twelve of Lazio v Roma's rows are inside the band. The card shows six
    alternatives and three exotics; the journal used to read those lists. It
    reads the whole ranked list now, and a man's count once."""
    from scripts.betting.bet_journal import get_pending_bets

    out = P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    (line,) = out["picks"]
    table = PR.load_table()
    in_band = table[table["in_band"] == True]  # noqa: E712
    assert len(in_band) == 12 and len(line["alternatives"]) == 6 and len(line["exotic"]) == 3

    pending = get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)
    taken = {(b["extra"]["player"], b["extra"]["line"]) for b in pending}
    assert len(pending) == out["n_journaled"] == 11, "every in-band row but the second line of one man's count"
    assert in_band["family"].nunique() == 11
    # Isaksen is in the band at 0.5 and at 1.5: one count, one line, the better ranked
    assert ("Gustav Isaksen", 1.5) in taken and ("Gustav Isaksen", 0.5) not in taken
    assert {p for p, _ in taken} == set(in_band["player"]), "one pick per man in the band"
    assert all(b["extra"]["takeable_price"] and b["stake"] == 10.0 for b in pending)

    # the slate says what was taken, in the journal's order, and the card reads that list
    assert [(c["player"], c["selection"]) for c in line["paper"]] == [
        (b["extra"]["player"], b["selection"].replace(f"{b['extra']['player']} ", "")) for b in pending
    ]
    assert line["journaled_bet_ids"] == [b["bet_id"] for b in pending]


def test_a_later_run_does_not_take_a_second_line_of_a_count_already_journaled(slate):
    """Two runs fall inside a match's window. When the price moves between them
    another threshold of the same count can rank first: the count has its line."""
    from scripts.betting.bet_journal import get_pending_bets

    P.build_picks("serie_a", journal=True, now=LAZIO_T30 - timedelta(minutes=10))
    first = get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)
    assert ("Gustav Isaksen", 1.5) in {(b["extra"]["player"], b["extra"]["line"]) for b in first}

    # Isaksen's Over 1.5 shortens out of the band at both books; his Over 0.5 is still in it
    event = slate["pick_markets_raw.json"]["events"]["l"]
    event["fetched_at"] = "2026-12-13T10:55:00+00:00"
    for bm in event["bookmakers"]:
        for market in bm["markets"]:
            for outcome in market["outcomes"]:
                if outcome["description"] == "Gustav Isaksen" and outcome["point"] in (1.0, 1.5):
                    outcome["price"] = 2.5
    out = P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    second = get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)
    isaksen = [(b["extra"]["line"], b["odds"]) for b in second if b["extra"]["player"] == "Gustav Isaksen"]
    assert isaksen == [(1.5, 3.1)], "the line taken at T-40 stands; Over 0.5 is the same count"
    assert len(second) == len(first)

    # and the slate names what the journal holds, never the line it passed over:
    # the first version filtered the journal's writes alone, and the card and
    # the match page listed Over 0.5, a bet nobody had taken
    (line,) = out["picks"]
    named = {(c["player"], c["selection"]) for c in line["paper"]}
    assert named == {(b["extra"]["player"], b["selection"].replace(f"{b['extra']['player']} ", "")) for b in second}
    assert sorted(line["journaled_bet_ids"]) == sorted(b["bet_id"] for b in second)
    (his,) = [c for c in line["paper"] if c["player"] == "Gustav Isaksen"]
    (row,) = [b for b in second if b["extra"]["player"] == "Gustav Isaksen"]
    assert his["selection"] == "Over 1.5" and his["held"] == row["bet_id"]
    assert (his["odds"], his["edge_pct"]) == (3.1, row["edge_pct"]), "at the price it was taken at, not today's 2.5"
    assert [c for c in line["paper"] if c.get("held")] == [his], "a line still in the band is taken again, unmarked"

    from scripts.pipeline import telegram_bot as TB
    from web import match_page

    card = [(c["player"], c["selection"], c["odds"]) for c in TB._paper_bets(line, line["pick"])]
    assert ("Gustav Isaksen", "Over 1.5", 3.1) in card and len(card) == len(second)
    angles = match_page.paper_angles(line, LAZIO_T30)
    assert {(a["player"], a["selection"]) for a in angles} == named

    # the match page prices the match again at every request: it asks the journal too
    payload = {**copy.deepcopy(PAYLOADS["Lazio vs Roma"]), "kickoff_utc": line["kickoff_utc"]}
    P.attach_prices("Lazio vs Roma", payload)
    assert {(c["player"], c["selection"]) for c in payload["pick"]["paper"]} == named


def test_the_card_and_the_match_page_list_what_the_journal_takes(slate):
    """Both read the line's own ``paper`` list: what was journaled, in order.
    They used to rebuild it from the card's display lists."""
    from scripts.betting.bet_journal import get_pending_bets
    from scripts.pipeline import telegram_bot as TB
    from web import match_page

    (line,) = P.build_picks("serie_a", journal=True, now=LAZIO_T30)["picks"]
    journaled = [
        (b["extra"]["player"], b["extra"]["line"]) for b in get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)
    ]
    assert len(journaled) == 11 > len(line["alternatives"]) + 1

    lean = line["pick"] if line["label"] == P.LABEL_LEAN else None
    card = [(c["player"], float(c["selection"].split()[1])) for c in TB._paper_bets(line, lean)]
    assert card == journaled

    angles = match_page.paper_angles(line, LAZIO_T30)
    assert [a["role"] for a in angles] == ["headline"] + ["paper"] * 10, "the headline is the first paper bet"
    assert [(a["player"], float(a["selection"].split()[1])) for a in angles] == journaled
    assert all(a["money"] == "paper" and a["takeable"] for a in angles)

    # a slate file written before the key existed is read as it was
    old = {k: v for k, v in line.items() if k != "paper"}
    assert len(match_page.paper_angles(old, LAZIO_T30)) == len(TB._paper_bets(old, lean)) < len(journaled)


def test_the_card_gives_the_engines_reason_under_a_lean_read_from_the_paper_list(tmp_path, monkeypatch):
    """The card found the lean among its paper bets with ``a is lean``. The paper
    list holds copies, so that was never true for a slate that carries the
    list, and the engine's reason for refusing the same bet left the card."""
    from scripts.pipeline import telegram_bot as TB

    slip = {
        "near_misses": [
            {
                "match": "Lazio vs Roma",
                "market": "O/U 2.5",
                "selection": "Over 2.5",
                "reason": "below_min_edge",
                "edge_pct": 1.8,
                "min_edge": 7.0,
                "max_edge": 10.0,
            }
        ]
    }
    rows = [{"group": "Gol", "bet_type": "Under/over", "selection": "Over 2.5", "probability_pct": 58.0, "tier": "A"}]
    book = {("totals", "over", 2.5, None): {"odds": 1.8, "book": "b", "avg": 1.75, "n_books": 9}}
    priced = P.rank_candidates(P.price_rows(rows, book), (3.0, 7.0))
    line = P.build_match_pick("Lazio vs Roma", rows, book, slip=slip, candidates={}, band=(3.0, 7.0), priced=priced)
    assert line["label"] == P.LABEL_LEAN and line["pick"]["engine_note"]
    line["paper"] = [P._paper_view(c) for c in P.paper_candidates(line, priced)]  # as build_picks writes it
    assert line["paper"][0] is not line["pick"] and line["paper"][0]["engine_note"] == line["pick"]["engine_note"]
    line.update(
        {"home_team": "Lazio", "away_team": "Roma", "date": "2026-12-13", "kickoff_utc": LAZIO_KICKOFF.isoformat()}
    )

    monkeypatch.setattr(TB, "PROJECT_ROOT", tmp_path)
    upcoming = tmp_path / "data" / "upcoming"
    upcoming.mkdir(parents=True)
    doc = {"generated_at": (LAZIO_T30 - timedelta(hours=5)).isoformat(), "picks": [line]}
    (upcoming / "picks.json").write_text(json.dumps(doc))
    card = TB._handle_picks()
    assert "📝 <b>Over 2.5 gol @1.80" in card and "motore: edge sotto banda" in card

    # a slate written before the list existed says the same
    (upcoming / "picks.json").write_text(
        json.dumps({**doc, "picks": [{k: v for k, v in line.items() if k != "paper"}]})
    )
    assert "motore: edge sotto banda" in TB._handle_picks()


def test_the_tickets_paper_count_is_the_journals(slate, tmp_path, monkeypatch):
    """The T-30 ticket's footer counts a match's paper bets. It asked the
    display lists (six alternatives, three exotics) while the journal takes the
    whole ranked list: a slate line answers with its own ``paper`` list."""
    from scripts.betting.bet_journal import get_pending_bets
    from scripts.pipeline import notify

    P.build_picks("serie_a", journal=True, now=LAZIO_T30)
    journaled = len(get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH))
    doc = json.loads(P.PICKS_FILE.read_text())
    (line,) = doc["picks"]
    assert journaled == 11 > 1 + len(line["alternatives"])

    upcoming = tmp_path / "upcoming"
    upcoming.mkdir()
    monkeypatch.setattr(notify, "DATA_DIR", tmp_path)
    (upcoming / "picks.json").write_text(json.dumps(doc))
    assert notify._paper_count_for("Lazio vs Roma") == journaled
    assert notify._paper_count_for("Udinese vs Frosinone") == 0, "a match the file does not hold"

    # a file written before the list existed is counted as it was: its display lists
    line.pop("paper")
    (upcoming / "picks.json").write_text(json.dumps(doc))
    assert 0 < notify._paper_count_for("Lazio vs Roma") < journaled


# ---------------------------------------------------------------------------
# The settlement
# ---------------------------------------------------------------------------


def _half_time_fixture() -> dict:
    """Juventus v Milan with a first-half and a half-time / full-time row, priced
    from the pick engine's own specimen event (tests/test_picks.py)."""
    from tests.test_picks import EVENT

    rows = [
        {
            "group": "Tempi",
            "bet_type": "Primo tempo / Finale",
            "selection": "H/H",
            "probability_pct": 29.0,
            "tier": "A",
        },
        {
            "group": "Tempi",
            "bet_type": "Primo tempo / Finale",
            "selection": "D/D",
            "probability_pct": 18.0,
            "tier": "A",
        },
        {"group": "Tempi", "bet_type": "1° tempo 1x2", "selection": "1", "probability_pct": 38.0, "tier": "A"},
    ]
    book = P.build_price_book(None, None, EVENT)
    return {
        "match": "Juventus vs Milan",
        "date": "2026-09-06",
        "league": "serie_a",
        "home_team": "Juventus",
        "away_team": "Milan",
        "kickoff": datetime(2026, 9, 6, 18, 45, tzinfo=UTC),
        "rows": P.rank_candidates(P.price_rows(rows, book), (3.0, 7.0)),
        "book": book,
    }


def test_a_half_time_full_time_row_is_graded_on_the_score_it_was_handed_days_before(slate):
    """The settlement hands over the results of the last three days; the goal
    timeline can be later than that. The score is kept on the waiting row."""
    PR.record([_half_time_fixture()], now=datetime(2026, 9, 6, 18, 15, tzinfo=UTC))
    final = {"Juventus vs Milan": {"home_score": 2, "away_score": 1, "day": "2026-09-06"}}
    that_night = datetime(2026, 9, 6, 21, 0, tzinfo=UTC)

    first = PR.grade_pending(final, now=that_night)
    table = PR.load_table()
    assert first["graded"] == 0 and first["ungradable"] == 3, "no first-half score on file yet"
    assert (table["status"] == "pending").all() and (table["result_score"] == "2-1").all()

    # a week on: the timeline has the match, the results feed no longer does
    pd.DataFrame(
        [
            {"match_id": "2026-09-06_Juventus_Milan", "side": "home", "half": 1},
            {"match_id": "2026-09-06_Juventus_Milan", "side": "away", "half": 2},
            {"match_id": "2026-09-06_Juventus_Milan", "side": "home", "half": 2},
        ]
    ).to_parquet(P.GOAL_TIMELINE)
    second = PR.grade_pending({}, now=that_night + timedelta(days=7))
    table = PR.load_table()
    assert second["graded"] == 3 and second["ungradable"] == 0
    won = _by(table, market="halftime_fulltime", selection="H/H")
    assert (won["status"], won["actual"], won["result_score"]) == ("won", "1-0 / 2-1", "2-1")
    assert _by(table, market="halftime_fulltime", selection="D/D")["status"] == "lost"
    half = _by(table, market="h2h_h1")
    assert (half["status"], half["actual"]) == ("won", "1-0")

    # next season's meeting of the two is not graded on this score
    again = {**_half_time_fixture(), "date": "2027-09-05", "kickoff": datetime(2027, 9, 5, 18, 45, tzinfo=UTC)}
    PR.record([again], now=datetime(2027, 9, 5, 18, 15, tzinfo=UTC))
    third = PR.grade_pending(final, now=datetime(2027, 9, 5, 21, 0, tzinfo=UTC))
    assert third["due"] == 3 and third["graded"] == 0
    assert PR.load_table().query("date == '2027-09-05'")["result_score"].isna().all()


def test_a_score_kept_on_a_waiting_row_is_that_rows_alone(slate):
    """The results are keyed by the two clubs, and they meet again. A row of
    last season still waiting for its first half holds last season's score: it
    is handed to the grader for that row, never read for this season's rows."""
    PR.record([_half_time_fixture()], now=datetime(2026, 9, 6, 18, 15, tzinfo=UTC))
    then = {"Juventus vs Milan": {"home_score": 2, "away_score": 1, "day": "2026-09-06"}}
    PR.grade_pending(then, now=datetime(2026, 9, 6, 21, 0, tzinfo=UTC))
    assert (PR.load_table()["result_score"] == "2-1").all(), "kept, with no first half to grade on"

    again = {**_half_time_fixture(), "date": "2027-09-05", "kickoff": datetime(2027, 9, 5, 18, 45, tzinfo=UTC)}
    PR.record([again], now=datetime(2027, 9, 5, 18, 15, tzinfo=UTC))
    # the timeline holds this season's match only: Milan scored twice after the break
    pd.DataFrame(
        [
            {"match_id": "2027-09-05_Juventus_Milan", "side": "away", "half": 2},
            {"match_id": "2027-09-05_Juventus_Milan", "side": "away", "half": 2},
        ]
    ).to_parquet(P.GOAL_TIMELINE)
    now = {"Juventus vs Milan": {"home_score": 0, "away_score": 2, "day": "2027-09-05"}}
    summary = PR.grade_pending(now, now=datetime(2027, 9, 5, 21, 0, tzinfo=UTC))

    table = PR.load_table()
    this_season, last_season = table[table["date"] == "2027-09-05"], table[table["date"] == "2026-09-06"]
    assert summary["graded"] == 3 and summary["ungradable"] == 3
    assert (this_season["result_score"] == "0-2").all() and (this_season["status"] != "pending").all()
    assert _by(this_season, market="halftime_fulltime", selection="D/D")["actual"] == "0-0 / 0-2"
    assert _by(this_season, market="halftime_fulltime", selection="H/H")["status"] == "lost"
    assert (last_season["status"] == "pending").all() and (last_season["result_score"] == "2-1").all()


def _settlement(monkeypatch, scores: list[dict]) -> None:
    """``auto_settle.run`` with the feed stubbed and everything that is not the
    pick engine's (the real journal, the ledger's report) switched off."""
    from scripts.betting import auto_settle, bet_journal, inplay
    from scripts.data import results_fetcher

    monkeypatch.setattr(results_fetcher, "fetch_scores", lambda days_from=3: scores)
    monkeypatch.setattr(results_fetcher, "save_results", lambda results: None)
    monkeypatch.setattr(results_fetcher, "settle_bets", lambda completed: {"settled": 0})
    monkeypatch.setattr(bet_journal, "settle_paper_bets", lambda completed: {"settled": 0})
    monkeypatch.setattr(inplay, "backtest", lambda write=True: {})
    monkeypatch.setattr(auto_settle, "compute_rolling_metrics", lambda: {})
    monkeypatch.setattr(auto_settle, "check_performance_drift", lambda rolling: [])
    monkeypatch.setattr(auto_settle, "_save_drift_alerts", lambda alerts: None)
    monkeypatch.setattr(auto_settle, "print_daily_report", lambda *a, **k: None)


SCORES = [
    {
        "completed": True,
        "home_team": "Udinese",
        "away_team": "Frosinone",
        "commence_time": "2026-12-11T19:45:00Z",
        "scores": [{"name": "Udinese", "score": "2"}, {"name": "Frosinone", "score": "1"}],
    },
    {
        "completed": True,
        "home_team": "Lazio",
        "away_team": "Roma",
        "commence_time": "2026-12-13T11:30:00Z",
        "scores": [{"name": "Lazio", "score": "1"}, {"name": "Roma", "score": "0"}],
    },
]


def test_the_settlement_run_grades_the_rows_beside_the_paper_picks(slate, monkeypatch, ledger_in_tmp):
    from scripts.betting import auto_settle
    from scripts.betting.bet_journal import get_pending_bets, get_settled_bets

    _record_both()
    _player_stats(P.PMS_PATH)
    _settlement(monkeypatch, SCORES)
    auto_settle.run()

    table = PR.load_table()
    assert (table["status"] != "pending").all() and set(table["status"]) == {"won", "lost", "push", "void"}
    assert _by(table, market="draw_no_bet", selection="1")["status"] == "won"
    assert _by(table, player="Tijani Noslin")["status"] == "void"
    assert json.loads(PR.REPORT_PATH.read_text())["table"]["graded"] == len(table)
    # the paper picks of the same rows were settled by the same run
    assert get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH) == []
    assert len(get_settled_bets(journal_path=P.PICKS_JOURNAL_PATH)) >= 10


def test_a_table_the_settlement_cannot_read_is_an_error_and_stops_nothing(slate, monkeypatch, ledger_in_tmp, caplog):
    from scripts.betting import auto_settle
    from scripts.betting.bet_journal import get_pending_bets

    _record_both()
    _player_stats(P.PMS_PATH)
    PR.PRICED_ROWS_PATH.write_bytes(b"not a table")
    _settlement(monkeypatch, SCORES)
    with caplog.at_level("ERROR"):
        out = auto_settle.run()
    assert [r for r in caplog.records if "Priced rows were not graded" in r.message and r.levelname == "ERROR"]
    assert out["settlement"] == {"settled": 0}, "the settlement itself ran to its end"
    assert get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH) == [], "the paper picks were still settled"
    assert PR.PRICED_ROWS_PATH.read_bytes() == b"not a table"
