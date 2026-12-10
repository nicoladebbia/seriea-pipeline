"""The line-up predictor's two sources beside the league's own sheets.

The sheets outside the league (cup ties, European nights, friendlies) and the
press's probable line-ups. What these hold, each found or decided while they
were added (2026-12-07):

- a tie is read into a row when it is dated before the fixture (for the match
  after next: before the match between), and the row served before a match is
  the row it is trained on once played;
- a season with no sheet on file has BLANK cup inputs, not "no tie";
- a man the club has named only in its friendlies is a candidate;
- a tie still to be played before a fixture makes its eleven provisional;
- an input blank on every training row is left out of the fit;
- a capture of the press is used only when the record can name nine of its
  eleven, is trained at several distances from the kickoff and served at the
  newest;
- the model that reads the press is served only while the backtest says it
  beats the record's own on the same club-matches, and a man the page lists
  as unavailable is left out only while the backtest says such men do not
  start. With neither, the page's eleven is listed beside ours and moves
  nothing.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from scripts.prediction import lineup_predictor as lp
from tests.test_lineup_predictor import BENCH, BENCH_LINES, ELEVEN, ByHabit, Record, _fixture_list, days, rotating

SEASON = "2026-2027"
LINES = {1: "G", 2: "D", 3: "D", 4: "D", 5: "D", 6: "M", 7: "M", 8: "M", 9: "M", 10: "F", 11: "F", **BENCH_LINES}


class Cups:
    """Sheets outside the league, as ``cup_lineups.parquet`` holds them."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.next_id = 5000

    def play(self, day, team, eleven, bench=(), *, competition="uefa.champions", minutes=None, names=None) -> int:
        mid = self.next_id
        self.next_id += 1
        played = minutes or {}
        for pid in [*eleven, *bench]:
            started = pid in eleven
            self.rows.append(
                {
                    "match_id": mid,
                    "season": lp._season_of(pd.Timestamp(day)),
                    "date": day,
                    "competition": competition,
                    "team": team,
                    "player_id": pid,
                    "player_name": (names or {}).get(pid, f"Player {pid}"),
                    "shirt_number": pid % 100,
                    "role": "starter" if started else "sub",
                    "position": LINES.get(pid, "F"),
                    "minutes": played.get(pid, 90.0 if started else 0.0),
                }
            )
        return mid

    def frame(self, before: str | None = None) -> pd.DataFrame:
        rows = [r for r in self.rows if before is None or r["date"] < before]
        return lp.cup_frame(pd.DataFrame(rows, columns=list(lp._CUP_COLS)))


def _by_player(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.set_index("player_id").sort_index()


def _same_rows(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        a.sort_values("player_id").reset_index(drop=True), b.sort_values("player_id").reset_index(drop=True)
    )


# --- the sheets outside the league ----------------------------------------------------


ROTATED = [12, 2, 3, 4, 5, 6, 7, 8, 14, 10, 15]  # the cup eleven: the second keeper, 14 for 9, 15 for 11


def _autumn() -> tuple[list[str], Cups]:
    """Nine league Saturdays from 22 August and four matches outside the league:
    a European night on 30 September and one on 7 October (the Wednesday before
    the eighth league match, 10 October), one on that match's own day and one
    after it."""
    dates = days("2026-08-22", 9)
    cups = Cups()
    cups.play("2026-09-30", "Inter", ELEVEN, BENCH)
    cups.play("2026-10-07", "Inter", ROTATED, [1, 9, 11, 13], minutes={14: 60.0, 9: 30.0})
    cups.play("2026-10-10", "Inter", [13, *ELEVEN[1:]], [1])
    cups.play("2026-10-14", "Inter", [13, *ELEVEN[1:]], [1])
    return dates, cups


def test_a_tie_before_the_fixture_is_in_the_row_and_the_row_served_is_the_row_trained():
    dates, cups = _autumn()
    full = Record()
    rotating(full, "Inter", dates)
    trained = lp.club_histories(full.frame(), cups.frame())["Inter"].rows(
        7, season=SEASON, rest_days=7.0, labels_at=7, day=pd.Timestamp(dates[7])
    )
    # the morning of 10 October: seven league matches played, and the ties dated before that day
    before = Record()
    rotating(before, "Inter", dates[:7])
    hist = lp.club_histories(before.frame(), cups.frame(before=dates[7]))["Inter"]
    served = hist.rows(7, season=SEASON, rest_days=7.0, day=pd.Timestamp(dates[7]))
    _same_rows(trained.drop(columns="y"), served)

    row = _by_player(served)
    assert (row["mid_n"] == 1).all()  # one tie since the last league match (3 October); not the one of the day itself
    assert row.loc[12, ["mid_start", "mid_named", "mid_min", "mid_any_start"]].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert row.loc[1, ["mid_start", "mid_named", "mid_min"]].tolist() == [0.0, 1.0, 0.0]  # rested, on the bench
    assert row.loc[14, "mid_min"] == pytest.approx(60 / 90) and row.loc[9, "mid_min"] == pytest.approx(30 / 90)
    assert row.loc[9, "mid_start"] == 0.0
    # the last seven days in every competition: the league match of the 3rd and the tie of the 7th
    assert row.loc[2, "min_7d"] == 2.0 and row.loc[12, "min_7d"] == 1.0 and row.loc[1, "min_7d"] == 1.0
    assert row.loc[2, "min_14d"] == 4.0  # ... and the league match of 26 September and the tie of the 30th
    assert row.loc[12, "days_since_start"] == 3.0 and row.loc[1, "days_since_start"] == 7.0
    assert row.loc[13, "days_since_start"] == lp.NO_START_DAYS  # never started: capped, not blank
    assert row.loc[2, "starts_all3"] == 3.0 and row.loc[12, "starts_all3"] == 1.0 and row.loc[1, "starts_all3"] == 2.0
    assert row[lp._PRESEASON].isna().all().all()  # mid-season: no pre-season to read


def test_the_match_after_next_reads_no_tie_dated_after_the_match_between():
    dates, cups = _autumn()
    rec = Record()
    rotating(rec, "Inter", dates)
    hist = lp.club_histories(rec.frame(), cups.frame())["Inter"]
    # the eighth match predicted with the seventh (3 October) still to play: the tie of 7 October is not known
    ahead = _by_player(
        hist.rows(6, season=SEASON, rest_days=7.0, day=pd.Timestamp(dates[7]), known_before=pd.Timestamp(dates[6]))
    )
    assert (ahead["mid_n"] == 1).all() and ahead.loc[1, "mid_start"] == 1.0 and ahead.loc[12, "mid_start"] == 0.0
    # ... and the training row of that horizon is built the same way
    after = lp.training_rows({"Inter": hist}, lp.AFTER, SEASON)
    theirs = after[after["match_id"] == hist.matches["match_id"].iat[7]]
    served = hist.rows(
        6, season=SEASON, rest_days=7.0, labels_at=7, day=pd.Timestamp(dates[7]), known_before=pd.Timestamp(dates[6])
    )
    _same_rows(theirs[served.columns], served)


def test_a_season_with_no_sheet_on_file_is_blank_and_a_season_with_no_tie_is_zero():
    last, this = days("2025-08-23", 8), days("2026-08-22", 8)
    rec = Record()
    rotating(rec, "Inter", last + this)
    cups = Cups()
    cups.play("2026-08-26", "Inter", ROTATED, [1, 9, 11, 13])  # the only sheet on file is of 2026-27
    hist = lp.club_histories(rec.frame(), cups.frame())["Inter"]
    assert hist.cup_seasons == frozenset({SEASON})

    then = hist.rows(6, season="2025-2026", rest_days=7.0, day=pd.Timestamp(last[6]))
    assert then[lp._CUPS + lp._PRESEASON].isna().all().all()  # nobody knows whether the club played a tie

    now = hist.rows(15, season=SEASON, rest_days=7.0, day=pd.Timestamp(this[7]))
    assert (now["mid_n"] == 0).all() and now["mid_start"].isna().all()  # no tie: a count of 0 and nobody's sheet
    assert now["min_7d"].notna().all() and now["days_since_start"].notna().all()

    # no table at all, or a row asked for with no day: blank everywhere
    bare = lp.club_histories(rec.frame())["Inter"]
    assert bare.rows(15, season=SEASON, rest_days=7.0, day=pd.Timestamp(this[7]))[lp._CUPS].isna().all().all()
    assert hist.rows(15, season=SEASON, rest_days=7.0)[lp._CUPS].isna().all().all()


NEW_MAN = 40


def _summer() -> tuple[Record, Cups, pd.Timestamp]:
    """Ten league matches of 2025-26, then a summer: an old friendly in June
    with a trialist, two in August with a new forward (he starts both; the
    second keeper starts the first only)."""
    rec = Record()
    rotating(rec, "Inter", days("2026-03-07", 10))
    cups = Cups()
    names = {NEW_MAN: "Nuovo Acquisto", 41: "Trialist"}
    cups.play("2026-06-10", "Inter", [*ELEVEN[:10], 41], BENCH, competition="club.friendly", names=names)
    cups.play("2026-08-01", "Inter", [12, *ELEVEN[1:10], NEW_MAN], [1, 11], competition="club.friendly", names=names)
    cups.play("2026-08-08", "Inter", [*ELEVEN[:10], NEW_MAN], [12, 11], competition="club.friendly", names=names)
    return rec, cups, pd.Timestamp("2026-08-22")


def test_a_man_named_only_in_the_friendlies_is_a_candidate_with_a_pre_season():
    rec, cups, opener = _summer()
    hist = lp.club_histories(rec.frame(), cups.frame())["Inter"]
    rows = _by_player(hist.rows(10, season=SEASON, rest_days=77.0, day=opener))

    assert NEW_MAN in rows.index and hist.names[NEW_MAN] == "Nuovo Acquisto"
    assert 41 not in rows.index  # named 73 days before the opener: not lately
    new = rows.loc[NEW_MAN]
    assert new["absent"] == lp.WINDOW and new["ew_start"] == 0 and new["ew_squad"] == 0
    assert new["line_f"] == 1.0  # no league sheet lists him: the line of his last sheet outside it
    assert (rows["pre_n"] == 2).all()  # the June friendly is more than fifty days before the opener
    assert new[["pre_start", "pre_named", "pre_last_start", "pre_min"]].tolist() == [1.0, 1.0, 1.0, 1.0]
    # the second keeper started the first of the two only: the later one weighs more
    assert rows.loc[12, "pre_start"] == pytest.approx(0.8 / 1.8) and rows.loc[12, "pre_last_start"] == 0.0
    assert rows.loc[1, "pre_start"] == pytest.approx(1 / 1.8) and rows.loc[1, "pre_named"] == 1.0
    assert rows.loc[11, "pre_start"] == 0.0 and rows.loc[11, "pre_named"] == 1.0  # on the bench twice
    assert rows.loc[13, "pre_named"] == 0.0  # not in either squad
    assert (rows["mid_n"] == 0).all()  # a friendly is not a tie somebody was rested for


class BySummer:
    """Stands in for the fitted model: who started the pre-season, then habit."""

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        cols = lp.FEATURES[lp.NEXT]
        summer = np.nan_to_num(x[:, cols.index("pre_start")])
        p = np.clip(0.6 * summer + 0.4 * x[:, cols.index("ew_start")], 0.0, 1.0)
        return np.column_stack([1 - p, p])


def test_a_new_signing_can_be_in_the_eleven_with_his_name_and_his_line():
    rec, cups, opener = _summer()
    hist = lp.club_histories(rec.frame(), cups.frame())["Inter"]
    out = lp.predict_club(hist, BySummer(), fixture_day=opener)
    eleven = {man["player_id"]: man for man in out["predicted_xi"]}
    assert len(eleven) == 11 and NEW_MAN in eleven and 11 not in eleven
    new = eleven[NEW_MAN]
    assert new["name"] == "Nuovo Acquisto" and new["position"] == "F" and new["shirt_number"] == 40
    assert new["started_last"] is False and new["season_minutes"] == 0 and new["xg_per90"] is None
    # the last league eleven had 15 up front: the signing takes that place
    assert out["changes"] == [{"out": "Player 15", "in": "Nuovo Acquisto", "reason": "less likely to start"}]
    assert out["provisional"] is False and out["ties_before"] == [] and out["press"] is None


def test_an_input_blank_on_every_training_row_is_left_out_of_the_fit():
    rec = Record()
    for club in ("Inter", "Milan"):
        rotating(rec, club, days("2026-08-22", 14))
    histories = lp.club_histories(rec.frame())  # no sheet outside the league on file
    rows = lp.training_rows(histories, lp.NEXT, SEASON)
    assert rows[lp._CUPS + lp._PRESEASON].isna().all().all() and rows["w"].eq(1.0).all()
    model = lp.fit_start_model(rows)
    cols = lp.FEATURES[lp.NEXT]
    assert not model.keep[cols.index("mid_start")] and model.keep[cols.index("ew_start")]
    p = lp.start_probabilities(model, rows)  # handed the whole matrix, in the order of FEATURES
    assert len(p) == len(rows) and 0 <= p.min() and p.max() <= 1 and p[rows["y"] == 1].mean() > 0.8


# --- a tie still to play ---------------------------------------------------------------


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Inter and Milan with six played matches each and a fixture list in tmp."""
    monkeypatch.setattr(lp, "INJURIES_DIR", tmp_path / "injuries")
    monkeypatch.setattr(lp, "fit_start_model", lambda rows, horizon=lp.NEXT, features=None: ByHabit(horizon, features))
    rec = Record()
    dates = days("2026-10-24", 6)
    for club in ("Inter", "Milan", "Roma"):
        rotating(rec, club, dates[:5])
        rec.play(dates[5], club, ELEVEN, BENCH, opponent=f"{club} B", lines=BENCH_LINES)
    fixtures = tmp_path / "predictions.json"
    _fixture_list(fixtures, [("2026-12-05", "Inter", "Milan"), ("2026-12-12", "Roma", "Inter")])
    return {"squads": rec.frame(), "fixtures": fixtures, "out": tmp_path / "lineups.json", "archive": tmp_path / "h"}


OPEN = {lp.NEXT: {"passed": True, "skill": 0.4, "z": 45.0}, lp.AFTER: {"passed": True, "skill": 0.37, "z": 50.0}}


def _generate(world, **kw):
    return lp.generate_lineup_predictions(
        fixtures_path=world["fixtures"],
        out_path=world["out"],
        archive_dir=world["archive"],
        squads=world["squads"],
        gate=OPEN,
        today=pd.Timestamp("2026-12-04"),
        **kw,
    )


def test_a_tie_still_to_play_before_a_fixture_makes_its_eleven_provisional(world):
    ties = {
        "Inter": [
            {"date": "2026-12-02", "competition": "Coppa Italia"},
            {"date": "2026-12-05", "competition": "Serie A"},  # the fixture itself
            {"date": "2026-12-09", "competition": "Champions League"},
            {"date": "2026-12-12", "competition": "Serie A"},
        ]
    }
    out = _generate(world, ties=ties)
    first, second = out["matches"]["Inter vs Milan"], out["matches"]["Roma vs Inter"]
    inter = first["home_lineup"]
    assert inter["provisional"] is True and inter["ties_before"] == [ties["Inter"][0]]
    assert first["away_lineup"]["provisional"] is False and first["away_lineup"]["ties_before"] == []
    # the match after next: provisional anyway, and the ties before it are named without the league match between
    later = second["away_lineup"]
    assert later["horizon"] == lp.AFTER and later["provisional"] is True
    assert later["ties_before"] == [ties["Inter"][0], ties["Inter"][2]]
    assert out["press_gate"] == {"ships": False, "out_rule": False} and out["inputs"]["cup_sheets"] is False


def test_a_calendar_entry_dated_up_to_the_last_sheet_on_file_is_not_a_tie_to_wait_for(world):
    """The calendar is listed again after the record is built: for a while a
    match the record already holds is still "to play" in it. Its sheet is an
    input of the eleven, not a reason to call the eleven provisional."""
    stale = {"Inter": [{"date": "2026-11-28", "competition": "Serie A"}, {"date": "2026-11-21", "competition": "Coppa Italia"}]}  # fmt: skip
    inter = _generate(world, ties=stale)["teams"]["Inter"]
    assert inter["provisional"] is False and inter["ties_before"] == []

    # the same for a tie whose sheet is on file, and a later one is still waited for
    cups = Cups()
    cups.play("2026-12-02", "Inter", ROTATED, [1, 9, 11, 13])
    ties = {"Inter": [{"date": "2026-12-02", "competition": "Coppa Italia"}, {"date": "2026-12-03", "competition": "Friendly"}]}  # fmt: skip
    inter = _generate(world, ties=ties, cups=cups.frame())["teams"]["Inter"]
    assert inter["provisional"] is True and inter["ties_before"] == [ties["Inter"][1]]


def test_the_ties_to_play_are_each_clubs_unplayed_matches_from_today_on(monkeypatch):
    from scripts.data import build_espn_record as br

    def ts(stamp: str) -> float:
        return pd.Timestamp(stamp).timestamp()

    calendars = {
        "Inter": {
            "listed": "2026-12-04T06:00:00+00:00",
            "matches": [
                {"ts": ts("2026-11-28T19:45:00Z"), "competition": "Serie A", "played": True},
                {"ts": ts("2026-12-01T20:00:00Z"), "competition": "Coppa Italia", "played": False},  # before today
                {"ts": ts("2026-12-09T23:30:00Z"), "competition": "Champions League", "played": False},
            ],
        },
        "Milan": {"listed": None, "matches": []},
    }
    monkeypatch.setattr(br, "club_matches", lambda season: calendars)
    found = lp.ties_to_play(pd.Timestamp("2026-12-04"))
    # half past midnight in Rome is the 10th: the day the pages and the fixture list write
    assert found == {"Inter": [{"date": "2026-12-10", "competition": "Champions League"}]}

    def unreadable(season):
        raise OSError("no calendars")

    monkeypatch.setattr(br, "club_matches", unreadable)
    assert lp.ties_to_play(pd.Timestamp("2026-12-04")) == {}


# --- the press ---------------------------------------------------------------------------


def press_rows(
    match_id, team, kickoff, lead_h, eleven, bench=(), *, out=(), banned=(), shares=None, shape="4-4-2", unknown=0
):
    """One capture of one club's match as ``press_lineups.parquet`` holds it;
    the last ``unknown`` men of the eleven are ones the record cannot name."""
    kick = pd.Timestamp(kickoff, tz="UTC")
    taken = kick - pd.Timedelta(lead_h, "h")
    everyone = [*eleven, *bench, *out, *banned]
    assert len(set(everyone)) == len(everyone), "the page lists a man once"
    rows = []
    for role, men in (("starter", eleven), ("bench", bench), ("out", out), ("banned", banned)):
        for n, pid in enumerate(men):
            known = not (role == "starter" and n >= len(men) - unknown)
            rows.append(
                {
                    "captured_at": taken,
                    "match_id": match_id,
                    "kickoff_utc": kick,
                    "lead_h": float(lead_h),
                    "team": team,
                    "formation": shape,
                    "name": f"PLAYER {pid}",
                    "number": pid % 100,
                    "player_id": pid if known else None,
                    "role": role,
                    "ballot_pct": (shares or {}).get(pid),
                }
            )
    return rows


def press_index(rows: list[dict]) -> lp.PressIndex:
    table = pd.DataFrame(rows)
    table["player_id"] = table["player_id"].astype("Int64")
    return lp.PressIndex(table)


KICK = "2026-12-05T19:45:00"
PAGE_XI = [1, 2, 3, 4, 5, 6, 7, 8, 14, 10, 15]  # the page has 14 for 9 and 15 for 11
PAGE_BENCH = [12, 13, 9, 11]


def test_a_capture_is_used_when_the_record_can_name_nine_of_its_eleven():
    weak = press_index(press_rows(1, "Inter", KICK, 20, PAGE_XI, PAGE_BENCH, unknown=3))
    assert weak.sheets(1, "Inter") == [] and weak.latest(1, "Inter") is None and len(weak) == 1
    enough = press_index(press_rows(1, "Inter", KICK, 20, PAGE_XI, PAGE_BENCH, unknown=2))
    sheet = enough.latest(1, "Inter")
    assert sheet is not None and sheet.identified == 9 and len(sheet.eleven) == 11
    assert sheet.eleven[-1] == {"name": "PLAYER 15", "number": 15, "player_id": None}
    assert sheet.formation == "4-4-2" and sheet.lead_h == 20.0
    # ten men are not an eleven, whoever they are
    assert press_index(press_rows(1, "Inter", KICK, 20, PAGE_XI[:10])).latest(1, "Inter") is None
    assert enough.latest(2, "Inter") is None and enough.sheets(1, "Milan") == []


def test_each_distance_from_the_kickoff_is_trained_and_the_newest_capture_is_served():
    rows = []
    for lead in (100, 50, 30, 20, 3):
        rows += press_rows(1, "Inter", KICK, lead, PAGE_XI, PAGE_BENCH)
    index = press_index(rows)
    assert [s.lead_h for s in index.sheets(1, "Inter")] == [100.0, 50.0, 30.0, 20.0, 3.0]  # oldest first
    # the newest in each band (under 18h, to 42h, to 90h, beyond), the nearest to the kickoff first
    assert [s.lead_h for s in index.for_training(1, "Inter")] == [3.0, 20.0, 50.0, 100.0]
    kick = pd.Timestamp(KICK, tz="UTC")
    day = pd.Timestamp("2026-12-05")
    assert index.for_fixture("Inter", day, kick).lead_h == 3.0
    assert index.for_fixture("Inter", day, kick - pd.Timedelta(25, "h")).lead_h == 30.0  # what was known then
    assert index.for_fixture("Inter", day, kick - pd.Timedelta(200, "h")) is None
    assert index.for_fixture("Inter", pd.Timestamp("2026-12-12"), kick) is None  # another fixture's page
    assert index.for_fixture("Milan", day, kick) is None


def _twelve_weeks() -> tuple[lp.ClubHistory, list[str]]:
    """Twelve league matches; 16 was on the bench of the first and of no other."""
    dates = days("2026-08-22", 12)
    rec = Record()
    rec.play(dates[0], "Inter", ELEVEN, [*BENCH, 16], lines={**BENCH_LINES, 16: "F"})
    rotating(rec, "Inter", dates[1:])
    return lp.club_histories(rec.frame())["Inter"], dates


def test_what_the_page_said_of_each_man_is_in_his_row_and_blank_with_no_capture():
    hist, dates = _twelve_weeks()
    said = press_rows(
        9, "Inter", "2026-11-14T14:00:00", 250, [1, 2, 3, 4, 5, 6, 7, 8, 14, 10, 16], [12, 9, 11, 77],
        out=[13], banned=[15], shares={14: 60, 9: 40},
    )  # fmt: skip
    sheet = press_index(said).latest(9, "Inter")
    rows = _by_player(hist.rows(12, season=SEASON, rest_days=7.0, press=sheet))

    assert rows.loc[1, ["pr_xi", "pr_bench", "pr_out", "pr_listed", "pr_share"]].tolist() == [1, 0, 0, 1, 1]
    assert rows.loc[12, ["pr_xi", "pr_bench", "pr_out", "pr_listed", "pr_share"]].tolist() == [0, 1, 0, 1, 0]
    # two men given a share of one place: each carries his own
    assert rows.loc[14, ["pr_xi", "pr_share"]].tolist() == [1, 0.6] and rows.loc[
        9, ["pr_bench", "pr_share"]
    ].tolist() == [1, 0.4]
    assert rows.loc[13, ["pr_out", "pr_listed", "pr_xi"]].tolist() == [1, 1, 0]
    assert rows.loc[15, "pr_out"] == 1  # banned and unavailable are one thing to the eleven
    assert (rows["pr_lead_h"] == lp.PRESS_LEAD_CAP_H).all()  # 250 hours out, capped
    # 16 left the squads eleven matches ago: he is a candidate again because the page names him
    assert rows.loc[16, ["pr_xi", "absent", "ew_squad"]].tolist() == [1, lp.WINDOW, 0]
    assert 77 not in rows.index  # a man the record has never seen at the club cannot be given a row

    without = hist.rows(12, season=SEASON, rest_days=7.0)
    assert 16 not in set(without["player_id"]) and without[lp._PRESS].isna().all().all()
    # every other input is the same with or without the page
    record_inputs = [c for c in without.columns if c not in lp._PRESS]
    _same_rows(
        rows.reset_index().loc[lambda d: d["player_id"] != 16, without.columns][record_inputs], without[record_inputs]
    )


def test_a_man_the_page_lists_as_out_is_not_made_a_candidate_by_it():
    hist, _dates = _twelve_weeks()
    sheet = press_index(press_rows(9, "Inter", "2026-11-14T14:00:00", 20, ELEVEN, BENCH, out=[16])).latest(9, "Inter")
    assert 16 not in set(hist.rows(12, season=SEASON, rest_days=7.0, press=sheet)["player_id"])


def test_a_club_match_with_captures_is_trained_once_per_capture_kept_and_weighs_one_in_all():
    hist, dates = _twelve_weeks()
    last = int(hist.matches["match_id"].iat[11])
    rows = []
    for lead in (60, 30, 4):
        rows += press_rows(last, "Inter", f"{dates[11]}T14:00:00", lead, PAGE_XI, PAGE_BENCH)
    trained = lp.training_rows({"Inter": hist}, lp.NEXT, SEASON, press=press_index(rows))
    theirs = trained[trained["match_id"] == last]
    men = theirs["player_id"].nunique()
    assert len(theirs) == 3 * men and np.allclose(theirs["w"], 1 / 3)
    assert sorted(theirs["capture"].unique()) == [0.0, 1.0, 2.0]
    assert (
        theirs.loc[theirs["capture"] == 0, "pr_lead_h"] == 4.0
    ).all()  # the newest is the row a kickoff is served on
    assert theirs.groupby("player_id")["w"].sum().round(9).eq(1.0).all()
    others = trained[trained["match_id"] != last]
    assert others["w"].eq(1.0).all() and others["capture"].isna().all() and others[lp._PRESS].isna().all().all()
    # the match after next is never read off the page: it lists one round
    assert lp.training_rows({"Inter": hist}, lp.AFTER, SEASON, press=press_index(rows))["capture"].isna().all()


# --- the press's own gate ----------------------------------------------------------------


def _coin_flips(seasons=("2024-08-24", "2025-08-23", "2026-08-22")):
    """Two clubs whose last two places change hands at random every week: the
    record cannot know who starts, and the page (which here is always right) can."""
    rng = np.random.default_rng(7)
    rec = Record()
    played: list[tuple[int, str, str, list[int], list[int]]] = []
    for club in ("Inter", "Milan"):
        for start in seasons:
            for day in days(start, 12):
                eleven, bench = list(ELEVEN), list(BENCH)
                if rng.random() < 0.5:
                    eleven[8], bench[2] = 14, 9
                if rng.random() < 0.5:
                    eleven[10], bench[3] = 15, 11
                mid = rec.play(day, club, eleven, bench, lines={**BENCH_LINES, 9: "M", 11: "F"}, opponent=f"{club} B")
                played.append((mid, club, day, eleven, bench))
    return rec.frame(), played


def _the_page(played, *, since: str = "2024", out=()) -> lp.PressIndex:
    """The page before every match from ``since`` on: the eleven that then
    started, except that a man it lists as out is replaced by the second keeper."""
    rows = []
    for mid, club, day, eleven, _bench in played:
        if day < since:
            continue
        said = [12 if man in out else man for man in eleven]
        rest = [m for m in ELEVEN + BENCH if m not in said and m not in out]
        rows += press_rows(mid, club, f"{day}T14:00:00", 20, said, rest, out=out)
    return press_index(rows)


@pytest.fixture(scope="module")
def flips():
    return _coin_flips()


FLOORS = {"MIN_GATE_MATCHES": 30, "PRESS_MIN_TRAIN_MATCHES": 20, "PRESS_OUT_RULE_MIN_N": 30, "PRESS_MIN_BAND_MATCHES": 30}  # fmt: skip


@pytest.fixture
def small_floors(monkeypatch):
    for name, value in FLOORS.items():
        monkeypatch.setattr(lp, name, value)


@pytest.fixture
def light_fit(monkeypatch):
    """Forty shallow trees in place of four hundred: what a verdict does with a
    measurement does not need the measurement to be the production one."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    def fit(rows, horizon=lp.NEXT, features=None):
        x = rows[features or lp.FEATURES[horizon]].to_numpy(float)
        keep = ~np.isnan(x).all(axis=0)
        model = HistGradientBoostingClassifier(max_depth=3, max_iter=40, random_state=0)
        return lp.StartModel(model.fit(x[:, keep], rows["y"].to_numpy(int), sample_weight=rows["w"].to_numpy(float)), keep)

    monkeypatch.setattr(lp, "fit_start_model", fit)


def test_the_model_that_reads_the_press_ships_when_it_beats_the_records_own_on_the_same_matches(
    flips, small_floors, tmp_path
):
    squads, played = flips
    path = tmp_path / "backtest.json"
    result = lp.validate(squads, press=_the_page(played, out=[99]), out_path=path, train_from="2024-2025")

    press = result["press"]
    assert press["ships"] is True and press["test_seasons"] == ["2025-2026", "2026-2027"]
    assert press["club_matches"] == 48 and press["club_matches_with_a_capture"] == 72
    assert press["own_eleven_right"] == 11.0  # this page is always right
    assert press["eleven_right"] > 10.9 > press["record_model_eleven_right"]
    assert press["brier"] < press["record_model_brier"] and press["z_vs_record_model"] > lp.Z_GATE
    assert press["eleven_gain"] > 0.5 and press["z_eleven_vs_record_model"] > lp.Z_GATE
    # beside the page's own eleven (here always right): the number to watch, not a gate
    assert press["own_eleven_right_same_matches"] == 11.0 and -0.1 < press["eleven_vs_own"] <= 0.0
    # ... and at the one distance the page was read from (20 hours out): each distance has its own verdict
    here = press["by_lead"]["18-42h"]
    assert (here["lo"], here["hi"], here["club_matches"], here["ships"]) == (18.0, 42.0, 48, True)
    assert here["own_eleven_right"] == 11.0 and here["eleven_right"] == press["eleven_right"]
    assert here["brier"] == press["brier"] and here["z_vs_record_model"] == press["z_vs_record_model"]
    assert press["by_lead"]["90-192h"] == {"lo": 90.0, "hi": 192.0, "club_matches": 0, "ships": False}
    assert press["started_by_role"]["starter"]["started"] == 1.0 and press["started_by_role"]["bench"]["started"] == 0.0
    # 99 is listed as out every week and never starts: the rule holds once enough such men were seen.
    # Nobody the record's model would have picked is among them, so the rule changes no eleven here.
    rule = press["out_rule"]
    assert (rule["n"], rule["started"], rule["holds"]) == (72, 0.0, True)
    # ... at the distance the page was read from (20 hours out), and at no other
    # (both legs are asked of each distance: do its men start, does leaving them out cost the eleven)
    assert rule["by_lead"]["18-42h"] == {
        "lo": 18.0, "hi": 42.0, "n": 72, "started": 0.0, "holds": True,
        "club_matches": 48, "eleven_gain": 0.0, "z_eleven": None,
    }  # fmt: skip
    assert rule["by_lead"]["90-192h"] == {
        "lo": 90.0, "hi": 192.0, "n": 0, "started": None, "holds": False,
        "club_matches": 0, "eleven_gain": None, "z_eleven": None,
    }  # fmt: skip
    assert rule["club_matches"] == 48 and rule["elevens_changed"] == 0 and rule["eleven_gain"] == 0.0
    assert rule["eleven_right"] == rule["eleven_right_without_the_rule"] == press["record_model_eleven_right"]
    assert result["inputs"]["press_club_matches"] == 72 and result["inputs"]["cup_sheets"]["matches"] == 0
    # the page's shape beside the rule's, on the matches the rule can be asked about (a club's sixth on)
    assert result["formation"]["press"] == {"n": 62, "hit_rate": 1.0, "rule_hit_rate_same_matches": 1.0}

    gate = lp.read_press_gate(path)
    assert gate["ships"] is True and gate["out_rule"] is True and gate["club_matches"] == 48
    assert gate["out_rule_leads"] == [[18.0, 42.0]] and gate["ships_leads"] == [[18.0, 42.0]]
    assert gate["eleven_right"] == press["eleven_right"]
    # what the model measured at each distance it is served at: the numbers a page may quote there
    assert gate["measured_by_lead"] == [
        {
            "lo": 18.0, "hi": 42.0, "club_matches": 48, "eleven_right": here["eleven_right"],
            "record_model_eleven_right": here["record_model_eleven_right"],
        }
    ]  # fmt: skip


def test_each_distance_from_the_kickoff_is_scored_on_the_capture_a_run_at_that_distance_serves(
    flips, small_floors, monkeypatch
):
    """The page for a round is up four days out, so most runs before a match
    read a capture older than its last one. A page that is right on the eve and
    guesses the two open places four days out ships on the eve only."""
    squads, played = flips
    rng = np.random.default_rng(3)
    rows = []
    for mid, club, day, started, bench in played:
        rows += press_rows(mid, club, f"{day}T14:00:00", 20, started, bench)
        early = list(ELEVEN)  # four days out the page knows what the record knows, and tosses a coin for the rest
        early[8], early[10] = (14 if rng.random() < 0.5 else 9), (15 if rng.random() < 0.5 else 11)
        rows += press_rows(mid, club, f"{day}T14:00:00", 100, early, [m for m in started + bench if m not in early])
    press = lp.validate(squads, press=press_index(rows), write=False, train_from="2024-2025")["press"]

    eve, early_on = press["by_lead"]["18-42h"], press["by_lead"]["90-192h"]
    assert press["ships"] is True and eve["ships"] is True and eve["club_matches"] == early_on["club_matches"] == 48
    assert eve["own_eleven_right"] == 11.0 and 9.5 < early_on["own_eleven_right"] < 10.5
    assert eve["eleven_right"] > 10.9 and early_on["eleven_right"] < 10.5
    # the headline is the last capture's; the early one has its own numbers, and no verdict of its own
    assert press["eleven_right"] == eve["eleven_right"] and early_on["ships"] is False
    assert early_on["z_vs_record_model"] is None or early_on["z_vs_record_model"] < lp.Z_GATE

    # a distance with too few club-matches behind it has no verdict, whatever it measured
    monkeypatch.setattr(lp, "PRESS_MIN_BAND_MATCHES", 60)
    again = lp.validate(squads, press=press_index(rows), write=False, train_from="2024-2025")["press"]
    assert again["ships"] is True and again["by_lead"]["18-42h"]["ships"] is False


def test_a_page_with_too_little_behind_it_does_not_ship(flips, small_floors, light_fit, monkeypatch):
    squads, played = flips
    record_only = lp.validate(squads, write=False, train_from="2024-2025")
    assert record_only["press"] == {"ships": False, "reason": "no press capture on file", "club_matches": 0}

    # captures of the last season only: nothing to learn the page from before the season that would be scored
    result = lp.validate(squads, press=_the_page(played, since="2026"), write=False, train_from="2024-2025")
    press = result["press"]
    assert press["ships"] is False and press["club_matches"] == 0 and press["own_eleven_right"] == 11.0
    assert press["reason"] == "no season with captures to score after 20 club-matches to learn from"
    # the record's own verdict is the same with or without a page on file
    assert result["gate"] == record_only["gate"]

    # enough to learn from, too few club-matches scored for a verdict
    monkeypatch.setattr(lp, "MIN_GATE_MATCHES", 100)
    result = lp.validate(squads, press=_the_page(played), write=False, train_from="2024-2025")
    assert result["press"]["club_matches"] == 48 and result["press"]["ships"] is False
    assert result["press"]["z_vs_record_model"] > lp.Z_GATE  # the measurement is there; the verdict waits


def test_the_out_rule_holds_only_while_the_men_listed_out_do_not_start(flips, small_floors):
    squads, played = flips
    histories = lp.club_histories(squads)
    # 13 never starts, 1 always does: half of the men "listed out" started
    block = lp._press_backtest(histories, _the_page(played, out=[13, 1]), None, "2024-2025")
    rule = block["out_rule"]
    assert (rule["n"], rule["started"], rule["holds"]) == (144, 0.5, False)
    assert rule["by_lead"]["18-42h"]["holds"] is False and rule["by_lead"]["18-42h"]["started"] == 0.5
    assert block["own_eleven_right"] == 10.0  # the page had the wrong keeper every week
    assert block["reason"] == "the record's model has nothing scored to compare with" and block["ships"] is False
    few = lp._press_backtest(histories, _the_page(played, since="2026-10", out=[13]), None, "2024-2025")
    assert few["out_rule"]["started"] == 0.0 and few["out_rule"]["n"] < 30 and few["out_rule"]["holds"] is False


def test_the_out_rule_is_scored_on_the_eleven_it_would_serve(flips, small_floors):
    """The rate says the listed men do not start; the rule is also held against
    the eleven: the record's model with those men left out, beside itself."""
    squads, played = flips
    histories = lp.club_histories(squads)
    record = lp.training_rows(histories, lp.NEXT, "2024-2025")
    scored = record[record["season"] == "2026-2027"].copy()
    scored["p"] = scored["ew_start"]  # the record's model here: who has been starting

    # a page that lists the first keeper as out every week, while he starts every week
    wrong = lp._press_backtest(histories, _the_page(played, since="2026", out=[1]), scored, "2024-2025")["out_rule"]
    assert wrong["started"] == 1.0 and wrong["holds"] is False
    assert wrong["club_matches"] == 24 and wrong["elevens_changed"] == 24 and wrong["eleven_gain"] == -1.0
    assert wrong["eleven_right"] == wrong["eleven_right_without_the_rule"] - 1 and wrong["z_eleven"] is None

    # a man who never starts and whom the model never picks: nothing changes, and the rule may stand
    harmless = lp._press_backtest(histories, _the_page(played, since="2026", out=[13]), scored, "2024-2025")["out_rule"]
    assert harmless["started"] == 0.0 and harmless["elevens_changed"] == 0 and harmless["eleven_gain"] == 0.0

    # ... and the same question is asked of the list read at each distance (this page is read 20 hours out)
    assert (wrong["by_lead"]["18-42h"]["club_matches"], wrong["by_lead"]["18-42h"]["eleven_gain"]) == (24, -1.0)
    assert wrong["by_lead"]["18-42h"]["holds"] is False
    assert harmless["by_lead"]["18-42h"]["eleven_gain"] == 0.0 and harmless["by_lead"]["90-192h"]["club_matches"] == 0

    # enough men listed and none started, but the eleven is worse with the rule than without: it does not hold
    def costly(_histories, _press, _scored):
        return {"club_matches": 24, "elevens_changed": 5, "eleven_right": 8.0, "eleven_right_without_the_rule": 8.1,
                "eleven_gain": -0.1, "z_eleven": -1.2, "by_lead": {}}  # fmt: skip

    # the newest list costs nothing, the list read at this distance does: the rule holds, and not at this distance
    def costly_this_far(_histories, _press, _scored):
        return {"club_matches": 24, "elevens_changed": 0, "eleven_right": 8.1, "eleven_right_without_the_rule": 8.1,
                "eleven_gain": 0.0, "z_eleven": None,
                "by_lead": {"18-42h": {"club_matches": 24, "eleven_gain": -0.2, "z_eleven": -1.0}}}  # fmt: skip

    original = lp._out_rule_elevens
    page = _the_page(played, since="2026", out=[13, 99])
    try:
        lp._out_rule_elevens = costly
        held = lp._press_backtest(histories, page, scored, "2024-2025")["out_rule"]
        lp._out_rule_elevens = costly_this_far
        split = lp._press_backtest(histories, page, scored, "2024-2025")["out_rule"]
    finally:
        lp._out_rule_elevens = original
    assert held["n"] >= 30 and held["started"] == 0.0 and held["eleven_gain"] == -0.1 and held["holds"] is False
    # a distance whose own list was not asked the second question does not hold either
    assert held["by_lead"]["18-42h"]["started"] == 0.0 and held["by_lead"]["18-42h"]["holds"] is False
    assert split["holds"] is True
    assert split["by_lead"]["18-42h"]["eleven_gain"] == -0.2 and split["by_lead"]["18-42h"]["holds"] is False
    # with the real measurement the same page holds at the distance it was read from
    real = lp._press_backtest(histories, page, scored, "2024-2025")["out_rule"]
    assert real["holds"] is True and real["by_lead"]["18-42h"]["holds"] is True
    assert real["by_lead"]["18-42h"]["club_matches"] == 24 and real["by_lead"]["18-42h"]["eleven_gain"] == 0.0


def test_no_file_or_no_press_block_is_neither_verdict(tmp_path):
    closed = {
        "ships": False, "ships_leads": [], "measured_by_lead": [], "out_rule": False, "out_rule_leads": [],
        "eleven_right": None, "record_model_eleven_right": None, "club_matches": None,
    }  # fmt: skip
    assert lp.read_press_gate(tmp_path / "missing.json") == closed
    (tmp_path / "old.json").write_text(json.dumps({"gate": {"1": {"passed": True}}}))  # a file from before the press
    assert lp.read_press_gate(tmp_path / "old.json") == closed
    (tmp_path / "odd.json").write_text(json.dumps({"press": "yes", "gate": []}))
    assert lp.read_press_gate(tmp_path / "odd.json") == closed
    # a verdict written before the distances were scored names none: the model is served at no distance
    before = {"ships": True, "by_lead": {"18-42h": {"club_matches": 80, "eleven_right": 8.8}}, "out_rule": {"holds": True}}
    (tmp_path / "before.json").write_text(json.dumps({"press": before}))
    read = lp.read_press_gate(tmp_path / "before.json")
    assert read["ships"] is True and read["ships_leads"] == [] and read["out_rule_leads"] == []
    assert read["measured_by_lead"] == []
    # ... and a distance that ships under a whole that does not is not served either
    held = {"ships": False, "by_lead": {"18-42h": {"lo": 18.0, "hi": 42.0, "ships": True}}}
    (tmp_path / "held.json").write_text(json.dumps({"press": held}))
    assert lp.read_press_gate(tmp_path / "held.json")["ships_leads"] == []
    assert lp.read_press_gate(tmp_path / "held.json")["measured_by_lead"] == []


def test_a_gate_is_taken_again_when_the_press_table_has_grown_a_round_past_it(tmp_path):
    """The press model is fitted on every capture on disk, its verdict is the
    gate file's: captures recovered from the archive land for days after a
    gate was taken, and a distance a few club-matches short of its floor
    stayed on the record's model until the weekly job."""
    now = pd.Timestamp("2026-12-07T12:00:00", tz="UTC")
    rows = []
    for n in range(30):  # thirty club-matches played, one still to play
        rows += press_rows(100 + n, "Inter", f"2026-11-{1 + n % 28:02d}T19:45:00", 20, PAGE_XI, PAGE_BENCH)
    rows += press_rows(900, "Inter", "2026-12-12T19:45:00", 60, PAGE_XI, PAGE_BENCH)
    index = press_index(rows)
    assert len(index) == 31 and index.played(now) == 30
    assert index.played(pd.Timestamp("2026-12-13")) == 31  # a naive time is UTC
    # a page of the eve recovered for a match that had one of the day before is a reading more (the eve's
    # verdict is counted on it); a second page at the same distance is not
    eve = press_index(rows + press_rows(100, "Inter", "2026-11-01T19:45:00", 9, PAGE_XI, PAGE_BENCH))
    assert len(eve) == 31 and eve.played(now) == 31
    same = press_index(rows + press_rows(100, "Inter", "2026-11-01T19:45:00", 30, PAGE_XI, PAGE_BENCH))
    assert same.played(now) == 30

    gate = tmp_path / "backtest.json"

    def measured_on(count) -> dict | None:
        gate.write_text(json.dumps({"inputs": {"press_played_readings": count}, "press": {"ships": True}}))
        return lp.gate_behind_the_press(gate, index)

    played = index.played()
    assert measured_on(played) is None and measured_on(played - lp.PRESS_REGATE_MORE + 1) is None
    assert measured_on(played - lp.PRESS_REGATE_MORE) == {"measured_on": played - lp.PRESS_REGATE_MORE, "on_file": played}
    # a gate from before the count was kept measured nobody knows how many: taken again, once
    for unknown in (None, "many", True):
        assert measured_on(unknown) == {"measured_on": None, "on_file": played}
    # no gate file, one that is not a gate, no press table: none of them this rule's to mend
    assert lp.gate_behind_the_press(tmp_path / "missing.json", index) is None
    gate.write_text("[]")
    assert lp.gate_behind_the_press(gate, index) is None
    gate.write_text("{cut off")
    assert lp.gate_behind_the_press(gate, index) is None


def test_the_gate_file_says_how_many_readings_of_played_club_matches_it_measured(flips, small_floors, light_fit):
    squads, played = flips
    page = _the_page(played)
    result = lp.validate(squads, press=page, write=False)
    assert result["inputs"]["press_played_readings"] == page.played() > 0
    assert lp.validate(squads, write=False)["inputs"]["press_played_readings"] == 0


# --- the press in the file -----------------------------------------------------------------


def _page_for_the_fixture() -> lp.PressIndex:
    return press_index(press_rows(777, "Inter", KICK, 26, PAGE_XI, PAGE_BENCH))


def test_with_no_verdict_the_pages_eleven_is_listed_beside_ours_and_moves_nothing(world):
    plain = _generate(world)["teams"]["Inter"]
    page = press_index(press_rows(777, "Inter", KICK, 26, PAGE_XI, [12, 13, 9], out=[11]))
    out = _generate(world, press=page)
    inter = out["teams"]["Inter"]
    assert [m["player_id"] for m in inter["predicted_xi"]] == [m["player_id"] for m in plain["predicted_xi"]]
    assert [m["start_pct"] for m in inter["predicted_xi"]] == [m["start_pct"] for m in plain["predicted_xi"]]
    assert inter["unavailable"] == []  # the page says 11 is out; nothing has measured the page's list
    assert 11 in {m["player_id"] for m in inter["predicted_xi"]}

    said = inter["press"]
    assert said["source"] == "gazzetta.it" and said["hours_before_kickoff"] == 26.0 and said["formation"] == "4-4-2"
    assert said["captured_at"] == "2026-12-04T17:45:00+00:00"
    assert said["in_the_model"] is False and said["out_rule"] is False
    assert [m["player_id"] for m in said["eleven"]] == PAGE_XI and said["same_as_predicted"] == 9
    assert [m["name"] for m in said["eleven"] if not m["in_predicted"]] == ["Player 14", "Player 15"]
    assert plain["press"] is None and out["teams"]["Milan"]["press"] is None
    assert out["inputs"]["press_club_matches"] == 1
    # the match after next is not on the page
    assert out["matches"]["Roma vs Inter"]["away_lineup"]["press"] is None


def test_once_the_backtest_says_so_the_eleven_is_the_model_that_reads_the_page(world):
    out = _generate(world, press=_page_for_the_fixture(), press_gate={"ships": True, "out_rule": False})
    inter = out["teams"]["Inter"]
    assert sorted(m["player_id"] for m in inter["predicted_xi"]) == sorted(PAGE_XI)
    assert inter["press"]["in_the_model"] is True and inter["press"]["same_as_predicted"] == 11
    assert {c["out"] for c in inter["changes"]} == {"Player 9", "Player 11"}
    # a club the page was not captured for is the record's own model, as before
    assert sorted(m["player_id"] for m in out["teams"]["Milan"]["predicted_xi"]) == ELEVEN
    assert out["press_gate"] == {"ships": True, "out_rule": False}


def test_a_man_the_page_lists_out_is_left_out_only_while_the_rule_holds(world):
    said = [1, 13, 3, 4, 5, 6, 7, 8, 14, 11, 15]
    page = press_index(press_rows(777, "Inter", KICK, 26, said, [12, 9], out=[10], banned=[2]))
    out = _generate(world, press=page, press_gate={"ships": False, "out_rule": True})
    inter = out["teams"]["Inter"]
    eleven = {m["player_id"] for m in inter["predicted_xi"]}
    assert not {10, 2} & eleven and len(eleven) == 11
    listed = {m["player_id"]: m for m in inter["unavailable"]}
    assert listed[10]["reason"] == "Unavailable" and listed[10]["source"] == "gazzetta 2026-12-04"
    assert listed[2]["reason"] == "Suspension" and listed[2]["type"] == "suspended"
    assert {"out": "Player 10", "reason": "listed out (gazzetta 2026-12-04)"}.items() <= next(
        c for c in inter["changes"] if c["out"] == "Player 10"
    ).items()
    assert inter["press"]["out_rule"] is True and inter["press"]["in_the_model"] is False


def test_a_list_of_men_out_is_used_only_at_a_distance_from_the_kickoff_that_holds(world):
    """A list read four days out is not a list read on the eve: the backtest
    holds each distance on its own men, and the file names the ones that hold."""
    said = [1, 13, 3, 4, 5, 6, 7, 8, 14, 11, 15]
    page = press_index(press_rows(777, "Inter", KICK, 26, said, [12, 9], out=[10]))  # read 26 hours out
    sheet = page.for_fixture("Inter", pd.Timestamp("2026-12-05"), pd.Timestamp("2026-12-04T18:00", tz="UTC"))

    eve_only = {"ships": False, "out_rule": True, "out_rule_leads": [[1.5, 18.0]]}
    assert lp.out_rule_applies(eve_only, sheet) is False
    inter = _generate(world, press=page, press_gate=eve_only)["teams"]["Inter"]
    assert 10 in {m["player_id"] for m in inter["predicted_xi"]} and inter["unavailable"] == []
    assert inter["press"]["out_rule"] is False  # the page's eleven is still listed beside ours

    this_far = {"ships": False, "out_rule": True, "out_rule_leads": [[1.5, 18.0], [18.0, 42.0]]}
    assert lp.out_rule_applies(this_far, sheet) is True
    inter = _generate(world, press=page, press_gate=this_far)["teams"]["Inter"]
    assert 10 not in {m["player_id"] for m in inter["predicted_xi"]} and inter["press"]["out_rule"] is True

    # no distance holds, the rule does not hold, or there is no capture: nobody is left out
    assert lp.out_rule_applies({"out_rule": True, "out_rule_leads": []}, sheet) is False
    assert lp.out_rule_applies({"out_rule": False, "out_rule_leads": [[18.0, 42.0]]}, sheet) is False
    assert lp.out_rule_applies(this_far, None) is False
    assert lp.out_rule_applies({"out_rule": True}, sheet) is True  # a caller's own verdict, with no distances named


def test_the_model_that_reads_the_page_is_served_only_at_a_distance_that_ships(world):
    page = _page_for_the_fixture()  # read 26 hours out
    sheet = page.for_fixture("Inter", pd.Timestamp("2026-12-05"), pd.Timestamp("2026-12-04T18:00", tz="UTC"))

    eve_only = {"ships": True, "ships_leads": [[1.5, 18.0]], "out_rule": False}
    assert lp.press_model_applies(eve_only, sheet) is False
    inter = _generate(world, press=page, press_gate=eve_only)["teams"]["Inter"]
    assert sorted(m["player_id"] for m in inter["predicted_xi"]) == ELEVEN  # the record's own model
    assert inter["press"]["in_the_model"] is False and inter["press"]["same_as_predicted"] == 9

    at_this_distance = {"lo": 18.0, "hi": 42.0, "club_matches": 122, "eleven_right": 8.885,
                        "record_model_eleven_right": 8.508}  # fmt: skip
    on_the_eve = {"lo": 1.5, "hi": 18.0, "club_matches": 90, "eleven_right": 9.111, "record_model_eleven_right": 8.611}
    this_far = {"ships": True, "ships_leads": [[18.0, 42.0]], "out_rule": False,
                "measured_by_lead": [on_the_eve, at_this_distance], "eleven_right": 9.013}  # fmt: skip
    assert lp.press_model_applies(this_far, sheet) is True
    inter = _generate(world, press=page, press_gate=this_far)["teams"]["Inter"]
    assert sorted(m["player_id"] for m in inter["predicted_xi"]) == sorted(PAGE_XI)
    assert inter["press"]["in_the_model"] is True
    # beside an eleven that model made: what it measured at THIS distance, never the headline's 9.013
    quoted = {"hours": [18.0, 42.0], "club_matches": 122, "eleven_right": 8.885, "record_model_eleven_right": 8.508}
    assert inter["press"]["measured"] == quoted == lp.press_measured_at(this_far, sheet)
    assert lp.press_measured_at(eve_only, sheet) is None and lp.press_measured_at(this_far, None) is None
    # an eleven the record's model made quotes nothing, whatever the gate holds for the distance
    beside = _generate(world, press=page, press_gate=eve_only | {"measured_by_lead": [at_this_distance]})
    assert beside["teams"]["Inter"]["press"]["measured"] is None

    assert lp.press_model_applies({"ships": True, "ships_leads": []}, sheet) is False
    assert lp.press_model_applies({"ships": False, "ships_leads": [[18.0, 42.0]]}, sheet) is False
    assert lp.press_model_applies(this_far, None) is False
    assert lp.press_model_applies({"ships": True}, sheet) is True  # a caller's own verdict, with no distances named


def test_a_capture_taken_after_the_run_is_not_read(world):
    late = press_index(press_rows(777, "Inter", KICK, 2, PAGE_XI, PAGE_BENCH))  # 5 December 17:45; the run is the 4th
    assert _generate(world, press=late, press_gate={"ships": True, "out_rule": True})["teams"]["Inter"]["press"] is None


# --- the health check ----------------------------------------------------------------------


NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)


def test_a_cup_tie_played_with_no_sheet_on_file_is_said(tmp_path, monkeypatch):
    from scraper import espn_archive as ea
    from scripts.pipeline import health_check as hc

    table = tmp_path / "cup_lineups.parquet"
    monkeypatch.setattr(lp, "CUP_LINEUPS_PATH", table)
    monkeypatch.setattr(ea, "ARCHIVE_DIR", tmp_path / "espn")
    assert "no table of the team sheets outside the league" in hc._cup_sheets_behind(NOW)[0]

    table.write_bytes(b"")
    events = {
        "9001": {"season": SEASON, "slug": "ita.coppa_italia", "kickoff": NOW - timedelta(hours=40), "completed": True},
        "9002": {"season": SEASON, "slug": "uefa.champions", "kickoff": NOW - timedelta(hours=20), "completed": True},
        "9003": {"season": SEASON, "slug": "club.friendly", "kickoff": NOW + timedelta(days=3), "completed": False},
        "9004": {"season": SEASON, "slug": "uefa.champions", "kickoff": None, "completed": True},
    }
    monkeypatch.setattr(ea, "cup_events", lambda seasons, root=None: events)
    said = hc._cup_sheets_behind(NOW)
    assert len(said) == 1 and "1 match(es) outside the league played more than 36h ago" in said[0]
    assert "ESPN event 9001" in said[0]  # last night's tie is the next ingest's; one with no kickoff is nobody's

    sheet = ea.cup_summary_path(SEASON, "9001")
    sheet.parent.mkdir(parents=True)
    sheet.write_bytes(b"x")
    assert hc._cup_sheets_behind(NOW) == []


def test_the_press_page_is_asked_about_only_while_something_served_reads_it(tmp_path, monkeypatch):
    from scraper import gazzetta_probabili as gz
    from scripts.pipeline import health_check as hc

    gate = tmp_path / "backtest.json"
    monkeypatch.setattr(lp, "BACKTEST_PATH", gate)
    monkeypatch.setattr(gz, "LIVE_STATE_PATH", tmp_path / "live_state.json")
    soon = [{"day": pd.Timestamp("2026-12-05")}]
    far = [{"day": pd.Timestamp("2026-12-12")}]

    # nothing served reads the page: nothing to say, however long ago it was read
    assert hc._press_behind(NOW, soon) == ([], {"in_the_model": False, "out_rule": False})

    gate.write_text(json.dumps({"press": {"ships": True, "out_rule": {"holds": False}}}))
    problems, info = hc._press_behind(NOW, soon)
    assert info == {"in_the_model": True, "out_rule": False, "read_hours_ago": None, "page_empty": False}
    assert "were last read never (limit 14h, last attempt: none)" in problems[0]

    def asked(hours_ago: float, outcome: str, answered_hours_ago: float | None = None) -> None:
        state = {"asked_at": (NOW - timedelta(hours=hours_ago)).isoformat(), "outcome": outcome}
        if answered_hours_ago is not None:
            state["answered_at"] = (NOW - timedelta(hours=answered_hours_ago)).isoformat()
        gz.LIVE_STATE_PATH.write_text(json.dumps(state))

    asked(1, "refused", answered_hours_ago=20)
    problems, info = hc._press_behind(NOW, soon)
    assert "last read 20h ago (limit 14h, last attempt: refused) with a fixture inside 3 days" in problems[0]
    assert info["read_hours_ago"] == 20.0
    assert hc._press_behind(NOW, far)[0] == []  # no round close: the page has nothing new to say
    asked(1, "unchanged", answered_hours_ago=1)
    assert hc._press_behind(NOW, soon)[0] == []
    # a page whose layout changed is fetched every two hours and has not ANSWERED since the last one that parsed
    asked(1, "unparsed", answered_hours_ago=26)
    assert "last read 26h ago (limit 14h, last attempt: unparsed, the page holds line-ups the parser cannot read" in (
        hc._press_behind(NOW, soon)[0][0]
    )

    # From a round's last kickoff until the paper writes the next one the page is up and empty: asked and
    # answered that way, it is not a problem three days out (it was a warning on every normal week) ...
    in_three_days = [{"day": pd.Timestamp("2026-12-07")}]
    asked(1, "no_lineups", answered_hours_ago=30)
    problems, info = hc._press_behind(NOW, in_three_days)
    assert problems == [] and info["page_empty"] is True and info["read_hours_ago"] == 30.0
    # ... it is one the day before a fixture, when every capture on file holds line-ups
    assert "last attempt: no_lineups, the page is up with no line-ups in it) with a fixture" in (
        hc._press_behind(NOW, soon)[0][0]
    )
    assert len(hc._press_behind(NOW, in_three_days + soon)[0]) == 1
    # ... and a reader that has stopped asking is behind, whatever the page said when it last looked
    asked(20, "no_lineups", answered_hours_ago=30)
    assert len(hc._press_behind(NOW, in_three_days)[0]) == 1
    # any other outcome three days out is still said (a refusal, a page nobody can parse)
    asked(1, "refused", answered_hours_ago=30)
    assert len(hc._press_behind(NOW, in_three_days)[0]) == 1

    # the out rule alone is a reader too
    gate.write_text(json.dumps({"press": {"ships": False, "out_rule": {"holds": True}}}))
    asked(30, "new", answered_hours_ago=30)
    assert len(hc._press_behind(NOW, soon)[0]) == 1


# --- the other desks: numbers to watch ----------------------------------------------------------


def test_another_desks_eleven_is_scored_against_the_sheets_and_is_no_gate(flips, small_floors, light_fit):
    """Each desk's own eleven on the club-matches played since its readings are
    kept, on its newest reading and by distance from the kickoff; the press's
    own eleven on the same club-matches beside it. Nothing reads the verdict:
    the gate and the press's are what they were without it."""
    squads, played = flips
    histories = lp.club_histories(squads, None)
    last = sorted(played, key=lambda row: row[2])[-6:]  # the last three matches of each of the two clubs
    rows, page = [], []
    for n, (mid, club, day, eleven, bench) in enumerate(last):
        wrong = [*eleven[:-1], bench[0]]  # the desk has one man wrong three days out and none on the eve
        rows += press_rows(mid, club, f"{day}T14:00:00", 60, wrong, bench[1:])
        if n % 2 == 0:
            rows += press_rows(mid, club, f"{day}T14:00:00", 9, eleven, bench)
        page += press_rows(mid, club, f"{day}T14:00:00", 20, [*eleven[:-2], *bench[:2]], bench[2:])
    rows += press_rows(9999, "Inter", "2027-06-01T14:00:00", 20, ELEVEN, BENCH)  # a fixture: nothing to score yet
    desk = pd.DataFrame(rows).assign(start_pct=90.0)
    desk["player_id"] = desk["player_id"].astype("Int64")

    out = lp.desks_record(histories, {"fantacalcio": desk, "sosfanta": desk.iloc[0:0]}, press_index(page))
    block = out["fantacalcio"]
    assert block["readings"] == desk["captured_at"].nunique() and block["club_matches"] == 6
    assert block["eleven_right"] == pytest.approx(10.5)  # three club-matches on the eve's reading, three on the early one
    assert block["by_lead"] == {
        "1.5-18h": {"club_matches": 3, "eleven_right": 11.0},
        "42-90h": {"club_matches": 6, "eleven_right": 10.0},
    }
    assert block["press_club_matches"] == 6 and block["press_eleven_right"] == pytest.approx(9.0)
    assert block["since"] == pd.Timestamp(desk["captured_at"].min()).isoformat()
    # a desk with no reading kept is said as that: a count of nothing, a mean of nobody
    assert out["sosfanta"] == {
        "readings": 0, "since": None, "club_matches": 0, "eleven_right": None, "press_eleven_right": None,
        "press_club_matches": 0, "by_lead": {},
    }  # fmt: skip
    assert lp.desks_record(histories, None) == {}

    with_desks = lp.validate(squads, desks={"fantacalcio": desk}, write=False)
    without = lp.validate(squads, write=False)
    assert with_desks["desks"]["fantacalcio"]["club_matches"] == 6 and without["desks"] == {}
    assert with_desks["gate"] == without["gate"] and with_desks["press"] == without["press"]
