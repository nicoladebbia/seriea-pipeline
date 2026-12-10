"""The line-up predictor: a start probability from the match record.

What these hold, each found or decided while it was built (2026-12-05):

- a fixture is served on the row it is trained on once played, and that row
  reads nothing of the match it predicts;
- a ban is a feature of the NEXT match only, at the yellow counts the record
  says (5 / 10 / 15 within a season), and a banned or listed-out man is not in
  the eleven and is named with the reason;
- the eleven fills the club's shape: one keeper, in goal, and no fourth
  centre-back drawn at centre-forward;
- no passed backtest, no start probability in the file (the eleven is still
  listed);
- a club's second unplayed fixture is provisional and its third says nothing;
  what was said before a played match is not rewritten after it.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from scripts.prediction import lineup_predictor as lp

SHAPES = {
    "4-4-2": ["G", "LB", "CD-L", "CD-R", "RB", "LM", "CM-L", "CM-R", "RM", "CF-L", "CF-R"],
    "3-5-2": ["G", "CD-L", "CD", "CD-R", "LM", "CM-L", "CM", "CM-R", "RM", "CF-L", "CF-R"],
}


class Record:
    """A little match record: every `play` is one match, the club's sheet and a
    filler opponent's."""

    def __init__(self) -> None:
        self.squads: list[dict] = []
        self.stats: list[dict] = []
        self.next_id = 1000
        self.names: dict[int, str] = {}

    def _side(self, mid, day, team, eleven, bench, shape, lines, yellow, red, came_on, two_cautions=frozenset()):
        season = lp._season_of(pd.Timestamp(day))
        for pid, place in zip(eleven, SHAPES[shape], strict=True):
            self.squads.append(
                {
                    "match_id": mid,
                    "season": season,
                    "date": day,
                    "team": team,
                    "formation": shape,
                    "player_id": pid,
                    "player_name": self.names.get(pid, f"Player {pid}"),
                    "shirt_number": pid % 100,
                    "role": "starter",
                    "position": lp._SLOT_LINE[place],
                    "position_detail": place,
                    "formation_place": 1,
                }
            )
            self.stats.append(
                {
                    "match_id": mid,
                    "team": team,
                    "player_id": pid,
                    "minutes": 90.0,
                    "goals": 0.0,
                    "xg": 0.1,
                    "yellow_cards": float(pid in yellow),
                    "red_cards": float(pid in red or pid in two_cautions),
                    "second_yellow": float(pid in two_cautions),
                }
            )
        for pid in bench:
            self.squads.append(
                {
                    "match_id": mid,
                    "season": season,
                    "date": day,
                    "team": team,
                    "formation": shape,
                    "player_id": pid,
                    "player_name": self.names.get(pid, f"Player {pid}"),
                    "shirt_number": pid % 100,
                    "role": "sub",
                    "position": lines.get(pid),
                    "position_detail": "SUB",
                    "formation_place": 0,
                }
            )
            if pid in came_on:  # a man who never came on has no row in the player table
                self.stats.append(
                    {
                        "match_id": mid,
                        "team": team,
                        "player_id": pid,
                        "minutes": 20.0,
                        "goals": 0.0,
                        "xg": 0.0,
                        "yellow_cards": float(pid in yellow),
                        "red_cards": float(pid in red or pid in two_cautions),
                        "second_yellow": float(pid in two_cautions),
                    }
                )

    def play(
        self,
        day,
        team,
        eleven,
        bench=(),
        *,
        opponent="Filler",
        shape="4-4-2",
        lines=None,
        yellow=(),
        red=(),
        came_on=(),
        two_cautions=(),
    ):
        """``two_cautions``: sent off for a second yellow. The feed gives such a
        man a yellow card on some rows and none on others: name him in
        ``yellow`` too for the first kind."""
        mid = self.next_id
        self.next_id += 1
        self._side(
            mid,
            day,
            team,
            list(eleven),
            list(bench),
            shape,
            lines or {},
            set(yellow),
            set(red),
            set(came_on),
            frozenset(two_cautions),
        )
        self._side(mid, day, opponent, list(range(9001, 9012)), [], "4-4-2", {}, set(), set(), set())
        return mid

    def frame(self, listed: dict[int, str] | None = None) -> pd.DataFrame:
        profile = None
        if listed is not None:
            profile = pd.DataFrame({"player_id": list(listed), "listed_position": list(listed.values())})
        return lp.squads_frame(pd.DataFrame(self.squads), pd.DataFrame(self.stats), profile)


def days(start: str, n: int, every: int = 7) -> list[str]:
    first = pd.Timestamp(start)
    return [(first + pd.Timedelta(every * i, "D")).strftime("%Y-%m-%d") for i in range(n)]


ELEVEN = list(range(1, 12))  # 1 keeper, 2-5 defenders, 6-9 midfielders, 10-11 forwards
BENCH = [12, 13, 14, 15]  # 12 keeper, 13 defender, 14 midfielder, 15 forward
BENCH_LINES = {12: "G", 13: "D", 14: "M", 15: "F"}


def rotating(rec: Record, team: str, dates: list[str], **kw) -> None:
    """A season of sheets with real rotation: 14 takes 9's place every third
    match and 15 takes 11's every other one."""
    for i, day in enumerate(dates):
        eleven, bench = list(ELEVEN), list(BENCH)
        if i % 3 == 2:
            eleven[8], bench[2] = 14, 9
        if i % 2 == 1:
            eleven[10], bench[3] = 15, 11
        lines = {**BENCH_LINES, 9: "M", 11: "F"}
        rec.play(day, team, eleven, bench, lines=lines, came_on={bench[2]}, **kw)


class ByHabit:
    """Stands in for the fitted model: a man's start probability is how often he
    started lately, and a man who only sat on the bench has a small one."""

    def __init__(self, horizon: int = lp.NEXT, features: list[str] | None = None) -> None:
        self.cols = features or lp.FEATURES[horizon]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = np.maximum(x[:, self.cols.index("ew_start")], 0.05 * x[:, self.cols.index("ew_squad")])
        if "pr_xi" in self.cols:  # the model that reads the press: the page's eleven, then habit
            xi, bench = x[:, self.cols.index("pr_xi")], x[:, self.cols.index("pr_bench")]
            p = np.where(xi == 1, 0.9 + 0.05 * p, np.where(bench == 1, 0.1 * p, 0.5 * p))
        return np.column_stack([1 - p, p])


# --- the row ------------------------------------------------------------------


def test_a_fixture_is_served_on_the_row_it_is_trained_on_once_played():
    dates = days("2026-08-22", 14)
    rec = Record()
    rotating(rec, "Inter", dates, yellow={3})
    full = lp.club_histories(rec.frame())["Inter"]

    for i in (4, 9, 13):
        trained = full.rows(i, season="2026-2027", rest_days=7.0, labels_at=i)
        before = Record()  # the record as it stood before match i was played
        rotating(before, "Inter", dates[:i], yellow={3})
        hist = lp.club_histories(before.frame())["Inter"]
        served = hist.rows(len(hist.matches), season="2026-2027", rest_days=7.0)
        assert "y" not in served.columns
        pd.testing.assert_frame_equal(
            trained.drop(columns="y").sort_values("player_id").reset_index(drop=True),
            served.sort_values("player_id").reset_index(drop=True),
        )


def test_the_row_reads_nothing_of_the_match_it_predicts():
    dates = days("2026-08-22", 8)
    as_played, otherwise = Record(), Record()
    rotating(as_played, "Inter", dates)
    rotating(otherwise, "Inter", dates[:7])
    # the same fixture with another eleven, a sending-off and a booking
    otherwise.play(dates[7], "Inter", [12, 13, 3, 4, 5, 6, 7, 8, 14, 10, 15], [1, 2, 9, 11], red={3}, yellow={4})
    a = lp.club_histories(as_played.frame())["Inter"].rows(7, season="2026-2027", rest_days=7.0, labels_at=7)
    b = lp.club_histories(otherwise.frame())["Inter"].rows(7, season="2026-2027", rest_days=7.0, labels_at=7)
    a, b = (f.sort_values("player_id").reset_index(drop=True) for f in (a, b))
    pd.testing.assert_frame_equal(a.drop(columns="y"), b.drop(columns="y"))
    assert not a["y"].equals(b["y"])  # only the label is the match's own


def test_a_man_on_the_sheet_who_never_came_on_has_zero_minutes_and_a_started_man_his_ninety():
    rec = Record()
    rec.play("2026-09-01", "Inter", ELEVEN, BENCH, came_on={14})
    frame = rec.frame()
    inter = frame[frame["team"] == "Inter"].set_index("player_id")
    assert inter.loc[1, "minutes"] == 90 and inter.loc[14, "minutes"] == 20 and inter.loc[13, "minutes"] == 0
    assert inter.loc[1, "started"] == 1 and inter.loc[13, "started"] == 0
    assert set(inter["opponent"]) == {"Filler"}


def test_a_record_that_cannot_be_read_as_squads_says_which_file_and_why(tmp_path):
    with pytest.raises(lp.LineupRecordUnusable, match="lineups.parquet is not on disk"):
        lp.load_squads(tmp_path / "lineups.parquet", tmp_path / "stats.parquet", tmp_path / "players.parquet")
    pd.DataFrame({"match_id": [1], "team": ["Inter"]}).to_parquet(tmp_path / "lineups.parquet")
    pd.DataFrame({"match_id": [1]}).to_parquet(tmp_path / "stats.parquet")
    with pytest.raises(lp.LineupRecordUnusable, match="has no column season"):
        lp.load_squads(tmp_path / "lineups.parquet", tmp_path / "stats.parquet", tmp_path / "players.parquet")


def test_a_player_table_built_before_second_yellows_were_told_apart_is_named_not_read(tmp_path):
    """The ban count needs to know which sendings-off were two cautions. A table
    without the column would count them, and the reader would never say so."""
    rec = Record()
    rec.play("2026-09-01", "Inter", ELEVEN, BENCH)
    pd.DataFrame(rec.squads).to_parquet(tmp_path / "lineups.parquet")
    pd.DataFrame(rec.stats).drop(columns="second_yellow").to_parquet(tmp_path / "stats.parquet")
    with pytest.raises(lp.LineupRecordUnusable, match=r"stats.parquet has no column second_yellow \(run .*--full\)"):
        lp.load_squads(tmp_path / "lineups.parquet", tmp_path / "stats.parquet", tmp_path / "players.parquet")
    pd.DataFrame(rec.stats).to_parquet(tmp_path / "stats.parquet")
    assert len(lp.load_squads(tmp_path / "lineups.parquet", tmp_path / "stats.parquet", tmp_path / "players.parquet"))


# --- bans -----------------------------------------------------------------------


def test_a_ban_is_the_fifth_yellow_of_the_season_or_a_red_in_the_last_match():
    dates = days("2026-08-22", 6)
    rec = Record()
    for i, day in enumerate(dates):
        # 3 is booked in every match (his fifth in match 4), 4 in the last four (his fourth), 5 is sent off in match 5
        rec.play(day, "Inter", ELEVEN, BENCH, yellow={3} | ({4} if i >= 1 else set()), red={5} if i == 5 else set())
    hist = lp.club_histories(rec.frame())["Inter"]

    after_five = hist.rows(5, season="2026-2027", rest_days=7.0).set_index("player_id")
    assert after_five.loc[3, "yel_ban"] == 1 and after_five.loc[4, "yel_ban"] == 0
    assert after_five["red_last"].sum() == 0

    after_six = hist.rows(6, season="2026-2027", rest_days=7.0).set_index("player_id")
    assert after_six.loc[5, "red_last"] == 1
    assert after_six.loc[3, "yel_ban"] == 0  # his sixth: the count is past the ban
    assert after_six.loc[4, "yel_ban"] == 1  # and this is the other man's fifth

    # the ban earned in a season's last match is served in the next season's first
    # (35 such starters since 2017-18: none started the opener) ...
    opener = hist.rows(5, season="2027-2028", rest_days=80.0).set_index("player_id")
    assert opener.loc[3, "yel_ban"] == 1 and opener["long_gap"].eq(1).all()
    assert hist.rows(6, season="2027-2028", rest_days=80.0).set_index("player_id").loc[5, "red_last"] == 1
    # ... but a club back after a season elsewhere served it there
    back = hist.rows(6, season="2028-2029", rest_days=400.0).set_index("player_id")
    assert back.loc[4, "yel_ban"] == 0 and back.loc[5, "red_last"] == 0

    # the match after next: the ban is served in the match between, so it is not an input at all
    assert not {"yel_ban", "red_last", "red_before"} & set(lp.FEATURES[lp.AFTER])
    assert {"yel_ban", "red_last", "red_before"} <= set(lp.FEATURES[lp.NEXT])


def test_the_bans_of_a_season_fall_at_the_fifth_tenth_fourteenth_caution_not_every_fifth():
    """The ladder shortens (5, 10, 14, 17, 19, then every caution). "Every fifth"
    put the third ban at 15: measured on the record, a man starts the match
    after his 14th caution 2 times in 7 and after his 12th or 13th 85-93%."""
    assert [n for n in range(1, 23) if lp.is_ban_count(n)] == [5, 10, 14, 17, 19, 20, 21, 22]
    assert [lp.cautions_to_ban(n) for n in (0, 3, 4, 5, 9, 12, 13, 14, 16, 18, 19, 25)] == [
        5, 2, 1, 5, 1, 2, 1, 3, 1, 1, 1, 1,
    ]  # fmt: skip

    dates = days("2026-08-22", 16, every=7)
    rec = Record()
    for day in dates:
        rec.play(day, "Inter", ELEVEN, BENCH, yellow={3})  # booked in every match
    hist = lp.club_histories(rec.frame())["Inter"]

    def banned_after(n: int) -> bool:
        return bool(hist.rows(n, season="2026-2027", rest_days=7.0).set_index("player_id").loc[3, "yel_ban"])

    assert [n for n in range(1, 17) if banned_after(n)] == [5, 10, 14]


def test_the_count_starts_again_with_the_season_and_follows_the_man_to_another_club():
    """The count was the club's: a man who moved in January started again at
    zero. Measured since 2017-18: 33 bans fell on a count the club tally had at
    2-4 (none of those men started the next match) and 10 "bans" on a real count
    of 6-8 (9 of them started)."""
    rec = Record()
    autumn = days("2026-08-22", 3)
    winter = days("2027-01-16", 3)
    for day in autumn:
        rec.play(day, "Torino", ELEVEN, BENCH, yellow={3})  # three cautions at his first club
        rec.play(day, "Inter", list(range(101, 112)), [])
    for day in winter:
        rec.play(day, "Inter", [101, 102, 3, *range(104, 112)], [], yellow={3} if day != winter[2] else set())
    inter = lp.club_histories(rec.frame())["Inter"]

    at = {n: inter.rows(n, season="2026-2027", rest_days=7.0).set_index("player_id") for n in (4, 5, 6)}
    assert at[4].loc[3, "yel_ban"] == 0  # his fourth of the season, the first at Inter
    assert at[5].loc[3, "yel_ban"] == 1  # the fifth: banned, on a club tally of two
    assert at[6].loc[3, "yel_ban"] == 0  # no card in the last match
    lineup = lp.predict_club(inter, ByHabit(), fixture_day=pd.Timestamp("2027-02-06"), rest_days=7.0)
    assert next(p for p in lineup["predicted_xi"] if p["player_id"] == 3)["season_yellows"] == 5
    assert lineup["yellow_cards"]["3"]["yellows"] == 5 and lineup["yellow_cards"]["3"]["next_ban_at"] == 10

    # next season he starts from nothing
    rec.play("2027-08-21", "Inter", [101, 102, 3, *range(104, 112)], [], yellow={3})
    again = lp.club_histories(rec.frame())["Inter"]
    assert again.season_yellows[-1, again.column[3]] == 1


def test_a_name_the_two_feeds_spell_differently_is_one_name():
    assert lp._fold("Kenan Yıldız") == lp._fold("Kenan Yildiz") == "kenan yildiz"
    assert lp._fold("Morten Hjulmand") == "morten hjulmand" and lp._fold("Jens Stryger Larsen") == "jens stryger larsen"
    assert lp._fold("Rasmus Højlund") == "rasmus hojlund" and lp._fold("Piotr Zieliński") == "piotr zielinski"
    assert lp._fold("Łukasz Skorupski") == "lukasz skorupski"


def test_the_cautions_of_a_sending_off_for_two_yellows_do_not_count_toward_the_ban():
    """Measured on the record since 2017-18: counted, the men with such a match
    behind them started 40% of the matches after their "fifth" caution; left
    out, 3% (and 78% after the sixth). The feed gives the match one yellow card
    on some rows and none on others, so the flag decides, not the card count."""
    dates = days("2026-08-22", 6)
    rec = Record()
    for i, day in enumerate(dates):
        # 3 and 4 are booked in the first four matches; in the fifth both are sent off
        # for a second yellow (3's row carries a yellow card, 4's does not); booked again in the sixth
        rec.play(
            day,
            "Inter",
            ELEVEN,
            BENCH,
            yellow={3, 4} if i < 4 or i == 5 else {3} if i == 4 else set(),
            two_cautions={3, 4} if i == 4 else set(),
        )
    hist = lp.club_histories(rec.frame())["Inter"]

    after_sending_off = hist.rows(5, season="2026-2027", rest_days=7.0).set_index("player_id")
    assert after_sending_off.loc[[3, 4], "red_last"].tolist() == [1, 1]  # the red card is the ban
    assert after_sending_off.loc[[3, 4], "yel_ban"].tolist() == [0, 0]  # not a fifth caution

    after_the_next_booking = hist.rows(6, season="2026-2027", rest_days=7.0).set_index("player_id")
    assert after_the_next_booking.loc[[3, 4], "yel_ban"].tolist() == [1, 1]  # THIS is the fifth

    lineup = lp.predict_club(hist, ByHabit(), fixture_day=pd.Timestamp("2026-10-03"), rest_days=7.0)
    gone = {u["player_id"]: u["description"] for u in lineup["unavailable"]}
    assert gone == {3: "Yellow card no. 5 v Filler", 4: "Yellow card no. 5 v Filler"}
    assert lineup["yellow_cards"]["3"] == {
        "name": "Player 3",
        "yellows": 5,
        "reds": 1,
        "next_ban_at": 10,
        "risk_level": "low",
    }


def test_a_banned_man_is_not_in_the_eleven_and_is_named_with_the_match_that_banned_him():
    dates = days("2026-08-22", 6)
    rec = Record()
    rec.names.update({10: "Lautaro Martínez", 15: "Pio Esposito"})
    for i, day in enumerate(dates):
        rec.play(day, "Inter", ELEVEN, BENCH, lines=BENCH_LINES, red={10} if i == 5 else set(), opponent="Genoa")
    hist = lp.club_histories(rec.frame())["Inter"]

    lineup = lp.predict_club(hist, ByHabit(), fixture_day=pd.Timestamp("2026-10-03"))
    eleven = [p["player_id"] for p in lineup["predicted_xi"]]
    assert len(eleven) == 11 and 10 not in eleven and 15 in eleven  # the forward on the bench takes the place
    assert lineup["unavailable"] == [
        {
            "name": "Lautaro Martínez",
            "player_id": 10,
            "position": "F",
            "reason": "Suspension",
            "description": "Red card v Genoa",
            "type": "suspended",
            "expected_return": None,
            "source": "match record",
        }
    ]
    assert lineup["changes"] == [{"out": "Lautaro Martínez", "in": "Pio Esposito", "reason": "suspended"}]
    assert 10 not in [p["player_id"] for p in lineup["bench"]]
    # the match after next is predicted on the same history with no ban: he is back
    later = lp.predict_club(hist, ByHabit(lp.AFTER), fixture_day=pd.Timestamp("2026-10-10"), horizon=lp.AFTER)
    assert 10 in [p["player_id"] for p in later["predicted_xi"]] and later["unavailable"] == []
    assert later["provisional"] is True and lineup["provisional"] is False


def test_a_man_one_yellow_from_a_ban_is_flagged_and_the_count_is_the_seasons():
    dates = days("2026-08-22", 5)
    rec = Record()
    for i, day in enumerate(dates):
        rec.play(day, "Inter", ELEVEN, BENCH, yellow={3} if i < 4 else set())
    lineup = lp.predict_club(lp.club_histories(rec.frame())["Inter"], ByHabit(), fixture_day=pd.Timestamp("2026-09-26"))
    assert lineup["suspension_risk"] == [{"name": "Player 3", "yellows": 4}]
    assert lineup["yellow_cards"]["3"]["risk_level"] == "high" and lineup["yellow_cards"]["3"]["next_ban_at"] == 5
    assert next(p for p in lineup["predicted_xi"] if p["player_id"] == 3)["season_yellows"] == 4


# --- the eleven fills the shape ---------------------------------------------------


def test_four_centre_backs_do_not_make_a_back_three_and_a_centre_forward():
    rec = Record()
    eleven = list(ELEVEN)  # 3-5-2: 1 keeper, 2-4 centre-backs, 5-9 midfield, 10-11 forwards
    for i, day in enumerate(days("2026-08-22", 10)):
        sheet, bench = list(eleven), [12, 13, 14, 15]
        if i % 2 == 1:  # a fourth centre-back shares the right-hand place
            sheet[3], bench[1] = 13, 4
        rec.play(day, "Inter", sheet, bench, shape="3-5-2", lines={**BENCH_LINES, 4: "D"})
    hist = lp.club_histories(rec.frame())["Inter"]
    n = len(hist.matches)
    rows = hist.rows(n, season="2026-2027", rest_days=7.0)
    # the four centre-backs are the likeliest men of all, a forward the least likely of the usual eleven
    rows["p"] = rows["player_id"].map({2: 0.95, 3: 0.95, 4: 0.9, 13: 0.9, 10: 0.6, 11: 0.85}).fillna(0.8)
    rows.loc[rows["player_id"].isin([12, 14, 15]), "p"] = 0.1

    free = set(lp.pick_eleven(rows)["player_id"])
    assert {2, 3, 4, 13} <= free and 10 not in free  # picked freely: four centre-backs, one forward

    placed = lp.choose_eleven(hist, n, rows, "3-5-2")
    assert len(placed) == 11 and len(set(placed.values())) == 11
    backs = [pid for pid, place in placed.items() if place in ("CD-L", "CD", "CD-R")]
    assert len(backs) == 3 and set(backs) < {2, 3, 4, 13}
    assert {10, 11} <= set(placed) and {placed[10], placed[11]} == {"CF-L", "CF-R"}
    assert placed[1] == "G" and list(placed.values()).count("G") == 1


def test_with_the_keeper_out_the_man_in_goal_is_a_keeper_even_one_no_sheet_gives_a_line():
    """One sheet row in nine of a substitute has no line. A reserve keeper who
    has never played is listed that way on every sheet, and without his
    profile's line the place in goal went to an outfield player."""
    rec = Record()
    rec.names.update({1: "Yann Sommer", 12: "Raffaele Di Gennaro"})
    for i, day in enumerate(days("2026-08-22", 6)):
        rec.play(day, "Inter", ELEVEN, BENCH, lines={13: "D", 14: "M", 15: "F"}, red={1} if i == 5 else set())

    hist = lp.club_histories(rec.frame(listed={12: "G", 1: "G", 13: "D"}))["Inter"]
    lineup = lp.predict_club(hist, ByHabit(), fixture_day=pd.Timestamp("2026-10-03"))
    in_goal = [p for p in lineup["predicted_xi"] if p["position_label"] == "GK"]
    assert [p["name"] for p in in_goal] == ["Raffaele Di Gennaro"] and in_goal[0]["position"] == "G"
    assert len(lineup["predicted_xi"]) == 11

    # the sheet's own line wins over the profile's for a man who has one
    assert lp._CODE_LINE[int(hist.line_before[len(hist.matches), hist.column[13]])] == "D"
    blind = lp.club_histories(rec.frame())["Inter"]  # no profile table: nobody knows what he is
    assert int(blind.line_before[len(blind.matches), blind.column[12]]) == 0


def test_a_shape_with_no_places_on_file_is_the_likeliest_keeper_and_ten_others():
    rec = Record()
    rotating(rec, "Inter", days("2026-08-22", 6))
    hist = lp.club_histories(rec.frame())["Inter"]
    rows = hist.rows(6, season="2026-2027", rest_days=7.0)
    rows["p"] = rows["ew_start"]
    placed = lp.choose_eleven(hist, 6, rows, "4-3-3")  # never used by the club
    assert len(placed) == 11 and set(placed.values()) == {None}
    assert sum(1 for pid in placed if pid in (1, 12)) == 1


def test_the_predicted_shape_is_the_one_most_used_in_the_last_five_and_the_latest_on_a_tie():
    rec = Record()
    shapes = ["4-4-2"] * 6 + ["3-5-2", "4-4-2", "3-5-2", "3-5-2"]
    for day, shape in zip(days("2026-08-22", 10), shapes):
        rec.play(day, "Inter", ELEVEN, BENCH, shape=shape)
    hist = lp.club_histories(rec.frame())["Inter"]
    said = lp.predict_formation(hist)
    assert said["predicted"] == "3-5-2" and said["last_used"] == "3-5-2"
    assert said["confidence"] == 0.3 and said["based_on_matches"] == 10  # a share of the last ten, not a probability
    assert said["alternatives"][0] == {"formation": "4-4-2", "count": 7, "pct": 70}
    assert [h["formation"] for h in said["history"]] == ["3-5-2", "3-5-2", "4-4-2", "3-5-2", "4-4-2"]
    # as it stood before the ninth match: two each in the last four, plus one more 4-4-2
    assert lp.predict_formation(hist, 8)["predicted"] == "4-4-2"
    assert lp.predict_formation(hist, 0) == {
        "predicted": None,
        "confidence": None,
        "based_on_matches": 0,
        "alternatives": [],
        "last_used": None,
        "history": [],
    }


def test_the_wide_man_of_a_midfield_is_drawn_where_the_shape_puts_him():
    assert lp._label("LM", "M", "3-5-2") == "LWB" and lp._label("RM", "M", "5-3-2") == "RWB"
    assert lp._label("LM", "M", "4-3-3") == "LCM" and lp._label("RM", "M", "4-4-2") == "RM"
    assert lp._label("G", "G", "4-4-2") == "GK" and lp._label(None, "D", "4-4-2") == "DEF"
    assert lp._label(None, None, "4-4-2") == ""  # a line nobody recorded is not a midfielder


# --- the injury list ----------------------------------------------------------------


def _injuries(directory, stamp: str, rows: list[tuple]) -> None:
    directory.mkdir(exist_ok=True)
    pd.DataFrame(
        rows, columns=["player_name", "team", "injury_type", "expected_return", "is_currently_out"]
    ).to_parquet(directory / f"injuries_{stamp}.parquet")


SQUAD = {1: "Lautaro Martínez", 2: "Josep Martínez", 3: "Hakan Çalhanoğlu", 4: "Nicolò Barella", 5: "Marcus Thuram"}


def test_a_man_on_the_injury_list_is_out_with_the_lists_reason_and_date(tmp_path):
    _injuries(
        tmp_path,
        "2026-12-04",
        [
            ("Hakan Calhanoglu", "Inter", "Muscle injury", "2026-12-23", True),  # accents folded
            ("Barella", "Inter", "Knock", "2026-12-05", True),  # back before the fixture
            ("Marcus Thuram", "Inter", "Flu", None, False),  # listed, not out
            ("Martínez", "Inter", "Ankle", None, True),  # two men of that name: nobody
            ("Marcus Thuram", "Juventus", "Ankle", None, True),  # another club's list
        ],
    )
    out = lp.listed_out(
        "Inter", pd.Timestamp("2026-12-06"), SQUAD, today=pd.Timestamp("2026-12-05"), injuries_dir=tmp_path
    )
    assert out == {
        3: {
            "reason": "Injury",
            "description": "Muscle injury",
            "type": "missing",
            "expected_return": "2026-12-23",
            "source": "transfermarkt 2026-12-04",
        }
    }


def test_the_full_name_settles_a_shared_surname_and_an_old_list_says_nothing(tmp_path):
    _injuries(tmp_path, "2026-12-04", [("Josep Martínez", "Inter", "Muscle contusion", None, True)])
    day = pd.Timestamp("2026-12-06")
    assert list(lp.listed_out("Inter", day, SQUAD, today=pd.Timestamp("2026-12-06"), injuries_dir=tmp_path)) == [2]
    # three days on, nobody has taken a new list: it is not today's news
    assert lp.listed_out("Inter", day, SQUAD, today=pd.Timestamp("2026-12-07"), injuries_dir=tmp_path) == {}
    assert lp.listed_out("Inter", day, SQUAD, today=pd.Timestamp("2026-12-06"), injuries_dir=tmp_path / "no") == {}


def test_a_listed_out_starter_is_left_out_and_the_page_is_told_which_list_said_so():
    rec = Record()
    rec.names.update({7: "Hakan Çalhanoğlu", 14: "Piotr Zielinski"})
    for day in days("2026-08-22", 6):
        rec.play(day, "Inter", ELEVEN, BENCH, lines=BENCH_LINES)
    hist = lp.club_histories(rec.frame())["Inter"]
    listed = {
        7: {
            "reason": "Injury",
            "description": "Muscle injury",
            "type": "missing",
            "expected_return": "2026-12-23",
            "source": "transfermarkt 2026-12-04",
        }
    }
    lineup = lp.predict_club(hist, ByHabit(), fixture_day=pd.Timestamp("2026-10-03"), out=listed)
    eleven = [p["player_id"] for p in lineup["predicted_xi"]]
    assert 7 not in eleven and 14 in eleven and len(eleven) == 11
    assert lineup["unavailable"][0]["name"] == "Hakan Çalhanoğlu"
    assert lineup["unavailable"][0]["source"] == "transfermarkt 2026-12-04"
    assert lineup["changes"] == [
        {"out": "Hakan Çalhanoğlu", "in": "Piotr Zielinski", "reason": "listed out (transfermarkt 2026-12-04)"}
    ]


# --- the backtest and its gate ------------------------------------------------------


def _three_seasons(alternate: bool) -> pd.DataFrame:
    """Three clubs (each with an opponent of its own that never changes its
    eleven), three seasons of twelve matches. With `alternate`, two pairs of
    men take turns match by match: "the last eleven start again" is wrong about
    four men every time, and the turn-taking is there to be learned."""
    rec = Record()
    for club in ("Inter", "Milan", "Roma"):
        for start in ("2024-08-24", "2025-08-23", "2026-08-22"):
            for i, day in enumerate(days(start, 12)):
                eleven, bench = list(ELEVEN), list(BENCH)
                if alternate and i % 2 == 1:
                    eleven[8], bench[2] = 14, 9
                    eleven[10], bench[3] = 15, 11
                rec.play(day, club, eleven, bench, lines={**BENCH_LINES, 9: "M", 11: "F"}, opponent=f"{club} B")
    return rec.frame()


@pytest.fixture(scope="module")
def turn_taking() -> pd.DataFrame:
    return _three_seasons(alternate=True)


def test_the_backtest_is_walk_forward_against_the_last_eleven_and_its_gate_is_the_file(
    turn_taking, tmp_path, monkeypatch
):
    monkeypatch.setattr(lp, "MIN_GATE_MATCHES", 60)
    path = tmp_path / "lineup" / "backtest.json"
    result = lp.validate(turn_taking, out_path=path, train_from="2024-2025")

    block = result["horizons"]["1"]
    assert block["test_seasons"] == ["2025-2026", "2026-2027"]  # never the season the model starts from
    assert block["club_matches"] == 6 * 2 * 12  # the three clubs and their opponents, two seasons
    assert block["brier"] < block["brier_last_eleven"] and block["eleven_right"] > block["last_eleven_right"]
    assert block["skill_vs_last_eleven"] > lp.SKILL_GATE and block["z_vs_last_eleven"] > lp.Z_GATE
    assert 10.5 < block["sum_of_probabilities"] < 11.5  # a squad's probabilities add up to an eleven
    assert result["gate"]["1"]["passed"] is True
    assert result["gate"]["1"]["eleven_right"] == block["eleven_right"]
    assert result["horizons"]["2"]["club_matches"] > 0 and "passed" in result["gate"]["2"]

    on_file = json.loads(path.read_text())
    assert on_file["gate"] == result["gate"] and on_file["train_from"] == "2024-2025"
    gate = lp.read_gate(path)
    assert gate[lp.NEXT]["passed"] is True and set(gate) == {lp.NEXT, lp.AFTER}


def test_too_few_matches_is_not_a_passed_gate(turn_taking, tmp_path):
    # one test season of this record is 72 club-matches: under the floor of 200, whatever the skill
    result = lp.validate(
        turn_taking, out_path=tmp_path / "b.json", train_from="2024-2025", test_seasons=("2026-2027",)
    )
    assert result["horizons"]["1"]["club_matches"] == 72 < lp.MIN_GATE_MATCHES
    assert result["horizons"]["1"]["skill_vs_last_eleven"] > lp.SKILL_GATE
    assert result["gate"]["1"]["passed"] is False


def test_a_predictor_that_cannot_beat_the_last_eleven_does_not_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(lp, "MIN_GATE_MATCHES", 60)
    # the same eleven every week: repeating the last one is never wrong, so there is nothing to beat it by
    result = lp.validate(
        _three_seasons(alternate=False), out_path=tmp_path / "b.json", train_from="2024-2025",
        test_seasons=("2026-2027",),
    )
    assert result["horizons"]["1"]["brier_last_eleven"] == 0
    gate = result["gate"]["1"]
    assert gate["passed"] is False and gate["skill"] is None
    assert (gate["eleven_right"], gate["last_eleven_right"], gate["club_matches"]) == (11.0, 11.0, 72)


def test_no_file_or_a_broken_one_is_a_gate_that_has_not_passed(tmp_path):
    closed = {"passed": False, "skill": None, "z": None}
    assert lp.read_gate(tmp_path / "missing.json") == {lp.NEXT: closed, lp.AFTER: closed}
    (tmp_path / "broken.json").write_text("{not json")
    assert lp.read_gate(tmp_path / "broken.json")[lp.NEXT] == closed
    (tmp_path / "half.json").write_text(json.dumps({"gate": {"1": {"passed": True, "skill": 0.4, "z": 40.0}}}))
    half = lp.read_gate(tmp_path / "half.json")
    assert half[lp.NEXT]["passed"] is True and half[lp.AFTER] == closed  # a horizon the file does not hold


# --- the file ---------------------------------------------------------------------------


def _fixture_list(path, rows: list[tuple[str, str, str]]) -> None:
    path.write_text(
        json.dumps(
            {
                "predictions": [
                    {"match": f"{home} vs {away}", "home_team": home, "away_team": away, "date": f"{day}T19:45:00Z"}
                    for day, home, away in rows
                ]
            }
        )
    )


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Inter, Milan and Roma with six played matches each (Inter's last one at
    home to Roma), and a fixture list in tmp. No injury list."""
    monkeypatch.setattr(lp, "INJURIES_DIR", tmp_path / "injuries")
    rec = Record()
    dates = days("2026-10-24", 6)
    for club in ("Inter", "Milan"):
        rotating(rec, club, dates[:5])
    rotating(rec, "Roma", dates[:5])
    rec.play(dates[5], "Inter", ELEVEN, BENCH, opponent="Torino", lines=BENCH_LINES)
    rec.play(dates[5], "Milan", ELEVEN, BENCH, opponent="Lecce", lines=BENCH_LINES)
    rec.play(dates[5], "Roma", ELEVEN, BENCH, opponent="Como", lines=BENCH_LINES)
    fixtures = tmp_path / "predictions.json"
    out = tmp_path / "upcoming" / "lineup_predictions.json"
    out.parent.mkdir()
    return {"squads": rec.frame(), "fixtures": fixtures, "out": out, "archive": tmp_path / "history", "last": dates[5]}


@pytest.fixture
def quick_model(monkeypatch):
    """The fit is the backtest's business (above); what the file does with a
    probability does not need three hundred trees."""
    monkeypatch.setattr(lp, "fit_start_model", lambda rows, horizon=lp.NEXT, features=None: ByHabit(horizon, features))


OPEN = {lp.NEXT: {"passed": True, "skill": 0.39, "z": 47.0}, lp.AFTER: {"passed": True, "skill": 0.37, "z": 55.0}}
SHUT = {lp.NEXT: {"passed": False, "skill": 0.01, "z": 0.4}, lp.AFTER: {"passed": False, "skill": None, "z": None}}


def _generate(world, gate):
    return lp.generate_lineup_predictions(
        fixtures_path=world["fixtures"],
        out_path=world["out"],
        archive_dir=world["archive"],
        squads=world["squads"],
        gate=gate,
        today=pd.Timestamp("2026-12-01"),
    )


def test_the_file_holds_an_eleven_per_club_and_a_probability_the_gate_stands_behind(world):
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan")])
    out = _generate(world, OPEN)

    assert out["match_count"] == 1 and out["team_count"] == 2 and out["source"] == "match record"
    assert out["gate"] == {"1": OPEN[lp.NEXT], "2": OPEN[lp.AFTER]}
    match = out["matches"]["Inter vs Milan"]
    assert match["date"] == "2026-12-05" and match["home_team"] == "Inter"
    for side in ("home_lineup", "away_lineup"):
        lineup = match[side]
        assert len(lineup["predicted_xi"]) == 11 and lineup["horizon"] == 1 and lineup["provisional"] is False
        assert lineup["record_through"] == world["last"]
        for man in lineup["predicted_xi"] + lineup["bench"]:
            assert 0 <= man["start_pct"] <= 100 and man["status"] in ("certain", "likely", "rotation")
        assert [p["position_label"] for p in lineup["predicted_xi"]].count("GK") == 1
        # the eleven is the likelier men: nobody behind it is likelier than its least likely outfield player
        floor = min(p["start_pct"] for p in lineup["predicted_xi"] if p["position_label"] != "GK")
        assert all(p["start_pct"] <= floor for p in lineup["bench"] if p["position"] != "G")
    assert out["teams"]["Inter"] == match["home_lineup"]
    assert json.loads(world["out"].read_text())["matches"].keys() == out["matches"].keys()
    assert [p.name for p in world["archive"].iterdir()] == [f"predictions_{datetime.now(UTC):%Y%m%d}.json"]


def test_no_passed_gate_no_start_probability_and_the_eleven_is_still_listed(world, quick_model):
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan")])
    lineup = _generate(world, SHUT)["matches"]["Inter vs Milan"]["home_lineup"]
    assert len(lineup["predicted_xi"]) == 11 and lineup["bench"]
    assert {(p["start_pct"], p["status"]) for p in lineup["predicted_xi"] + lineup["bench"]} == {(None, None)}
    assert {p["name"] for p in lineup["predicted_xi"]} == {
        p["name"] for p in _generate(world, OPEN)["matches"]["Inter vs Milan"]["home_lineup"]["predicted_xi"]
    }


def test_the_second_unplayed_fixture_is_provisional_and_the_third_says_nothing(world, quick_model):
    _fixture_list(
        world["fixtures"],
        [("2026-12-05", "Inter", "Milan"), ("2026-12-12", "Roma", "Inter"), ("2026-12-19", "Inter", "Monza")],
    )
    out = _generate(world, OPEN)
    first, second, third = (out["matches"][k] for k in ("Inter vs Milan", "Roma vs Inter", "Inter vs Monza"))
    assert first["home_lineup"]["horizon"] == 1 and first["home_lineup"]["provisional"] is False
    assert second["away_lineup"]["horizon"] == 2 and second["away_lineup"]["provisional"] is True
    assert second["home_lineup"]["horizon"] == 1  # it is Roma's next match
    assert third["home_lineup"] == {}  # two unplayed matches before it
    assert third["away_lineup"] == {}  # Monza has no match in the record
    # a club's entry is the eleven for its NEXT match, never a provisional one
    assert set(out["teams"]) == {"Inter", "Milan", "Roma"} and out["teams"]["Inter"]["horizon"] == 1


def test_what_was_said_before_a_played_match_is_not_rewritten_after_it(world, quick_model):
    _fixture_list(world["fixtures"], [(world["last"], "Inter", "Torino"), ("2026-12-05", "Inter", "Milan")])
    said = {"match": "Inter vs Torino", "home_lineup": {"predicted_xi": ["as said on the day"]}}
    world["out"].write_text(json.dumps({"matches": {"Inter vs Torino": said}}))
    out = _generate(world, OPEN)
    assert out["matches"]["Inter vs Torino"] == said
    # and the played match is not one of the club's unplayed fixtures: the next is its next
    assert out["matches"]["Inter vs Milan"]["home_lineup"]["horizon"] == 1

    world["out"].unlink()  # a played match nobody predicted is not predicted after the fact
    assert "Inter vs Torino" not in _generate(world, OPEN)["matches"]


def test_what_was_said_stays_on_file_through_the_day_after_when_the_fixture_list_lets_the_match_go(
    world, quick_model
):
    """The fixture list drops a match once it has kicked off; the club page
    grades the prediction against the official sheet for half a day after."""
    _fixture_list(world["fixtures"], [("2026-12-01", "Inter", "Milan"), ("2026-12-05", "Roma", "Inter")])
    said = _generate(world, OPEN)["matches"]["Inter vs Milan"]
    assert len(said["home_lineup"]["predicted_xi"]) == 11

    _fixture_list(world["fixtures"], [("2026-12-05", "Roma", "Inter")])  # kicked off: the list has let it go

    def on(day):
        return lp.generate_lineup_predictions(
            fixtures_path=world["fixtures"],
            out_path=world["out"],
            archive_dir=world["archive"],
            squads=world["squads"],
            gate=OPEN,
            today=pd.Timestamp(day),
        )

    for day in ("2026-12-01", "2026-12-02"):
        out = on(day)
        assert out["matches"]["Inter vs Milan"] == said, day  # as it stood, not made again
        assert out["match_count"] == 2 and set(out["teams"]) == {"Roma", "Inter"}
        # the club's own entry is the eleven for its next match, not the kept one
        assert out["teams"]["Inter"] == out["matches"]["Roma vs Inter"]["away_lineup"]
    assert "Inter vs Milan" not in on("2026-12-03")["matches"]

    # an entry nobody can date is nobody's, and a fixture still to come that left the list is not kept
    doc = json.loads(world["out"].read_text())
    doc["matches"]["Lecce vs Como"] = {"match": "Lecce vs Como", "home_lineup": {}}
    doc["matches"]["Inter vs Monza"] = {"match": "Inter vs Monza", "date": "2026-12-09", "home_lineup": {}}
    world["out"].write_text(json.dumps(doc))
    assert set(on("2026-12-03")["matches"]) == {"Roma vs Inter"}


def test_no_fixture_on_file_writes_nothing(world, quick_model):
    assert _generate(world, OPEN) == {} and not world["out"].exists()
    _fixture_list(world["fixtures"], [])
    assert _generate(world, OPEN) == {} and not world["out"].exists()


def test_the_file_is_behind_when_absent_old_or_older_than_what_it_is_built_from(tmp_path):
    out, record, fixtures = tmp_path / "lineups.json", tmp_path / "record.parquet", tmp_path / "fixtures.json"
    sources = (record, fixtures, tmp_path / "never_written.parquet")
    assert lp.is_stale(out, sources=sources)
    for path in (record, fixtures, out):
        path.write_text("x")
    now = datetime.now(UTC).timestamp()
    os.utime(record, (now - 7200, now - 7200))
    os.utime(fixtures, (now - 7200, now - 7200))
    os.utime(out, (now - 3600, now - 3600))
    assert not lp.is_stale(out, sources=sources)
    os.utime(fixtures, (now - 60, now - 60))  # a round was added since
    assert lp.is_stale(out, sources=sources)
    os.utime(fixtures, (now - 7200, now - 7200))
    assert lp.is_stale(out, sources=sources, max_age_hours=0.5)  # the injury list moves daily


# --- the health check ---------------------------------------------------------------------


@pytest.fixture
def checked(world, tmp_path, monkeypatch):
    """The health check pointed at the tmp world, with a gate file that passed."""
    from scripts.pipeline import health_check as hc

    gate = tmp_path / "backtest.json"
    gate.write_text(json.dumps({"generated_at": "2026-12-01T05:00:00+00:00", "gate": {"1": OPEN[lp.NEXT]}}))
    _injuries(lp.INJURIES_DIR, "2026-12-01", [])  # yesterday's list, nobody out
    monkeypatch.setattr(lp, "FIXTURES_PATH", world["fixtures"])
    monkeypatch.setattr(lp, "OUT_PATH", world["out"])
    monkeypatch.setattr(lp, "BACKTEST_PATH", gate)
    # the sheets outside the league: a table on file and an archive with no tie in it
    from scraper import espn_archive as ea

    cup_table = tmp_path / "cup_lineups.parquet"
    cup_table.write_bytes(b"")
    monkeypatch.setattr(lp, "CUP_LINEUPS_PATH", cup_table)
    monkeypatch.setattr(ea, "ARCHIVE_DIR", tmp_path / "espn-archive")
    return hc, gate


def _stamp(world, when: str) -> None:
    doc = json.loads(world["out"].read_text())
    doc["generated_at"] = when
    world["out"].write_text(json.dumps(doc))


NOW = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)


def test_every_club_with_a_fixture_coming_has_an_eleven_written_lately(world, checked, quick_model):
    hc, _gate = checked
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan"), ("2026-12-12", "Roma", "Inter")])
    _generate(world, OPEN)
    _stamp(world, "2026-12-02T06:00:00+00:00")
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "OK" and out["clubs"] == [] and out["age_hours"] == 3.0
    assert out["detail"] == "2 fixture(s) coming, an eleven for every club's next one, written 3h ago"


def test_fixtures_coming_and_no_file_is_said_with_what_it_costs(world, checked, quick_model):
    hc, _gate = checked
    assert hc.check_lineup_predictions(NOW)["detail"] == "no fixture coming"
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan")])
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "WARNING"
    assert "no predicted line-ups on file for 1 fixture(s) coming" in out["detail"]
    assert "priced on his club's last eleven" in out["detail"]


def test_an_old_file_a_club_with_no_eleven_and_a_gate_that_is_shut_are_each_named(world, checked, quick_model):
    hc, gate = checked
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan"), ("2026-12-06", "Monza", "Roma")])
    _generate(world, OPEN)
    _stamp(world, "2026-11-30T06:00:00+00:00")
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "WARNING" and out["clubs"] == ["Monza"]
    assert "last written 51h ago (limit 26h)" in out["detail"]
    assert "no predicted eleven for Monza in their next fixture" in out["detail"]

    _stamp(world, "2026-12-02T06:00:00+00:00")
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan")])
    gate.write_text(json.dumps({"generated_at": "2026-12-01T05:00:00+00:00", "gate": {"1": SHUT[lp.NEXT]}}))
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "WARNING" and out["gate"]["passed"] is False
    assert "did not pass its backtest (skill 0.01 against the last eleven, z 0.4)" in out["detail"]

    gate.unlink()
    assert "has no backtest on file" in hc.check_lineup_predictions(NOW)["detail"]

    gate.write_text(json.dumps({"generated_at": "2026-11-10T05:00:00+00:00", "gate": {"1": OPEN[lp.NEXT]}}))
    assert "backtest was last taken 22 days ago" in hc.check_lineup_predictions(NOW)["detail"]


def test_a_match_day_fixture_missing_from_the_file_is_not_called_a_gap(world, checked, quick_model):
    """A fixture played today that nobody predicted is left out of the file by
    design; from the file alone it cannot be told from one not predicted yet."""
    hc, _gate = checked
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan")])
    _generate(world, OPEN)
    _stamp(world, "2026-12-02T06:00:00+00:00")
    _fixture_list(world["fixtures"], [("2026-12-02", "Roma", "Como"), ("2026-12-05", "Inter", "Milan")])
    assert hc.check_lineup_predictions(NOW)["status"] == "OK"
    # the same hole a day ahead is a club with no eleven
    _fixture_list(world["fixtures"], [("2026-12-03", "Roma", "Como"), ("2026-12-05", "Inter", "Milan")])
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "WARNING" and out["clubs"] == ["Como", "Roma"]


def test_an_injury_list_too_old_for_the_predictor_is_said(world, checked, quick_model):
    """The predictor drops a list more than INJURY_MAX_AGE_DAYS old, and then
    nobody is left out of an eleven for injury. Until 2026-12-05 the list was
    taken once a week (only when no file of the last seven days existed) and
    nothing said so: four days of seven the elevens ignored the injured."""
    hc, _gate = checked
    _fixture_list(world["fixtures"], [("2026-12-05", "Inter", "Milan")])
    _generate(world, OPEN)
    _stamp(world, "2026-12-02T06:00:00+00:00")
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "OK" and out["injury_list_age_days"] == 1

    (lp.INJURIES_DIR / "injuries_2026-12-01.parquet").rename(lp.INJURIES_DIR / "injuries_2026-11-29.parquet")
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "WARNING" and out["injury_list_age_days"] == 3
    assert "the injury list on file was taken 3 days ago (limit 2)" in out["detail"]
    assert "nobody is left out of a predicted eleven for injury" in out["detail"]

    (lp.INJURIES_DIR / "injuries_2026-11-29.parquet").unlink()
    out = hc.check_lineup_predictions(NOW)
    assert out["status"] == "WARNING" and "no injury list on file" in out["detail"]


def test_a_new_days_injury_list_makes_the_file_stale(tmp_path, monkeypatch):
    """The file is rewritten when the day's list lands, not up to twelve hours later."""
    monkeypatch.setattr(lp, "INJURIES_DIR", tmp_path / "injuries")
    for name in ("LINEUPS_PATH", "PLAYER_STATS_PATH", "FIXTURES_PATH", "BACKTEST_PATH", "CUP_LINEUPS_PATH", "PRESS_PATH"):
        monkeypatch.setattr(lp, name, tmp_path / f"{name}.absent")
    out = tmp_path / "lineups.json"
    out.write_text("{}")
    now = datetime.now(UTC).timestamp()
    os.utime(out, (now - 3600, now - 3600))
    _injuries(lp.INJURIES_DIR, "2026-12-04", [])
    older = lp.INJURIES_DIR / "injuries_2026-12-04.parquet"
    os.utime(older, (now - 7200, now - 7200))
    assert lp.newest_injury_list() == (older, pd.Timestamp("2026-12-04"))
    assert not lp.is_stale(out)
    _injuries(lp.INJURIES_DIR, "2026-12-05", [])  # written now: after the line-up file
    assert lp.newest_injury_list()[1] == pd.Timestamp("2026-12-05")
    assert lp.is_stale(out)


def test_the_report_reads_the_lineup_check(monkeypatch):
    from scripts.pipeline import health_check as hc
    from tests.test_health_report import _all_quiet

    _all_quiet(monkeypatch)
    monkeypatch.setattr(
        hc, "check_lineup_predictions", lambda: {"status": "WARNING", "clubs": ["Monza"], "detail": "no eleven"}
    )
    assert hc.run_health_check()["issues"] == [("WARNING", "Predicted line-ups: no eleven")]


# --- the jobs that write the two files ------------------------------------------------------


def test_the_pipeline_predicts_line_ups_only_when_the_file_is_behind(monkeypatch):
    from scripts.pipeline import run_full_pipeline as pipeline

    from scripts.data import press_lineups

    calls: list[str] = []
    monkeypatch.setattr(press_lineups, "refresh", lambda: calls.append("press") or {"fetched": None})
    monkeypatch.setattr(lp, "is_stale", lambda *a, **k: False)
    monkeypatch.setattr(lp, "generate_lineup_predictions", lambda **k: calls.append("run") or {"match_count": 3})
    summary: dict = {"errors": []}
    pipeline.refresh_lineup_predictions(summary)
    assert calls == ["press"] and "lineup_predictions_updated" not in summary

    # the press's page is asked first: a new capture is a source of the file
    monkeypatch.setattr(lp, "is_stale", lambda *a, **k: True)
    pipeline.refresh_lineup_predictions(summary)
    assert calls == ["press", "press", "run"]
    assert summary["lineup_predictions_updated"] is True and summary["errors"] == []


def test_a_press_page_that_refuses_or_a_press_step_that_breaks_does_not_stop_the_line_ups(monkeypatch):
    from scripts.data import press_lineups
    from scripts.pipeline import run_full_pipeline as pipeline

    calls: list[str] = []
    monkeypatch.setattr(lp, "is_stale", lambda *a, **k: True)
    monkeypatch.setattr(lp, "generate_lineup_predictions", lambda **k: calls.append("run") or {"match_count": 3})
    monkeypatch.setattr(press_lineups, "refresh", lambda: {"fetch_error": "HTTP 403 on the live page"})
    summary: dict = {"errors": []}
    pipeline.refresh_lineup_predictions(summary)
    assert summary["errors"] == ["Press line-ups: HTTP 403 on the live page"] and calls == ["run"]

    def broken():
        raise OSError("disk full")

    monkeypatch.setattr(press_lineups, "refresh", broken)
    summary = {"errors": []}
    pipeline.refresh_lineup_predictions(summary)
    assert calls == ["run", "run"] and summary["lineup_predictions_updated"] is True


def test_a_line_up_run_that_fails_is_in_the_summary_and_does_not_stop_the_pipeline(monkeypatch):
    from scripts.pipeline import run_full_pipeline as pipeline

    def broken(**_k):
        raise lp.LineupRecordUnusable("lineups.parquet has no column role")

    from scripts.data import press_lineups

    monkeypatch.setattr(press_lineups, "refresh", lambda: {})
    monkeypatch.setattr(lp, "is_stale", lambda *a, **k: True)
    monkeypatch.setattr(lp, "generate_lineup_predictions", broken)
    summary: dict = {"errors": []}
    pipeline.refresh_lineup_predictions(summary)
    assert summary["errors"] == ["Lineup predictions: lineups.parquet has no column role"]
    assert "lineup_predictions_updated" not in summary


def test_the_daily_runs_take_the_gate_again_when_the_press_table_grew_past_it_and_the_clock_never_does(monkeypatch):
    from scripts.data import press_lineups
    from scripts.pipeline import run_full_pipeline as pipeline

    calls: list[str] = []
    monkeypatch.setattr(press_lineups, "refresh", lambda: calls.append("press") or {})
    monkeypatch.setattr(lp, "is_stale", lambda *a, **k: calls[-1] == "gate")  # a new gate is a source of the file
    monkeypatch.setattr(lp, "generate_lineup_predictions", lambda **k: calls.append("run") or {"match_count": 3})
    monkeypatch.setattr(lp, "validate", lambda **k: calls.append("gate") or {})
    behind: dict | None = {"measured_on": 568, "on_file": 590}
    monkeypatch.setattr(lp, "gate_behind_the_press", lambda: behind)

    summary: dict = {"errors": []}
    pipeline.refresh_lineup_predictions(summary)  # the match clock's call: the walk-forward takes minutes
    assert calls == ["press"] and "lineup_gate_retaken" not in summary
    pipeline.refresh_lineup_predictions(summary, retake_gate=True)
    assert calls == ["press", "press", "gate", "run"] and summary["lineup_gate_retaken"] is True

    behind = None
    calls.clear()
    pipeline.refresh_lineup_predictions(summary := {"errors": []}, retake_gate=True)
    assert calls == ["press"] and "lineup_gate_retaken" not in summary

    # a walk-forward that raises is in the summary and the elevens are still made on the gate on file
    def broken(**_k):
        raise lp.LineupRecordUnusable("lineups.parquet has no column role")

    behind = {"measured_on": 568, "on_file": 590}
    monkeypatch.setattr(lp, "validate", broken)
    monkeypatch.setattr(lp, "is_stale", lambda *a, **k: True)
    calls.clear()
    pipeline.refresh_lineup_predictions(summary := {"errors": []}, retake_gate=True)
    assert summary["errors"] == ["Line-up gate: lineups.parquet has no column role"]
    assert calls == ["press", "run"] and summary["lineup_predictions_updated"] is True


def test_the_match_clock_keeps_the_elevens_up_with_their_sources_last_and_only_with_a_kickoff_ahead(monkeypatch):
    """The press's page was read by the morning and the evening run alone: one
    rewritten at noon on a match day reached the elevens after the afternoon's
    kickoffs."""
    import ast
    import inspect
    from datetime import UTC, datetime, timedelta

    from scripts.pipeline import run_full_pipeline as pipeline
    from scripts.pipeline import scheduler

    now = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
    asked: list[dict] = []

    def refresh(summary, **kw):
        asked.append(kw)
        summary["lineup_predictions_updated"] = True

    monkeypatch.setattr(pipeline, "refresh_lineup_predictions", refresh)
    played = {"match": "Inter vs Torino", "kickoff_utc": now - timedelta(hours=2)}
    ahead = {"match": "Milan vs Parma", "kickoff_utc": now + timedelta(hours=26)}
    assert scheduler._lineups_follow_their_sources([played], now) is None and asked == []
    assert scheduler._lineups_follow_their_sources([], now) is None and asked == []
    assert scheduler._lineups_follow_their_sources([played, ahead], now) == {"lineup_predictions_updated": True}
    assert asked == [{}]  # the gate is the daily runs' to take again, never the clock's

    def broken(summary, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline, "refresh_lineup_predictions", broken)
    assert scheduler._lineups_follow_their_sources([ahead], now) is None  # the cycle goes on

    # LAST in the cycle: every stage of the clock (the T-30 commit among them) has been dispatched before it
    body = ast.parse(inspect.getsource(scheduler.run_pre_kickoff_monitor)).body[0].body
    step, end = body[-2], body[-1]
    assert isinstance(end, ast.Return) and isinstance(step, ast.Expr) and isinstance(step.value, ast.Call)
    assert step.value.func.id == "_lineups_follow_their_sources"


def test_both_pipeline_paths_predict_line_ups_after_their_fixture_list_is_written():
    """The scheduled runs take ``run_incremental`` and a hand-started one takes
    ``run_pipeline``. Until 2026-12-05 only the first predicted an eleven."""
    import ast
    import inspect

    from scripts.pipeline import run_full_pipeline as pipeline

    def calls(function) -> list[str]:
        tree = ast.parse(inspect.getsource(function))
        return [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]

    assert "refresh_lineup_predictions" in calls(pipeline.run_incremental)
    assert "refresh_lineup_predictions" in calls(pipeline.run_pipeline)


def test_the_weekly_job_re_takes_the_gate_and_says_what_it_measured(monkeypatch):
    from scripts.pipeline import refresh_weekly_data as rwd

    measured = {
        "horizons": {
            "1": {"n": 84595, "eleven_right": 8.6, "last_eleven_right": 8.225},
            "2": {"n": 0},
        },
        "gate": {"1": {"passed": True, "skill": 0.3951, "z": 47.96}, "2": {"passed": False, "skill": None, "z": None}},
    }
    monkeypatch.setattr(lp, "validate", lambda: measured)
    result = rwd.step_lineup_gate()
    assert result.ok and result.detail == (
        "horizon 1: 8.6 of 11 right against 8.225 for the last eleven, skill 0.3951, z 47.96, passed"
    )
    # a gate that fails is a measurement; a backtest with nothing to score is a failed step
    measured["gate"]["1"]["passed"] = False
    assert rwd.step_lineup_gate().ok and "NOT passed" in rwd.step_lineup_gate().detail
    measured["horizons"]["1"] = {"n": 0}
    failed = rwd.step_lineup_gate()
    assert not failed.ok and failed.detail == "no season of the record could be scored"
    assert ("lineup_gate", rwd.step_lineup_gate) in rwd.STEPS

    # the press's own verdict is said beside the record's, once there is one
    measured["horizons"]["1"] = {"n": 84595, "eleven_right": 8.6, "last_eleven_right": 8.225}
    measured["press"] = {
        "ships": False, "club_matches": 240, "eleven_right": 9.01, "record_model_eleven_right": 8.74,
        "z_vs_record_model": 2.1,
    }  # fmt: skip
    assert rwd.step_lineup_gate().detail.endswith(
        "; with the press: 9.01 of 11 right against 8.74 for the record's model on 240 club-matches, z 2.1, NOT in use"
    )
    # in use means at the distances from the kickoff that passed by themselves, and the line names them
    measured["press"]["ships"] = True
    assert rwd.step_lineup_gate().detail.endswith("z 2.1, in use at no distance from the kickoff")
    measured["press"]["by_lead"] = {
        "1.5-18h": {"lo": 1.5, "hi": 18.0, "ships": True},
        "18-42h": {"lo": 18.0, "hi": 42.0, "ships": True},
        "90-192h": {"lo": 90.0, "hi": 192.0, "ships": False},
    }
    assert rwd.step_lineup_gate().detail.endswith("z 2.1, in use at 1.5-18h, 18-42h before a kickoff")
