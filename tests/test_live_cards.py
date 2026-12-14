"""The live cards of a match: what is announced, and that it is announced once
(``scripts/data/live_cards.py``, driven by ``live_monitor._apply_live_data``).

Every match here is ESPN's own summary of a played Serie A match
(``tests/fixtures/espn/``), cut back to a minute by ``frame_at`` and handed to
the code the way the live loop hands it: through ``live_espn.fetch_live_data_for_match``
(the feed's reader) and ``live_monitor._apply_live_data`` (the monitor's merge).
The cards are written by the real builders of ``scripts/pipeline/notify.py``;
only the last step, the send itself, is a stand-in that keeps what it was
given and answers with a message id, as Telegram does.

Two things no archive holds, because an archive is the match after its last
whistle: the feed BEFORE the video referee rules a goal out (the goal is still
listed, the "overturned" line is not there yet) and the lines of a penalty the
video referee then takes back. Each is rebuilt from the same match's own
events (``_before_the_review``, ``_with_the_award``) and says so where it is.
"""

from __future__ import annotations

import contextlib
import copy
import gzip
import io
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from scripts.data import live_cards as C
from scripts.data import live_espn as E
from scripts.data import live_monitor as LM
from scripts.pipeline import notify as N

SPECIMENS = Path(__file__).parent / "fixtures" / "espn"

FIO_CAG = "live_cards/summary_401875107.json.gz"  # Fiorentina 3-1 Cagliari, 2026-12-07
FIO_BOL = "live_cards/summary_736855.json.gz"  # Fiorentina 2-2 Bologna, 2025-10-26
PISA_MILAN = "live_cards/summary_737028.json.gz"  # Pisa 1-2 AC Milan, 2026-02-13
PISA_ROMA = "live_cards/summary_736795.json.gz"  # Pisa 0-1 AS Roma, 2025-08-30
SAS_LAZ = "archive_summary_2026-2027_401874980.json.gz"  # Sassuolo 2-6 Lazio, 2026-10-27


def _summary(name: str) -> dict:
    raw = (SPECIMENS / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def _cut(clock: str) -> tuple[int, int]:
    return (45, 99) if clock == "HT" else E._minute({"displayValue": clock})


def frame_at(summary: dict, clock: str) -> dict:
    """The summary as the feed held it at ``clock`` ("14'", "45'+2'", "HT"; "FT"
    is the summary as it is): the events and the commentary up to then, the
    score the goals so far add up to, and a match in play. The boxscore and
    the squads are the final ones: no test reads a figure off them. The
    closing "Match ends" line carries no minute and is not in a match still
    being played: with it, every frame would hold the last line's number
    (``live_espn.feed_position``) and none would be older than another."""
    if clock == "FT":
        return copy.deepcopy(summary)
    cut = _cut(clock)
    frame = copy.deepcopy(summary)
    frame["keyEvents"] = [k for k in frame.get("keyEvents") or [] if E._minute(k.get("clock")) <= cut]
    frame["commentary"] = [
        c
        for c in frame.get("commentary") or []
        if E._minute(c.get("time")) <= cut and not str(c.get("text") or "").startswith("Match ends")
    ]
    _set_score(frame, clock)
    return frame


def _set_score(frame: dict, clock: str, score: list[int] | None = None) -> None:
    """The header of a match in play (the shape of a frame recorded live on
    2026-12-14: state "in", the clock under ``detail``)."""
    comp = frame["header"]["competitions"][0]
    if score is None:
        home_id = E.match_teams(frame)["home"]["id"]
        score = E.score_from_events(E.parse_key_events(frame["keyEvents"], home_id))
    for side in comp["competitors"]:
        side["score"] = str(score[0] if side["homeAway"] == "home" else score[1])
    comp["status"] = {"type": {"state": "in", "completed": False, "detail": clock, "shortDetail": clock}}


class Chat:
    """Stands in for the send: keeps each card as the builder wrote it and
    answers as ``notify`` does once Telegram took the card."""

    def __init__(self) -> None:
        self.cards: list[dict] = []
        self.edits: list[dict] = []
        self.delivers = True  # False: Telegram did not take the card (quiet hours, Telegram down)
        self._id = 500

    def notify(self, message, title="", level="info", category="system", priority="", tg_html="",
               tg_reply_markup=None, tg_photo=None):  # fmt: skip
        self._id += 1
        self.cards.append(
            {"id": self._id, "title": title, "text": tg_html, "priority": priority, "category": category,
             "photo": tg_photo, "level": level, "message": message}
        )  # fmt: skip
        if not self.delivers:
            return {"macos": True, "telegram": False}  # the Mac's own banner shows whatever Telegram did
        return {
            "macos": True,
            "telegram": True,
            "telegram_transport": "photo" if tg_photo else "text",
            "telegram_message_id": self._id,
        }

    def edit(self, message_id, title, body_html, level="info", transport="photo", photo=None):
        self.edits.append({"id": message_id, "title": title, "text": body_html, "transport": transport})
        return True

    def titles(self) -> list[str]:
        return [card["title"] for card in self.cards]


@pytest.fixture
def chat(monkeypatch) -> Chat:
    out = Chat()
    monkeypatch.setattr(N, "notify", out.notify)
    monkeypatch.setattr(N, "edit_telegram_card", out.edit)
    monkeypatch.setattr(N, "_sending_suppressed", lambda: False)
    return out


class Match:
    """One fixture as the live loop holds it: its entry of the matchday file,
    looked at through the real reader of the feed and the monitor's own merge."""

    def __init__(self, monkeypatch, name: str, league: str = "serie_a", mode: str = "serie_a") -> None:
        self.monkeypatch = monkeypatch
        self.summary = _summary(name)
        teams = E.match_teams(self.summary)
        self.home, self.away = teams["home"]["name"], teams["away"]["name"]
        self.key = f"{self.home} vs {self.away}"
        comp = self.summary["header"]["competitions"][0]
        self.kickoff = datetime.fromisoformat(comp["date"].replace("Z", "+00:00"))
        self.board = {"events": [{"id": self.summary["header"]["id"], "competitions": [copy.deepcopy(comp)]}]}
        self.league = league
        self.entry = self.new_entry()
        self.bets: dict | None = None
        self.money_asked = 0
        monkeypatch.setattr(LM, "_goal_ping_mode", lambda: mode)
        monkeypatch.setattr(LM, "_get_bet_context", self._bet_context)

    def new_entry(self) -> dict:
        return {
            "home_team": self.home,
            "away_team": self.away,
            "league": self.league,
            "status": "first_half",
            "commence_time": self.kickoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "snapshots": [],
        }

    def _bet_context(self, *args, **kwargs):
        self.money_asked += 1
        return self.bets

    def when(self, clock: str) -> datetime:
        """About when the feed shows ``clock``: the kickoff, the minutes played,
        a quarter of an hour of interval."""
        if clock == "FT":
            return self.kickoff + timedelta(minutes=115)
        minute, added = (45, 3) if clock == "HT" else E._minute({"displayValue": clock})
        return self.kickoff + timedelta(minutes=minute + added + (17 if minute > 45 else 0), seconds=40)

    def look(self, clock: str, *, frame: dict | None = None, at: datetime | None = None, fast: bool = True) -> dict:
        """One look at the feed. Returns the payload the reader made of it."""
        frame = frame_at(self.summary, clock) if frame is None else frame
        now = at or self.when(clock)
        self.monkeypatch.setattr(E, "_get_json", lambda url: frame if "summary" in url else self.board)
        self.monkeypatch.setattr(E, "_scoreboards", {})
        self.monkeypatch.setattr(C, "_now", lambda: now)
        data = E.fetch_live_data_for_match(self.home, self.away)
        assert data is not None
        LM._apply_live_data(self.key, self.entry, data, fast=fast)
        return data

    def state(self) -> dict:
        matches = json.loads(C.SENT_STATE_FILE.read_text())["matches"]
        return matches[f"{self.key}|{self.kickoff:%Y-%m-%d}"]


@pytest.fixture
def match(monkeypatch, chat):
    def make(name: str, **kwargs) -> Match:
        return Match(monkeypatch, name, **kwargs)

    return make


# ---------------------------------------------------------------- a goal


def test_a_goal_is_announced_with_the_minute_how_and_who(match, chat):
    game = match(FIO_CAG)
    game.look("13'")
    assert chat.cards == []
    game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]
    card = chat.cards[0]
    assert card["text"].split("\n") == [
        "<b>Michel Adopo</b> (Cagliari) 14'",
        "Right-footed shot from the centre of the box · Assist: Daniel Maldini",
        "<b>Fiorentina vs Cagliari</b>  <code>0 - 1</code>",
    ]
    assert card["category"] == "live" and card["priority"] == N.PRIORITY_NORMAL  # no bet: wakes nobody

    game.look("39'")
    assert chat.titles()[-1] == "🇮🇹 ⚽ 1-1"
    assert "Header from the centre of the box · Assist: Álex Jiménez (cross)" in chat.cards[-1]["text"]
    game.look("44'")
    assert chat.cards[-1]["text"].split("\n")[1] == "Left-footed shot from outside the box"  # nobody made it
    assert len(chat.cards) == 3


def test_the_minute_is_the_feeds_own_in_stoppage_time(match, chat):
    """The old card rounded: "92' (added time)", and a goal at 45'+2' was "45'"."""
    game = match(FIO_CAG)
    game.look("90'+1'")
    before = len(chat.cards)
    game.look("90'+2'")
    goal = chat.cards[before:]
    assert [c["title"] for c in goal] == ["🇮🇹 ⚽ 3-1"]
    assert goal[0]["text"].split("\n")[:2] == [
        "<b>Christ Inao Oulaï</b> (Fiorentina) 90'+2'",
        "Right-footed shot from the centre of the box on a fast break · Assist: Beto",
    ]


def test_a_goal_is_announced_once_however_often_the_feed_is_read(match, chat):
    game = match(FIO_CAG)
    for _ in range(4):  # the fast tick reads the same answer every few seconds
        game.look("14'")
    game.look("14'", fast=False)  # and the slow poll reads it too
    game.look("20'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]
    record = game.state()["events"]["goal:56205399"]  # ESPN's own id of the goal
    assert record["sent"] is True and record["message_id"] == chat.cards[0]["id"]
    assert record["transport"] == "text" and record["score"] == [0, 1] and record["clock"] == "14'"
    assert datetime.fromisoformat(record["seen_at"]).tzinfo is not None


def test_a_loop_started_again_mid_match_sends_nothing_again(match, chat):
    """The live loop ends itself for new code and launchd starts it again: the
    new process has the matchday file or, if a fast tick had not saved it, an
    entry with no events. Either way the cards of before are not sent again."""
    game = match(FIO_CAG)
    for clock in ("14'", "39'", "44'", "45'+1'", "HT"):
        game.look(clock)
    sent = chat.titles()
    assert sent == ["🇮🇹 ⚽ 0-1", "🇮🇹 ⚽ 1-1", "🇮🇹 ⚽ 2-1", "🇮🇹 ⏱ +2' added time", "🇮🇹 ⏸ HT 2-1"]

    game.entry = game.new_entry()  # a process that knows nothing but the sent-state
    game.look("HT")
    game.look("50'")
    assert chat.titles() == sent
    assert "_ht_notified" not in game.entry  # the new process's entry was not latched: the file was asked


def test_with_the_sent_state_lost_the_matchdays_own_events_still_hold(match, chat):
    game = match(FIO_CAG)
    for clock in ("14'", "39'", "44'"):
        game.look(clock)
    C.SENT_STATE_FILE.unlink()
    game.look("45'")  # a minute after the third goal: not old news, and still not said again
    assert len(chat.cards) == 3 and C.OWED not in game.entry  # those looks had their turn: nothing is owed
    # written down, unsent, at that first look: the file answers alone from then on
    on_file = [record for record in game.state()["events"].values() if record["kind"] == "goal"]
    assert len(on_file) == 3 and not any(record["sent"] for record in on_file)
    game.look("45'")
    game.look("45'", fast=False)
    assert len(chat.cards) == 3


def test_a_match_first_seen_late_announces_only_what_just_happened(match, chat):
    """The loop armed late and nothing on file: a goal of half an hour ago is
    not news, the one of two minutes ago is."""
    game = match(FIO_CAG)
    # the feed stamps the goals 20:01:49, 20:27:33 and 20:32:02 (UTC)
    first_look = datetime(2026, 12, 7, 20, 38, tzinfo=UTC)
    game.look("45'", at=first_look)
    assert chat.titles() == ["🇮🇹 ⚽ 2-1"]
    events = game.state()["events"]
    assert events["goal:56205399"]["sent"] is False and events["goal:56206839"]["sent"] is False
    game.look("45'", at=first_look + timedelta(seconds=5))
    assert len(chat.cards) == 1


def test_a_finished_match_seen_for_the_first_time_announces_nothing(match, chat):
    game = match(FIO_CAG)
    game.look("FT")
    assert chat.cards == [] and chat.edits == []
    assert game.entry["status"] == "completed"


def test_an_own_goal_counts_for_the_other_side_and_names_the_man(match, chat):
    game = match(SAS_LAZ)
    game.look("6'")
    before = len(chat.cards)
    game.look("7'")
    (card,) = chat.cards[before:]
    assert card["title"] == "🇮🇹 ⚽ 1-1"  # Lazio led 0-1: Šutalo of Lazio puts it in his own net
    assert card["text"].split("\n")[:2] == ["Own goal: <b>Josip Sutalo</b> (Lazio) 7'", "Own goal"]


def test_a_goal_the_video_referee_confirms_is_a_goal_like_any_other(match, chat):
    """ "Goal confirmed following VAR Review" is in the goal's own sentence."""
    game = match(SAS_LAZ)
    game.look("2'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"] and chat.edits == []
    assert "VAR" not in chat.cards[0]["text"]
    game.look("5'")
    assert len(chat.cards) == 1 and chat.edits == []


def test_the_assist_is_read_from_the_sentence_when_the_feed_has_not_listed_him_yet(match, chat):
    """Recorded live on 2026-12-14 (Juventus v Monza): the goal's first
    appearance named the scorer alone among its participants and added the
    man who made it half a minute later; the sentence had him from the start."""
    before = match("live_cards/live_401874783_before_the_goal.json.gz")
    before.look("36'", frame=before.summary)
    assert chat.cards == []  # the look before: the match is on the board, nothing to say
    game = match("live_cards/live_401874783_goal_first_seen.json.gz")
    game.entry = before.entry
    data = game.look("36'", frame=game.summary)
    goal = next(e for e in data["events"] if e["type"] == "goal")
    assert goal["assist"] == "" and "Assisted by Weston McKennie" in goal["text"]
    assert chat.titles() == ["🇮🇹 ⚽ 1-0"]
    assert chat.cards[0]["text"].split("\n")[:2] == [
        "<b>Nick Woltemade</b> (Juventus) 35'",
        "Right-footed shot from the centre of the box · Assist: Weston McKennie (through ball)",
    ]
    # the later frame, with him listed, is the same goal: ESPN's id did not change
    later = match("live_cards/live_401874783_goal_assist_listed.json.gz")
    later.entry = game.entry
    later.look("37'", frame=later.summary)
    assert len(chat.cards) == 1


# ---------------------------------------------------------------- the picture


def _stand_in_png(size=(40, 40), colour=(200, 30, 40, 255)) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGBA", size, colour).save(out, "PNG")
    return out.getvalue()


def test_a_goal_goes_out_as_a_picture_with_the_scorers_cutout(match, chat, monkeypatch, _live_cards_isolated):
    from PIL import Image

    from scraper import lega_seriea
    from scripts.pipeline import match_cards

    drawn: list = []

    def render(card):
        drawn.append(card)
        return _live_cards_isolated.render(card)

    asked: list[tuple] = []

    def player_photo(home, away, day, side, shirt, name, budget_s=3.0):
        asked.append((home, away, day, side, shirt, name, budget_s))
        return _stand_in_png()

    monkeypatch.setattr(C, "_render", render)
    monkeypatch.setattr(match_cards, "_SS", 1)
    monkeypatch.setattr(C, "fetch_crest", lambda url, budget_s=0.0: _stand_in_png((24, 24)))
    monkeypatch.setattr(lega_seriea, "player_photo", player_photo)

    game = match(FIO_CAG)
    game.look("38'")
    game.look("39'")
    card = chat.cards[-1]
    image = Image.open(io.BytesIO(card["photo"]))
    assert image.size == (1280, 800) and image.format == "JPEG"
    assert game.state()["events"]["goal:56206839"]["transport"] == "photo"

    payload = drawn[-1]
    assert (payload.home.name, payload.away.name) == ("Fiorentina", "Cagliari")
    assert (payload.home_score, payload.away_score, payload.scoring_side) == (1, 1, "home")
    assert (payload.minute, payload.scorer) == ("39'", "Mateo Pellegrino")
    assert (payload.how, payload.assist) == ("Header from the centre of the box", "Álex Jiménez (cross)")
    assert payload.photo == _stand_in_png() and payload.home.crest == _stand_in_png((24, 24))
    assert payload.home.color == "4c1d84"  # the kit colour the feed's header gives
    # the picture is asked of the league by the fixture, the scorer's side, his shirt and his name
    assert asked[-1] == ("Fiorentina", "Cagliari", "2026-12-07", "home", "32", "Mateo Pellegrino", C.PHOTO_BUDGET_S)
    # a crest is fetched once and kept
    assert sorted(p.name for p in C.CREST_DIR.iterdir()) == ["109.png", "2925.png"]  # ESPN's ids of the two clubs


def test_no_picture_is_asked_for_an_own_goal_or_outside_the_league(match, chat, monkeypatch):
    from scraper import lega_seriea

    asked: list = []
    monkeypatch.setattr(lega_seriea, "player_photo", lambda *a, **k: asked.append(a))
    game = match(SAS_LAZ)
    game.look("1'")
    game.look("7'")  # a goal, then the own goal
    assert [a[5] for a in asked] == ["Kenneth Taylor"]

    asked.clear()
    abroad = match(FIO_CAG, league="premier_league", mode="all")
    abroad.look("13'")
    abroad.look("14'")
    assert asked == [] and chat.titles()[-1].endswith("0-1")


def test_a_card_that_cannot_be_drawn_goes_as_text(match, chat, monkeypatch, caplog, _live_cards_isolated):
    from scripts.pipeline import match_cards

    def broken(card, fmt="JPEG"):
        raise OSError("no font file")

    monkeypatch.setattr(C, "_render", _live_cards_isolated.render)  # the real wrapper
    monkeypatch.setattr(match_cards, "render", broken)
    game = match(FIO_CAG)
    game.look("13'")
    with caplog.at_level(logging.ERROR):
        game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"] and chat.cards[0]["photo"] is None
    assert "could not be drawn" in caplog.text
    assert game.state()["events"]["goal:56205399"]["transport"] == "text"


def test_a_slow_or_failing_picture_source_never_holds_the_card(match, chat, monkeypatch):
    from scraper import lega_seriea

    def refuses(*args, **kwargs):
        raise RuntimeError("the league's site is down")

    monkeypatch.setattr(lega_seriea, "player_photo", refuses)
    monkeypatch.setattr(lega_seriea, "prewarm", refuses)
    game = match(FIO_CAG)
    game.look("13'")
    game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]


# ---------------------------------------------------------------- a goal ruled out


def _before_the_review(
    summary: dict, goal_id: str = "45798999", score: tuple[int, int] = (0, 2), at: str = "61'"
) -> dict:
    """Pisa v Roma at 61', BEFORE the video referee: Soulé's second goal is in
    the feed as a goal and nothing says it will not stand. Rebuilt from the
    match's own events: his real goal of the 55th minute is the pattern, under
    the id of the play the feed later marked "Deleted After Review".

    ``at``: the feed at a later minute with the goal (still, or again) in its
    list, every line of commentary up to then but the "overturned" one. A
    frame of the 61st minute handed in at the 63rd holds fewer lines than a
    real one of the 63rd, which makes it an older copy of that minute."""
    frame = frame_at(summary, at)
    real = next(k for k in frame["keyEvents"] if k["id"] == "45798880")
    ghost = copy.deepcopy(real)
    ghost.update(id=goal_id, clock={"displayValue": "61'", "value": 3660.0}, wallclock="2025-08-30T20:05:40Z")
    ghost["text"] = real["text"].replace("Pisa 0, Roma 1", "Pisa 0, Roma 2")
    frame["keyEvents"].append(ghost)
    frame["commentary"] = [c for c in frame["commentary"] if "OVERTURNED" not in c.get("text", "")]
    _set_score(frame, at, list(score))
    return frame


def _with_a_goal(summary: dict, at: str, *, like: str, goal_id: str, clock: str, scorer: str = "") -> dict:
    """The feed at ``at`` with one goal more than the match had: the real key
    event ``like`` again, under another id and minute (and, for ``scorer``,
    another man's name). The score at the top counts it."""
    frame = frame_at(summary, at)
    ghost = copy.deepcopy(next(k for k in summary["keyEvents"] if k["id"] == like))
    was = ghost["participants"][0]["athlete"]["displayName"]
    ghost.update(id=goal_id, clock={"displayValue": clock, "value": 0.0})
    ghost.pop("wallclock", None)
    if scorer:
        ghost["participants"][0]["athlete"]["displayName"] = scorer
        ghost["text"] = ghost["text"].replace(was, scorer)
    frame["keyEvents"].append(ghost)
    _set_score(frame, at)
    return frame


def _roma_with_both_goals_announced(match, chat, goal_id="45798999") -> Match:
    game = match(PISA_ROMA)
    game.look("54'")
    game.look("55'")
    game.look("61'", frame=_before_the_review(game.summary, goal_id))
    assert chat.titles() == ["🇮🇹 ⚽ 0-1", "🇮🇹 ⚽ 0-2"]
    return game


def test_a_goal_ruled_out_corrects_its_card_and_says_so_once(match, chat):
    game = _roma_with_both_goals_announced(match, chat)
    first_goal, second_goal = chat.cards[0]["id"], chat.cards[1]["id"]

    game.look("62'")  # the real feed: "GOAL OVERTURNED BY VAR", the goal gone, 0-1 again
    assert len(chat.edits) == 1
    edit = chat.edits[0]
    assert edit["id"] == second_goal != first_goal  # the goal that stands is not touched
    assert edit["transport"] == "text"  # it went out as text here: its text is corrected
    assert edit["title"] == "🇮🇹 ⚽ Goal cancelled (VAR)"
    assert edit["text"].split("\n") == [
        "<s>Matìas Soulè (AS Roma) 61'</s>",
        "<s>Pisa vs AS Roma 0 - 2</s>",
        "Ruled out after a VAR review. Score: <b>0 - 1</b>",
    ]
    assert chat.titles()[2:] == ["🇮🇹 ❌ Goal cancelled 0-1"]
    line = chat.cards[2]
    assert "is ruled out after a VAR review" in line["text"] and "<code>0 - 1</code>" in line["text"]
    assert line["priority"] == N.PRIORITY_NORMAL and line["level"] == "warning"

    # once: the same feed again, the slow poll, the rest of the match, a restart
    game.look("62'")
    game.look("62'", fast=False)
    game.look("70'")
    game.entry = game.new_entry()
    game.look("75'")
    assert len(chat.edits) == 1 and len(chat.cards) == 3

    record = game.state()["events"]["goal:45798999"]
    assert record["cancelled"] and record["cancelled_by"] == "the feed's overturned line"
    assert record["correction"]["delivered"] is True
    assert "cancelled" not in game.state()["events"]["goal:45798880"]


def test_a_picture_card_is_corrected_as_a_picture(match, chat, monkeypatch):
    monkeypatch.setattr(C, "_render", lambda card: b"\xff\xd8\xff-a-drawn-card")
    game = _roma_with_both_goals_announced(match, chat)
    game.look("62'")
    assert chat.edits[0]["transport"] == "photo" and chat.edits[0]["id"] == chat.cards[1]["id"]


def test_the_goal_is_found_by_the_man_and_the_minute_when_the_feed_renumbers_it(match, chat):
    """Nobody has seen a live overturn through this code yet: should the goal's
    live id not be the id of the play the feed deletes, the line still names
    the man and the minute. His goal of six minutes before is not the one."""
    game = _roma_with_both_goals_announced(match, chat, goal_id="99999999")
    game.look("62'")
    assert [e["id"] for e in chat.edits] == [chat.cards[1]["id"]]
    assert chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"
    events = game.state()["events"]
    assert events["goal:99999999"]["cancelled"] and "cancelled" not in events["goal:45798880"]


def test_a_goal_that_leaves_the_feed_with_the_score_back_is_ruled_out_after_a_while(match, chat):
    """No "overturned" line at all: the goal is no longer listed and the
    scoreboard is a goal short. One look is not enough (the feed rewrites its
    events); twenty seconds of it is."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = frame_at(game.summary, "62'")
    gone["commentary"] = [c for c in gone["commentary"] if "OVERTURNED" not in c.get("text", "")]
    start = game.when("62'")

    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=12))
    assert chat.edits == [] and len(chat.cards) == 2
    assert game.state()["events"]["goal:45798999"]["missing_since"] == start.isoformat()

    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    assert [e["id"] for e in chat.edits] == [chat.cards[1]["id"]]
    assert chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"
    assert game.state()["events"]["goal:45798999"]["cancelled_by"] == "gone from the feed with the score back"

    game.look("63'", frame=gone, at=start + timedelta(seconds=90))
    assert len(chat.edits) == 1 and len(chat.cards) == 3


def test_a_goal_the_feed_drops_for_a_moment_is_not_ruled_out(match, chat):
    game = _roma_with_both_goals_announced(match, chat)
    gone = frame_at(game.summary, "62'")
    gone["commentary"] = [c for c in gone["commentary"] if "OVERTURNED" not in c.get("text", "")]
    listed = _before_the_review(game.summary)
    listed["commentary"] = copy.deepcopy(gone["commentary"])
    _set_score(listed, "62'", [0, 2])  # the same minute's feed, as far on, with the goal in it again
    start = game.when("62'")

    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=listed, at=start + timedelta(seconds=8))  # it is back
    assert "missing_since" not in game.state()["events"]["goal:45798999"]
    game.look("62'", frame=gone, at=start + timedelta(seconds=25))  # gone again: the clock starts again
    assert chat.edits == [] and len(chat.cards) == 2


def test_a_goal_missing_while_the_scoreboard_still_counts_it_stands(match, chat):
    """The event list is what the feed rewrites; the number at the top is the
    referee's. A goal gone from the list alone is the feed."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = frame_at(game.summary, "62'")
    gone["commentary"] = [c for c in gone["commentary"] if "OVERTURNED" not in c.get("text", "")]
    _set_score(gone, "62'", [0, 2])
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=60))
    assert chat.edits == [] and len(chat.cards) == 2


def test_a_goal_ruled_out_before_anybody_was_told_is_never_announced(match, chat):
    """Fiorentina v Bologna, 66': Dallinga's goal is in the feed only as the
    line that rules it out. No card, no correction, and the score is unmoved."""
    game = match(FIO_BOL)
    game.look("65'")
    before = len(chat.cards)
    game.look("66'")
    game.look("67'")
    assert len(chat.cards) == before and chat.edits == []
    assert game.state()["events"]["goal_cancelled:46247856"]["goal"] == ""

    # the same when goal and line arrive in one look: written down, never sent
    other = match(PISA_ROMA)
    other.look("60'")
    both = _before_the_review(other.summary)
    both["commentary"] = frame_at(other.summary, "61'")["commentary"]  # the overturned line is in
    before = len(chat.cards)
    other.look("61'", frame=both)
    assert len(chat.cards) == before and chat.edits == []
    record = other.state()["events"]["goal:45798999"]
    assert record["sent"] is False and record["cancelled_by"] == "ruled out before it was announced"


@pytest.mark.parametrize("scorer", ["", "Thijs Dallinga"])
def test_a_line_for_a_goal_never_listed_strikes_no_goal_that_stands(match, chat, scorer):
    """Fiorentina v Bologna again: the goal the line of the 66th minute rules
    out was never listed. A Bologna goal of two minutes before (put into the
    feed here on the pattern of Cambiaghi's real one) is listed and counted
    before the line and after it. It stands, whoever scored it: the first
    version read the line by the minute and the side, then by the man, and
    struck it, and every later card of the match was a goal short."""
    game = match(FIO_BOL)
    game.look("63'")
    extra = {"like": "46247678", "goal_id": "46247800", "clock": "64'", "scorer": scorer}
    game.look("64'", frame=_with_a_goal(game.summary, "64'", **extra))
    assert chat.titles()[-1] == "🇮🇹 ⚽ 0-3"
    said = len(chat.cards)
    for clock in ("66'", "67'", "70'"):  # the real line is in the feed from the 66th minute
        game.look(clock, frame=_with_a_goal(game.summary, clock, **extra))
    assert chat.edits == [] and len(chat.cards) == said
    events = game.state()["events"]
    assert "cancelled" not in events["goal:46247800"] and events["goal_cancelled:46247856"]["goal"] == ""
    game.look("73'", frame=_with_a_goal(game.summary, "73'", **extra))
    assert chat.titles()[-1] == "🇮🇹 ⚽ 1-3"  # and the next goal's card still counts it


def test_a_goal_of_the_same_man_a_minute_after_his_ruled_out_one_is_a_goal(match, chat):
    """The line stays in the feed for the rest of the match. A goal Dallinga
    scores at 67' is first listed after it: the line cannot be about it."""
    game = match(FIO_BOL)
    game.look("65'")
    game.look("66'")  # "GOAL OVERTURNED BY VAR: Thijs Dallinga (Bologna) scores but ..."
    said = len(chat.cards)
    again = {"like": "46247678", "goal_id": "46247870", "clock": "67'", "scorer": "Thijs Dallinga"}
    game.look("67'", frame=_with_a_goal(game.summary, "67'", **again))
    (card,) = chat.cards[said:]
    assert card["title"] == "🇮🇹 ⚽ 0-3" and card["text"].startswith("<b>Thijs Dallinga</b> (Bologna) 67'")
    assert game.state()["events"]["goal:46247870"]["sent"] is True


def test_the_feeds_own_line_is_believed_while_its_list_still_holds_the_goal(match, chat):
    """The line names the play by its id: that is what the feed says, not a
    reading of it. A list that still holds the goal for a look or two (and a
    scoreboard that still counts it) does not bring it back."""
    game = _roma_with_both_goals_announced(match, chat)
    lagging = _before_the_review(game.summary)
    lagging["commentary"] = frame_at(game.summary, "62'")["commentary"]  # the overturned line is in
    _set_score(lagging, "62'", [0, 2])
    game.look("62'", frame=lagging)
    game.look("62'", frame=lagging)
    assert len(chat.edits) == 1 and chat.titles()[2:] == ["🇮🇹 ❌ Goal cancelled 0-1"]
    assert "stands_again" not in game.state()["events"]["goal:45798999"]


def test_an_older_copy_of_the_feed_strikes_nothing(match, chat):
    """An edge that serves its cache: after the goal's card, the feed of the
    minute before the goal comes back for most of a minute. It lists a goal
    fewer and counts a goal fewer, which is what a goal ruled out looks like.
    Its clock is behind the one already read, and nothing is struck on it."""
    game = _roma_with_both_goals_announced(match, chat)  # read up to 61', the goal listed
    old = frame_at(game.summary, "60'")
    start = game.when("61'")
    for seconds in (5, 15, 30, 45):
        game.look("60'", frame=old, at=start + timedelta(seconds=seconds))
    assert chat.edits == [] and len(chat.cards) == 2
    record = game.state()["events"]["goal:45798999"]
    assert "cancelled" not in record and "missing_since" not in record


def _no_line(frame: dict) -> dict:
    """The frame without the "overturned" line: the goal is ruled out and
    nothing in the commentary says so."""
    frame["commentary"] = [c for c in frame["commentary"] if "OVERTURNED" not in c.get("text", "")]
    return frame


def test_an_older_copy_of_the_same_minute_strikes_nothing(match, chat):
    """The copy an edge is most likely to hand out again is a few seconds old:
    the goal's own minute on top, taken just before the goal. Its clock is not
    behind, its commentary is (the goal's line is not in it). The first guard
    read the clock alone, and twenty seconds of that copy struck a goal that
    stood."""
    game = match(PISA_ROMA)
    game.look("54'")
    game.look("55'")
    start = game.when("61'")
    game.look("61'", frame=_before_the_review(game.summary), at=start)
    assert chat.titles()[-1] == "🇮🇹 ⚽ 0-2"
    pre_goal = _no_line(frame_at(game.summary, "60'"))
    _set_score(pre_goal, "61'", [0, 1])  # stamped 61', a goal fewer in the list and on top
    for seconds in (5, 27, 50):
        game.look("61'", frame=pre_goal, at=start + timedelta(seconds=seconds))
    assert chat.edits == [] and len(chat.cards) == 2
    record = game.state()["events"]["goal:45798999"]
    assert "cancelled" not in record and "missing_since" not in record


def test_a_goal_struck_on_a_reading_that_the_feed_lists_again_stands(match, chat):
    """No line said the goal was ruled out: it was gone from the list with the
    scoreboard a goal short, for long enough. When the feed lists it again
    and counts it, for as long, the card is put right and one line says so."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = _no_line(frame_at(game.summary, "62'"))
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    assert len(chat.edits) == 1 and chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"

    back = _before_the_review(game.summary, at="63'")
    game.look("63'", frame=back, at=start + timedelta(seconds=70))
    game.look("63'", frame=back, at=start + timedelta(seconds=80))
    assert len(chat.edits) == 1 and len(chat.cards) == 3  # one look, ten seconds: not yet
    assert game.state()["events"]["goal:45798999"]["back_since"] == (start + timedelta(seconds=70)).isoformat()

    game.look("63'", frame=back, at=start + timedelta(seconds=70 + C.GONE_FOR_S + 1))
    assert len(chat.edits) == 2 and chat.edits[1]["id"] == chat.cards[1]["id"]
    assert chat.edits[1]["title"] == "🇮🇹 ⚽ 0-2" and "The goal stands" in chat.edits[1]["text"]
    assert chat.titles()[-1] == "🇮🇹 ⚽ Goal stands 0-2"
    assert "<code>0 - 2</code>" in chat.cards[-1]["text"]
    record = game.state()["events"]["goal:45798999"]
    assert "cancelled" not in record and "back_since" not in record
    assert record["stands_again"] and record["stands_card"]["delivered"] is True

    # once; and a look without it is the feed again, not the referee
    game.look("63'", frame=back, at=start + timedelta(seconds=100))
    later = _no_line(frame_at(game.summary, "64'"))
    game.look("64'", frame=later, at=start + timedelta(seconds=130))
    assert len(chat.edits) == 2 and len(chat.cards) == 4

    # gone for as long as any goal must be, it is ruled out like any goal
    game.look("64'", frame=later, at=start + timedelta(seconds=130 + C.GONE_FOR_S + 1))
    assert len(chat.edits) == 3 and chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"


def test_a_goal_back_for_a_moment_does_not_stand_again(match, chat):
    """The way back asks what the way out asked: a goal listed and counted at
    one look and gone at the next was the feed, and the wait starts again
    when it is back. (The frames are of one minute and hold the same lines:
    none is an older copy of another, which would say nothing by itself.)"""
    game = _roma_with_both_goals_announced(match, chat)
    gone = _no_line(frame_at(game.summary, "62'"))
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    back = _before_the_review(game.summary, at="63'")
    without = _no_line(frame_at(game.summary, "63'"))
    assert E.feed_position(back) == E.feed_position(without)

    def waiting_since() -> str | None:
        return game.state()["events"]["goal:45798999"].get("back_since")

    game.look("63'", frame=back, at=start + timedelta(seconds=70))
    assert waiting_since() == (start + timedelta(seconds=70)).isoformat()
    game.look("63'", frame=without, at=start + timedelta(seconds=80))
    assert waiting_since() is None
    game.look("63'", frame=back, at=start + timedelta(seconds=85))
    assert waiting_since() == (start + timedelta(seconds=85)).isoformat()  # the wait starts again

    # long enough since it was first back, not since it was back for good
    game.look("63'", frame=back, at=start + timedelta(seconds=70 + C.GONE_FOR_S + 1))
    assert len(chat.edits) == 1 and len(chat.cards) == 3
    assert game.state()["events"]["goal:45798999"]["cancelled"]

    game.look("63'", frame=back, at=start + timedelta(seconds=85 + C.GONE_FOR_S + 1))
    assert len(chat.edits) == 2 and chat.titles()[-1] == "🇮🇹 ⚽ Goal stands 0-2"


def test_a_line_sent_while_a_struck_goal_is_on_its_way_back_keeps_the_corrected_score(match, chat):
    """The chat was told "cancelled, 0-1". The feed lists the goal again and
    counts it; for the seconds it takes to believe that, the goal more on the
    scoreboard is the struck goal, and a line sent then says 0-1. The first
    version believed the scoreboard at once: "Penalty ... 0-2", and when the
    goal did not stand after all, that line had contradicted the correction."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = _no_line(frame_at(game.summary, "62'"))
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    assert chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"
    assert game.state()["board_agreed"]  # the scoreboard has shown 0-1 since: it is believed again

    back = _a_penalty_line(_before_the_review(game.summary, at="63'"), "63'", "Pisa", "Henrik Meister", "9000002")
    game.look("63'", frame=back, at=start + timedelta(seconds=70))
    assert chat.titles()[-1] == "🇮🇹 Penalty" and "<code>0 - 1</code>" in chat.cards[-1]["text"]
    assert game.state()["events"]["goal:45798999"]["back_since"]

    # once it stands, the score counts it again
    game.look("63'", frame=back, at=start + timedelta(seconds=70 + C.GONE_FOR_S + 1))
    assert chat.titles()[-1] == "🇮🇹 ⚽ Goal stands 0-2" and "<code>0 - 2</code>" in chat.cards[-1]["text"]


def _no_side(frame: dict, goal_id: str = "45798999") -> dict:
    """The goal as a feed lists it with no club beside it."""
    next(k for k in frame["keyEvents"] if k["id"] == goal_id).pop("team", None)
    return frame


def test_a_struck_goal_with_no_side_stands_only_on_a_scoreboard_that_counts_it(match, chat):
    """A goal the feed gives no club is read gone by the totals (two goals on
    file, one on the scoreboard). It is read back the same way: every listed
    goal counted, this one among them. The first version left the goals with
    no side out of that count, the struck one included, so one goal on the
    scoreboard was "as many as the list holds" and the goal stood again."""
    game = match(PISA_ROMA)
    game.look("54'")
    game.look("55'")
    game.look("61'", frame=_no_side(_before_the_review(game.summary)))
    assert len(chat.cards) == 2 and game.state()["events"]["goal:45798999"]["credited"] == ""
    gone = _no_line(frame_at(game.summary, "62'"))
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    assert len(chat.edits) == 1 and chat.titles()[-1].startswith("🇮🇹 ❌ Goal cancelled")

    listed = _no_side(_before_the_review(game.summary, score=(0, 1), at="63'"))  # in the list, not on top
    for seconds in (70, 80, 70 + C.GONE_FOR_S + 1, 70 + 2 * C.GONE_FOR_S):
        game.look("63'", frame=listed, at=start + timedelta(seconds=seconds))
    record = game.state()["events"]["goal:45798999"]
    assert record["cancelled"] and "back_since" not in record and "stands_again" not in record
    assert len(chat.edits) == 1 and len(chat.cards) == 3

    counted = _no_side(_before_the_review(game.summary, score=(0, 2), at="64'"))
    game.look("64'", frame=counted, at=start + timedelta(seconds=130))
    game.look("64'", frame=counted, at=start + timedelta(seconds=130 + C.GONE_FOR_S + 1))
    assert len(chat.edits) == 2 and chat.titles()[-1].startswith("🇮🇹 ⚽ Goal stands")


def test_an_older_copy_of_the_same_minute_brings_no_goal_back(match, chat):
    """The goal was ruled out at 63' (gone, a goal short, long enough). Then
    the copy of 63' from before the ruling comes round again, as often as it
    likes: the goal in the list, 0-2 on top. It is older than what was read
    (fewer lines of commentary) and says nothing. The first version brought
    the goal back on one such look, for good, and every card after it was a
    goal out."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = _no_line(frame_at(game.summary, "63'"))
    start = game.when("63'")
    game.look("63'", frame=gone, at=start)
    game.look("63'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    assert chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"

    old = _before_the_review(game.summary)
    _set_score(old, "63'", [0, 2])
    for seconds in (30, 40, 55):  # for longer than a goal must be back to stand
        game.look("63'", frame=old, at=start + timedelta(seconds=seconds))
    record = game.state()["events"]["goal:45798999"]
    assert record["cancelled"] and "stands_again" not in record and "back_since" not in record
    assert len(chat.edits) == 1 and len(chat.cards) == 3

    # and the match goes on a goal down, as the referee has it
    extra = {"like": "45798880", "goal_id": "46000000", "clock": "70'"}
    game.look("70'", frame=_no_line(_with_a_goal(game.summary, "70'", **extra)))
    assert chat.titles()[-1] == "🇮🇹 ⚽ 0-2"


def test_a_new_goal_on_top_does_not_speak_for_a_goal_that_was_struck(match, chat):
    """The struck goal is in the list again (the feed rewrites its events) in
    the look that first lists a new goal of the same side: 0-2 on top is the
    old goal and the new one. The struck one is counted by nobody."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = _no_line(frame_at(game.summary, "62'"))
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))

    def both(clock: str) -> dict:
        frame = _no_line(_with_a_goal(game.summary, clock, like="45798880", goal_id="46000000", clock="70'"))
        ghost = copy.deepcopy(next(k for k in _before_the_review(game.summary)["keyEvents"] if k["id"] == "45798999"))
        frame["keyEvents"].append(ghost)
        _set_score(frame, clock, [0, 2])
        return frame

    at = game.when("70'")
    for seconds in (0, 15, 40):
        game.look("70'", frame=both("70'"), at=at + timedelta(seconds=seconds))
        record = game.state()["events"]["goal:45798999"]
        assert record["cancelled"] and "back_since" not in record  # not at the first look either
    assert chat.titles()[3:] == ["🇮🇹 ⚽ 0-2"]  # the new goal's card, and no "stands"


def test_a_goal_for_the_other_side_does_not_hide_a_goal_ruled_out(match, chat):
    """Roma's goal leaves the list and the top says 1-1: Pisa have scored (the
    scoreboard counts a goal before its event is listed) and Roma are a goal
    short. Added up, two goals on file and two on top looked like nothing had
    happened."""
    game = _roma_with_both_goals_announced(match, chat)
    gone = _no_line(frame_at(game.summary, "62'"))
    _set_score(gone, "62'", [1, 1])
    start = game.when("62'")
    game.look("62'", frame=gone, at=start)
    game.look("62'", frame=gone, at=start + timedelta(seconds=C.GONE_FOR_S + 1))
    assert len(chat.edits) == 1 and chat.edits[0]["id"] == chat.cards[1]["id"]
    assert game.state()["events"]["goal:45798999"]["cancelled_by"] == "gone from the feed with the score back"


def test_after_a_ruling_the_scoreboard_is_believed_once_it_has_agreed(match, chat):
    """A card that is not a goal's shows the score: the goal events, and never
    behind the scoreboard, which counts a goal before its event is listed.
    Right after a ruling the scoreboard may still count the goal ruled out,
    so it is not asked; once it has shown the corrected score it is asked
    again. (It was never asked again, and for the rest of such a match a red
    card or a penalty that came with a goal showed the score a goal behind.)"""
    game = _roma_with_both_goals_announced(match, chat)
    game.look("62'")  # ruled out by the feed's line, 0-1 on top
    assert chat.titles()[-1] == "🇮🇹 ❌ Goal cancelled 0-1"
    assert game.state()["board_agreed"] == game.state()["events"]["goal:45798999"]["cancelled"]

    penalty = _a_penalty_line(frame_at(game.summary, "70'"), "70'", "Pisa", "Henrik Meister", "9000001")
    _set_score(penalty, "70'", [0, 2])  # Roma have just scored: on top, not in the list yet
    game.look("70'", frame=penalty)
    assert chat.titles()[-1] == "🇮🇹 Penalty" and "<code>0 - 2</code>" in chat.cards[-1]["text"]


def test_a_card_nobody_received_is_not_corrected(match, chat):
    """Quiet hours held the goal's card (or Telegram was down): a line saying
    it was cancelled would be the first the reader hears of it. The goal is
    left out of the score and nothing is sent."""
    game = match(PISA_ROMA)
    game.look("54'")
    game.look("55'")
    chat.delivers = False
    game.look("61'", frame=_before_the_review(game.summary))
    chat.delivers = True
    said = len(chat.cards)
    game.look("62'")
    assert chat.edits == [] and len(chat.cards) == said
    record = game.state()["events"]["goal:45798999"]
    assert record["cancelled"] and record["delivered"] is False and "correction" not in record


def test_the_scorers_under_a_score_leave_a_ruled_out_goal_out(match, chat):
    game = _roma_with_both_goals_announced(match, chat)
    events = game.entry["live_events"]
    assert C.scorers_by_side(events)["away"] == ["Matìas Soulè 55', 61'"]
    assert C.scorers_by_side(events, {"goal:45798999"}) == {"home": [], "away": ["Matìas Soulè 55'"]}
    # a list that does not add up to the score above it is not shown at all
    assert C.scorers_under(events, set(), (0, 1)) == {"home": [], "away": []}
    assert C.scorers_under(events, {"goal:45798999"}, (0, 1))["away"] == ["Matìas Soulè 55'"]


# ---------------------------------------------------------------- red cards


def test_a_straight_red_card_is_announced_for_every_match_of_the_league(match, chat):
    game = match(FIO_CAG)
    game.look("86'")
    before = len(chat.cards)
    game.look("87'")
    game.look("88'")
    (card,) = chat.cards[before:]
    assert card["title"] == "🇮🇹 🟥 Red card" and card["priority"] == N.PRIORITY_NORMAL
    assert card["text"].split("\n") == [
        "<b>Paul Mendy</b> (Cagliari) 87' — straight red",
        "<b>Fiorentina vs Cagliari</b>  <code>2 - 1</code>",
    ]


def test_a_second_yellow_is_a_sending_off_and_a_yellow_card_is_not_news(match, chat):
    game = match(FIO_BOL)
    game.look("82'")
    before = len(chat.cards)
    game.look("83'")
    (card,) = chat.cards[before:]
    assert "<b>Emil Holm</b> (Bologna) 83' — second yellow" in card["text"]
    cautions = [e for e in game.entry["live_events"] if e["type"] == "card" and e["card_type"] == "yellow"]
    assert cautions and not [c for c in chat.cards if "yellow card" in c["title"].lower()]

    late = match(PISA_MILAN)
    late.look("90'")
    before = len(chat.cards)
    late.look("90'+1'")
    assert "<b>Adrien Rabiot</b> (AC Milan) 90'+1' — second yellow" in chat.cards[before]["text"]


def test_a_sending_off_seen_a_look_after_its_caution_is_still_announced(match, chat):
    """Pisa v Milan, 90'+1': Rabiot's second yellow and the red card it brings
    are two events of one man in one minute, and the live tick sees the
    caution first. The first version knew an event by its kind, its minute
    ("90'") and the man, so the red card was one it had seen."""
    game = match(PISA_MILAN)
    game.look("90'")
    caution_only = frame_at(game.summary, "90'+1'")
    caution_only["keyEvents"] = [k for k in caution_only["keyEvents"] if k["id"] != "46975845"]
    said = len(chat.cards)
    game.look("90'+1'", frame=caution_only)
    assert len(chat.cards) == said  # a caution is not news
    game.look("90'+1'")
    (card,) = chat.cards[said:]
    assert "<b>Adrien Rabiot</b> (AC Milan) 90'+1' — second yellow" in card["text"]
    game.look("90'+2'")
    assert len(chat.cards) == said + 1


def test_two_goals_of_one_man_in_one_stoppage_period_are_two_goals(match, chat):
    """Both are minute "90'" to a key that leaves the added time out."""
    game = match(FIO_CAG)
    game.look("90'+1'")
    game.look("90'+2'")
    assert chat.titles()[-1] == "🇮🇹 ⚽ 3-1"
    said = len(chat.cards)
    brace = _with_a_goal(game.summary, "90'+4'", like="56210326", goal_id="56210399", clock="90'+4'")
    game.look("90'+4'", frame=brace)
    (card,) = chat.cards[said:]
    assert card["title"] == "🇮🇹 ⚽ 4-1" and card["text"].startswith("<b>Christ Inao Oulaï</b> (Fiorentina) 90'+4'")
    game.look("90'+4'", frame=brace)
    assert len(chat.cards) == said + 1


def test_with_a_bet_on_the_match_a_card_wakes_somebody_and_says_so(match, chat):
    game = match(FIO_CAG)
    game.bets = {"has_bets": True, "bets": [{"selection": "Over 2.5", "odds": 1.9, "stake": 10, "is_winning": True}]}
    game.look("86'")
    before = len(chat.cards)
    game.look("87'")
    (card,) = chat.cards[before:]
    assert card["priority"] == N.PRIORITY_URGENT
    assert card["text"].endswith("You have 1 bet on this match.")


# ---------------------------------------------------------------- added time


def test_added_time_is_announced_once_a_half(match, chat):
    game = match(FIO_CAG)
    game.look("45'")
    before = len(chat.cards)
    game.look("45'+1'")
    game.look("45'+2'")
    (first,) = chat.cards[before:]
    assert first["title"] == "🇮🇹 ⏱ +2' added time"
    assert first["text"].split("\n") == [
        "2 minutes added to the first half",
        "<b>Fiorentina vs Cagliari</b>  <code>2 - 1</code>",
    ]
    game.look("90'")
    before = len(chat.cards)
    game.look("90'+1'")
    game.look("90'+1'")
    (second,) = chat.cards[before:]
    assert second["title"] == "🇮🇹 ⏱ +4' added time" and "added to the second half" in second["text"]


def test_the_first_halfs_added_time_is_not_news_once_the_half_is_over(match, chat):
    """The feed wrote the line late, or the loop was down: read at the interval
    or in the second half, "2 minutes added to the first half" is not said."""
    game = match(FIO_CAG)
    game.look("45'")
    before = len(chat.cards)
    game.look("HT")
    assert [c["title"] for c in chat.cards[before:]] == ["🇮🇹 ⏸ HT 2-1"]
    assert game.state()["events"]["added_time:1"]["sent"] is False

    late = match(FIO_BOL)
    late.look("40'")
    before = len(chat.cards)
    late.look("52'")  # the next look is in the second half: a goal, and no first-half board
    assert [c["title"] for c in chat.cards[before:]] == ["🇮🇹 ⚽ 0-2"]


def test_a_match_first_seen_in_the_second_half_says_nothing_of_the_first(match, chat):
    game = match(FIO_BOL)
    game.look("54'")  # 0-2: the goals of 25' and 52', the board of 45'+2', the penalty taken back at 47'
    assert chat.titles() == ["🇮🇹 ⚽ 0-2"]  # the goal of two minutes ago, and nothing older
    sent = {key for key, record in game.state()["events"].items() if record["sent"]}
    assert len(sent) == 1 and game.state()["events"]["added_time:1"]["sent"] is False


def test_no_added_time_is_not_an_announcement(match, chat):
    """Recorded live on 2026-12-14: "Fourth official has announced 0 minutes
    of added time." The half-time card follows in the same look."""
    game = match("live_cards/live_401874783_half_time.json.gz")
    data = game.look("HT", frame=game.summary)
    assert [(n["kind"], n["minutes"]) for n in data["notices"]] == [("added_time", 0)]
    assert chat.titles() == ["🇮🇹 ⏸ HT 1-0"]
    assert game.state()["events"]["added_time:1"]["sent"] is False


# ---------------------------------------------------------------- penalties


def test_a_penalty_is_announced_when_given_and_its_goal_is_the_goal_card(match, chat):
    game = match(FIO_BOL)
    game.look("71'")
    before = len(chat.cards)
    game.look("72'")
    (award,) = chat.cards[before:]
    assert award["title"] == "🇮🇹 Penalty"
    assert award["text"].split("\n") == [
        "Penalty to <b>Fiorentina</b> 72'",
        "Handball by Lewis Ferguson",
        "<b>Fiorentina vs Bologna</b>  <code>0 - 2</code>",
    ]
    game.look("73'")
    game.look("74'")
    (goal,) = chat.cards[before + 1 :]
    assert goal["title"] == "🇮🇹 ⚽ 1-2"
    assert goal["text"].split("\n")[:2] == ["<b>Albert Gudmundsson</b> (Fiorentina) 73'", "Penalty"]


def test_a_penalty_already_scored_when_first_seen_is_the_goal_card_alone(match, chat):
    game = match(FIO_BOL)
    game.look("71'")
    before = len(chat.cards)
    game.look("73'")  # the feed is read a minute apart: award and goal arrive together
    assert [c["title"] for c in chat.cards[before:]] == ["🇮🇹 ⚽ 1-2"]
    game.look("75'")
    assert len(chat.cards) == before + 1


def test_a_penalty_the_video_referee_gives_says_so(match, chat):
    game = match(FIO_BOL)
    game.look("90'")
    before = len(chat.cards)
    game.look("90'+3'")
    award = next(c for c in chat.cards[before:] if c["title"].startswith("🇮🇹 Penalty"))
    assert award["title"] == "🇮🇹 Penalty (VAR)"
    assert award["text"].split("\n")[:2] == [
        "Penalty to <b>Fiorentina</b> 90'+1' — given after a VAR review",
        "Handball by Federico Bernardeschi",
    ]
    assert sum(1 for c in chat.cards[before:] if "Penalty" in c["title"]) == 1


def test_a_penalty_won_and_then_put_against_the_woodwork(match, chat):
    game = match(PISA_MILAN)
    game.look("53'")
    before = len(chat.cards)
    game.look("54'")
    game.look("56'")
    game.look("57'")
    award, miss = chat.cards[before:]
    assert award["text"].split("\n")[:2] == [
        "Penalty to <b>AC Milan</b> 54'",
        "Strahinja Pavlovic was fouled in the area",
    ]
    assert miss["title"] == "🇮🇹 Penalty off the woodwork"
    assert miss["text"].split("\n") == [
        "<b>Niclas Füllkrug</b> (AC Milan) 56' — against the woodwork",
        "<b>Pisa vs AC Milan</b>  <code>0 - 1</code>",
    ]


def test_a_saved_penalty_names_the_keeper(match, chat):
    game = match(SAS_LAZ)
    game.look("49'")
    before = len(chat.cards)
    game.look("50'")
    (save,) = chat.cards[before:]  # the award of the 47th minute was announced before
    assert save["title"] == "🇮🇹 Penalty saved"
    assert save["text"].split("\n")[0] == "<b>Mattia Zaccagni</b> (Lazio) 50' — saved by Stefano Turati"


def _a_penalty_line(frame: dict, clock: str, club: str, fouled: str, play_id: str) -> dict:
    """``frame`` with one more line of commentary: a penalty given to
    ``club``, in the feed's own wording."""
    last = max(c.get("sequence") or 0 for c in frame["commentary"])
    frame["commentary"].append(
        {
            "sequence": last + 1,
            "time": {"displayValue": clock},
            "text": f"Penalty {club}. {fouled} draws a foul in the penalty area.",
            "play": {"id": play_id, "type": {"text": "Penalty", "type": "penalty"}},
        }
    )
    return frame


def test_an_award_the_feed_moves_by_a_minute_is_the_same_penalty(match, chat):
    """Sassuolo v Lazio, 47': the feed's lines of the award, a minute later
    under the 48th. One penalty, said once."""
    game = match(SAS_LAZ)
    game.look("46'")
    game.look("47'")
    assert chat.titles()[-1] == "🇮🇹 Penalty (VAR)"
    said = len(chat.cards)
    moved = frame_at(game.summary, "48'")
    for line in moved["commentary"]:
        if line["time"]["displayValue"] == "47'" and "enalty" in line["text"]:
            line["time"]["displayValue"] = "48'"
    game.look("48'", frame=moved)
    assert len(chat.cards) == said
    assert game.state()["events"]["penalty:away:48"]["sent"] is False


def test_a_second_penalty_soon_after_one_that_was_taken_is_another_penalty(match, chat):
    """The same match: the penalty of the 47th minute is saved at 50'. One
    given to Lazio again at 52' (put into the feed here) is inside the minutes
    in which an award may come back under another minute. It is not that
    award: that one was taken. The first version said nothing of it."""
    game = match(SAS_LAZ)
    for clock in ("46'", "47'", "50'"):
        game.look(clock)
    said = len(chat.cards)
    again = _a_penalty_line(frame_at(game.summary, "52'"), "52'", "Lazio", "Mattia Zaccagni", "54386001")
    game.look("52'", frame=again)
    game.look("52'", frame=again)
    (card,) = chat.cards[said:]
    assert card["title"] == "🇮🇹 Penalty" and card["text"].startswith("Penalty to <b>Lazio</b> 52'")


def test_a_penalty_given_again_after_one_was_taken_back_is_said(match, chat):
    """Fiorentina v Bologna: the award of the 46th minute is taken back at
    47'. A penalty given to Fiorentina at 49' is a new one."""
    game = match(FIO_BOL)
    game.look("45'+2'")
    game.look("HT")
    game.look("46'", frame=_with_the_award(game.summary))
    game.look("47'")
    assert chat.titles()[-2:] == ["🇮🇹 Penalty", "🇮🇹 No penalty (VAR)"]
    said = len(chat.cards)
    game.look(
        "49'", frame=_a_penalty_line(frame_at(game.summary, "49'"), "49'", "Fiorentina", "Moise Kean", "46247444")
    )
    (card,) = chat.cards[said:]
    assert card["title"] == "🇮🇹 Penalty" and card["text"].startswith("Penalty to <b>Fiorentina</b> 49'")


def _with_the_award(summary: dict) -> dict:
    """Fiorentina v Bologna at 46': the penalty the referee gives Fiorentina,
    before the video referee takes it back at 47'. The feed drops an award's
    lines when it is overturned (0 of 38 archived "No Penalty" decisions still
    had one), so the line is rebuilt in the feed's own wording."""
    return _a_penalty_line(frame_at(summary, "46'"), "46'", "Fiorentina", "Moise Kean", "46247001")


def test_a_penalty_taken_back_is_said_only_when_the_penalty_had_been_announced(match, chat):
    game = match(FIO_BOL)
    game.look("45'+2'")
    game.look("HT")
    before = len(chat.cards)
    game.look("46'", frame=_with_the_award(game.summary))
    assert [c["title"] for c in chat.cards[before:]] == ["🇮🇹 Penalty"]
    game.look("47'")  # the real feed: "VAR Decision: No Penalty Fiorentina."
    game.look("48'")
    (taken_back,) = chat.cards[before + 1 :]
    assert taken_back["title"] == "🇮🇹 No penalty (VAR)"
    assert taken_back["text"].split("\n")[0] == (
        "The penalty given to <b>Fiorentina</b> is taken back after a VAR review 47'"
    )

    # the match as the archive has it: nobody was told of a penalty, so nothing is taken back
    quiet = match(FIO_BOL)
    quiet.entry = quiet.new_entry()
    C.SENT_STATE_FILE.unlink()
    seen = len(chat.cards)
    quiet.look("46'")
    quiet.look("47'")
    quiet.look("48'")
    assert len(chat.cards) == seen


def test_a_penalty_nobody_was_told_of_is_not_taken_back(match, chat):
    """Quiet hours held the "Penalty" card (or Telegram was down): "the
    penalty is taken back" would be the first the chat hears of a penalty."""
    game = match(FIO_BOL)
    game.look("45'+2'")
    game.look("HT")
    chat.delivers = False
    game.look("46'", frame=_with_the_award(game.summary))
    chat.delivers = True
    said = len(chat.cards)
    assert chat.titles()[-1] == "🇮🇹 Penalty"  # it was tried
    game.look("47'")  # the real feed: "VAR Decision: No Penalty Fiorentina."
    game.look("48'")
    assert len(chat.cards) == said
    (award,) = [r for r in game.state()["events"].values() if r.get("kind") == "penalty_awarded"]
    assert award["sent"] is True and award["delivered"] is False and "cancelled" not in award


# ---------------------------------------------------------------- half time, full time


def test_half_time_is_one_card_with_the_scorers_and_the_half_in_numbers(match, chat):
    game = match(FIO_CAG)
    for clock in ("14'", "39'", "44'", "45'+1'"):
        game.look(clock)
    before = len(chat.cards)
    game.look("HT")
    game.look("HT")
    game.look("HT", fast=False)
    (card,) = chat.cards[before:]
    assert card["title"] == "🇮🇹 ⏸ HT 2-1" and card["priority"] == N.PRIORITY_NORMAL
    lines = card["text"].split("\n")
    assert lines[:3] == [
        "<b>Fiorentina vs Cagliari</b>  <code>2 - 1</code>",
        "⚽ Fiorentina: Mateo Pellegrino 39', 44'",
        "⚽ Cagliari: Michel Adopo 14'",
    ]
    assert lines[3].startswith("Shots ") and "Possession 56%-44%" in lines[3]
    assert game.entry["_ht_notified"] is True and game.entry["status"] == "half_time"
    assert "half_time" in game.state()["latches"]
    assert game.state()["latches"]["half_time_card"]["message_id"] == card["id"]

    game.look("46'")
    assert len(chat.cards) == before + 1


def test_the_half_time_picture_carries_the_same_scorers_and_rows(match, chat, monkeypatch):
    drawn: list = []
    monkeypatch.setattr(C, "_render", lambda card: drawn.append(card) or b"\xff\xd8\xff-card")
    game = match(FIO_CAG)
    game.look("45'+2'")
    game.look("HT")
    card = next(c for c in drawn if getattr(c, "kind", "") == "half_time")
    assert (card.home_score, card.away_score) == (2, 1)
    assert card.home_scorers == ("Mateo Pellegrino 39', 44'",) and card.away_scorers == ("Michel Adopo 14'",)
    assert [row[0] for row in card.stats][:4] == ["Shots", "On target", "Possession", "Corners"]
    assert chat.cards[-1]["photo"] == b"\xff\xd8\xff-card"


def test_the_full_time_card_is_a_picture_sent_once(match, chat, monkeypatch):
    """Through the real ``poll_once``: the card gets the scorers, the stats and
    the picture, and its latch is in the sent-state, so a matchday file that
    lost its own latch does not bring the card back."""
    from tests.test_live_ping_gate import _drive_poll

    drawn: list = []
    monkeypatch.setattr(C, "_render", lambda card: drawn.append(card) or b"\xff\xd8\xff-full-time")
    game = match(FIO_CAG)
    game.look("90'+2'")
    game.look("FT")
    assert game.entry["status"] == "completed" and game.entry["final_score"] == [3, 1]
    finished = copy.deepcopy(game.entry)
    monkeypatch.setattr(C, "_now", lambda: game.when("FT"))

    sent, matchday = _drive_poll(monkeypatch, match_key=game.key, match_data=finished, has_bets=False)
    (card,) = sent
    assert (card["home_score"], card["away_score"]) == (3, 1)
    assert card["scorers"] == {
        "home": ["Mateo Pellegrino 39', 44'", "Christ Inao Oulaï 90'+2'"],
        "away": ["Michel Adopo 14'"],
    }
    assert ("Shots", "27", "5") in card["stats"] and ("Red cards", "0", "1") in card["stats"]
    assert card["photo"] == b"\xff\xd8\xff-full-time"
    full_time = next(c for c in drawn if getattr(c, "kind", "") == "full_time")
    assert full_time.home_scorers == ("Mateo Pellegrino 39', 44'", "Christ Inao Oulaï 90'+2'")
    assert matchday["matches"][game.key]["_ft_notified"] is True
    assert C.full_time_sent(game.key, finished) is True

    again, matchday = _drive_poll(monkeypatch, match_key=game.key, match_data=finished, has_bets=False)
    assert again == [] and matchday["matches"][game.key]["_ft_notified"] is True


def test_a_full_time_card_that_cannot_be_dressed_still_goes(match, monkeypatch):
    from tests.test_live_ping_gate import _drive_poll

    def broken(*args, **kwargs):
        raise RuntimeError("no state")

    monkeypatch.setattr(C, "full_time_sent", broken)
    done = {"status": "completed", "final_score": [2, 1], "snapshots": [],
            "home_team": "AS Roma", "away_team": "Atalanta BC", "league": "serie_a"}  # fmt: skip
    sent, matchday = _drive_poll(monkeypatch, match_key="AS Roma vs Atalanta BC", match_data=done, has_bets=False)
    assert len(sent) == 1 and "photo" not in sent[0]
    assert matchday["matches"]["AS Roma vs Atalanta BC"]["_ft_notified"] is True


# ---------------------------------------------------------------- the gate, the money


def test_two_goals_in_one_look_each_say_what_the_bet_was_at_their_own_score(match, chat, monkeypatch):
    """Fiorentina v Cagliari read at 38' and again at 44': Pellegrino's 1-1
    and his 2-1 arrive together. The bets were asked once, at the last score,
    and the 1-1 card said "winning" for an Over 2.5 the second goal had won."""
    game = match(FIO_CAG)
    game.look("38'")
    asked: list[tuple[int, int]] = []

    def bets(match_key, home, away, minute, **kwargs):
        asked.append((home, away))
        won = True if home + away >= 3 else None
        return {"has_bets": True, "bets": [{"selection": "Over 2.5", "odds": 1.9, "stake": 10, "is_winning": won}]}

    monkeypatch.setattr(LM, "_get_bet_context", bets)
    game.look("44'")
    level, ahead = chat.cards[-2:]
    assert (level["title"], ahead["title"]) == ("🇮🇹 ⚽ 1-1", "🇮🇹 ⚽ 2-1")
    assert "⏳ <b>Over 2.5</b>" in level["text"] and "winning" not in level["text"]
    assert "✅ <b>Over 2.5</b> @ 1.90 — winning" in ahead["text"]
    assert asked == [(2, 1), (1, 1)]  # the gate once, then only the card whose score is another


def test_a_match_whose_cards_are_off_is_written_down_and_never_sent_later(match, chat):
    game = match(FIO_CAG, mode="bets")  # only matches with a bet on them
    for clock in ("14'", "39'", "44'", "45'+1'", "HT", "87'"):
        game.look(clock)
    assert chat.cards == []
    events = game.state()["events"]
    assert events["goal:56205399"]["sent"] is False and "half_time" in game.state()["latches"]

    game.bets = {"has_bets": True, "bets": []}  # a bet lands on it: only what comes next is news
    game.look("88'")
    assert chat.cards == []
    game.look("90'+2'")
    assert chat.titles() == ["🇮🇹 ⚽ 3-1", "🇮🇹 ⏱ +4' added time"]
    assert {card["priority"] for card in chat.cards} == {N.PRIORITY_URGENT}


def test_another_league_is_silent_without_a_bet_and_loud_with_one(match, chat):
    game = match(FIO_CAG, league="premier_league")
    game.look("14'")
    assert chat.cards == []
    game.bets = {"has_bets": True, "bets": []}
    game.look("39'")
    assert [card["title"][-5:] for card in chat.cards] == ["⚽ 1-1"]
    assert chat.cards[0]["priority"] == N.PRIORITY_URGENT


def test_the_journal_is_read_only_when_there_is_something_to_say(match, chat):
    """The fast tick looks every few seconds: the bet journal is not read at
    each of them (it was, before: once per tick per match)."""
    game = match(FIO_CAG)
    game.look("10'")
    assert game.money_asked == 1  # once, at the match's first sight
    for _ in range(5):
        game.look("12'")
    assert game.money_asked == 1
    game.look("14'")
    assert game.money_asked == 2 and len(chat.cards) == 1
    game.look("15'")
    assert game.money_asked == 2


def test_one_card_that_fails_does_not_cost_the_others_and_is_not_sent_again(match, chat, monkeypatch, caplog):
    def broken(**kwargs):
        raise RuntimeError("a builder bug")

    monkeypatch.setattr(N, "notify_red_card", broken)
    game = match(FIO_CAG)
    game.look("86'")
    before = len(chat.cards)
    with caplog.at_level(logging.ERROR):
        game.look("90'+2'")  # the red card, the board and the last goal in one look
    assert [c["title"] for c in chat.cards[before:]] == ["🇮🇹 ⚽ 3-1", "🇮🇹 ⏱ +4' added time"]
    assert "the red_card card of Fiorentina vs Cagliari failed" in caplog.text
    red = game.state()["events"]["card:56210131"]
    assert red["sent"] is True and red["error"] is True and red["delivered"] is False
    monkeypatch.undo()


def test_a_failure_inside_the_cards_never_reaches_the_tick(monkeypatch, caplog):
    monkeypatch.setattr(C, "announce", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("state on fire")))
    with caplog.at_level(logging.ERROR):
        LM._send_live_event_notifications("A vs B", {}, [], [{"type": "goal", "minute": 3, "player": "X"}])
    assert "Live cards failed for A vs B" in caplog.text


def test_the_monitor_keeps_the_clubs_the_feed_names_for_the_full_time_card(match, chat):
    game = match(FIO_CAG)
    game.look("10'")
    teams = game.entry["live_teams"]
    assert (teams["home"]["id"], teams["home"]["name"], teams["home"]["color"]) == ("109", "Fiorentina", "4c1d84")
    assert teams["away"]["logo"] == "https://a.espncdn.com/i/teamlogos/soccer/500/2925.png"


# ---------------------------------------------------------------- the sent-state file


def test_the_state_is_on_disk_before_the_next_card_is_built(match, chat, monkeypatch):
    """A card that is sent is written down at once: whatever fails after it,
    it is not sent again by a process that starts over."""
    seen_on_disk: list[bool] = []
    real_red = N.notify_red_card

    def red(**kwargs):
        events = json.loads(C.SENT_STATE_FILE.read_text())["matches"][f"{game.key}|2026-12-07"]["events"]
        seen_on_disk.append(events.get("goal:56210326", {}).get("sent") is True)
        return real_red(**kwargs)

    monkeypatch.setattr(N, "notify_red_card", red)
    game = match(FIO_CAG)
    game.look("86'")
    game.look("90'+2'")  # the last goal is sent before the red card of the same look
    assert seen_on_disk == [True]


def test_a_state_file_that_cannot_be_read_is_set_aside_not_written_over(match, chat, caplog):
    game = match(FIO_CAG)
    game.look("14'")
    C.SENT_STATE_FILE.write_text('{"matches": {"cut off mid-wri')
    with caplog.at_level(logging.ERROR):
        game.look("15'")
    aside = C.SENT_STATE_FILE.with_name("live_cards_sent.unreadable.json")
    assert aside.read_text() == '{"matches": {"cut off mid-wri'
    assert "cannot be read" in caplog.text
    assert len(chat.cards) == 1  # the matchday's own events still say what was seen
    assert json.loads(C.SENT_STATE_FILE.read_text())["matches"]  # and a new state was started
    assert not list(C.SENT_STATE_FILE.parent.glob("*.tmp*"))


def test_the_first_file_set_aside_is_kept_when_a_second_cannot_be_read(match, chat):
    """The copy set aside is what says how the state was lost: a second bad
    file does not write over it."""
    game = match(FIO_CAG)
    aside = C.SENT_STATE_FILE.with_name("live_cards_sent.unreadable.json")
    C.SENT_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    C.SENT_STATE_FILE.write_text("the first one")
    game.look("13'")
    C.SENT_STATE_FILE.write_text("[]")  # reads as JSON, and is not a state of matches
    game.look("14'")
    assert aside.read_text() == "the first one"
    assert f"{game.key}|2026-12-07" in json.loads(C.SENT_STATE_FILE.read_text())["matches"]


def _lock_is_held() -> bool:
    import fcntl

    with open(C.SENT_STATE_FILE.with_name(".live_cards.lock"), "a") as other:
        try:
            fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(other.fileno(), fcntl.LOCK_UN)
        return False


def test_one_process_announces_at_a_time(match, chat, monkeypatch):
    """The dashboard's "poll now" runs the same poll as the live loop, in
    another process: both read the state, both sent the goal's card, and the
    later write dropped the other's records. From reading the state to
    writing it the cards hold a lock; a second caller waits for it."""
    held: list[bool] = []
    real = chat.notify

    def notify(*args, **kwargs):
        held.append(_lock_is_held())
        return real(*args, **kwargs)

    monkeypatch.setattr(N, "notify", notify)
    game = match(FIO_CAG)
    game.look("14'")
    assert held == [True] and len(chat.cards) == 1
    assert _lock_is_held() is False  # and it is let go, also for the next look
    game.look("39'")
    assert held == [True, True]


def test_the_full_time_card_is_sent_under_the_same_lock(monkeypatch):
    from tests.test_live_ping_gate import _drive_poll

    held: list[bool] = []
    monkeypatch.setattr(C, "full_time_extras", lambda *args: held.append(_lock_is_held()) or {})
    done = {"status": "completed", "final_score": [2, 1], "snapshots": [],
            "home_team": "AS Roma", "away_team": "Atalanta BC", "league": "serie_a"}  # fmt: skip
    sent, matchday = _drive_poll(monkeypatch, match_key="AS Roma vs Atalanta BC", match_data=done, has_bets=False)
    assert held == [True] and len(sent) == 1 and _lock_is_held() is False
    assert C.full_time_sent("AS Roma vs Atalanta BC", done) is True


@contextlib.contextmanager
def _somebody_else_has_the_turn():
    """Another process is sending cards: the lock, held through another open
    file (which is what another process is to ``flock``)."""
    import fcntl

    path = C.SENT_STATE_FILE.with_name(".live_cards.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as other:
        fcntl.flock(other.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(other.fileno(), fcntl.LOCK_UN)


def test_a_look_that_is_not_given_the_turn_says_nothing_and_loses_nothing(match, chat, monkeypatch, caplog):
    """The other process does not finish (Telegram is not answering: one card
    is a minute of retries). The look waits ``LOCK_WAIT_S``, not for as long
    as it takes; it sends nothing and writes nothing down, and its goal is
    said at the next look. By then the goal is in the matchday's own events:
    asked whether THAT file held it, the cards called it announced and it was
    never said."""
    monkeypatch.setattr(C, "LOCK_WAIT_S", 0.2)
    game = match(FIO_CAG)
    game.look("13'")
    with _somebody_else_has_the_turn(), caplog.at_level(logging.WARNING):
        began = time.monotonic()
        game.look("14'")
        waited = time.monotonic() - began
    assert chat.cards == [] and 0.2 <= waited < 3
    assert "left to the next" in caplog.text
    assert "goal:56205399" not in game.state()["events"]
    assert any(e.get("id") == "56205399" for e in game.entry["live_events"])  # the matchday has it

    game.look("14'")
    game.look("15'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]


def test_the_first_look_of_a_match_not_given_the_turn_loses_nothing(match, chat, monkeypatch):
    """The same, at the first look the cards ever take at the match: the
    sent-state knows nothing of it, and at such a first sight the matchday's
    own events are taken as said by whoever ran before. The goal of the
    refused look was in the matchday file by the second look, was called
    "held before" and was never said. The look writes on the entry what it
    owes before it asks for its turn; the note outlives a restart (the entry
    is the matchday file's) and is gone once a look has run to its end."""
    monkeypatch.setattr(C, "LOCK_WAIT_S", 0.2)
    game = match(FIO_CAG)
    with _somebody_else_has_the_turn():
        game.look("14'")
    assert chat.cards == [] and not C.SENT_STATE_FILE.exists()
    assert "goal:56205399" in game.entry[C.OWED]

    game.entry = json.loads(json.dumps(game.entry))  # the loop restarts: the entry as the file holds it
    game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"] and C.OWED not in game.entry
    game.look("15'")
    assert len(chat.cards) == 1


def test_the_first_look_of_a_match_that_failed_loses_nothing(match, chat, monkeypatch, caplog):
    game = match(FIO_CAG)
    real = C._announce

    def broken(*args, **kwargs):
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(C, "_announce", broken)
    with caplog.at_level(logging.ERROR):
        game.look("14'")
        game.look("14'")  # twice: what the first look owes is still owed
    assert chat.cards == [] and "goal:56205399" in game.entry[C.OWED]
    monkeypatch.setattr(C, "_announce", real)
    game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"] and C.OWED not in game.entry


def test_a_look_that_failed_says_its_goal_at_the_next(match, chat, monkeypatch, caplog):
    game = match(FIO_CAG)
    game.look("13'")
    real = C._announce

    def broken(*args, **kwargs):
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(C, "_announce", broken)
    with caplog.at_level(logging.ERROR):
        game.look("14'")  # the monitor says so and reads the next match
    assert chat.cards == [] and "Live cards failed" in caplog.text
    monkeypatch.setattr(C, "_announce", real)
    game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]


def test_a_goal_stored_by_a_tick_that_never_asked_the_cards_is_said_at_the_next(match, chat, monkeypatch):
    """Once the sent-state knows a match, "was this announced?" is that file's
    alone to answer: a goal that reached the matchday file from a tick that
    ended before the cards were asked (nothing was owed, nothing written) is
    not "held before", it is a goal nobody was told."""
    game = match(FIO_CAG)
    game.look("13'")
    with monkeypatch.context() as tick:
        tick.setattr(LM, "_send_live_event_notifications", lambda *args, **kwargs: None)
        game.look("14'")
    assert chat.cards == [] and C.OWED not in game.entry
    assert any(e.get("id") == "56205399" for e in game.entry["live_events"])
    game.look("14'")
    game.look("15'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]


def test_the_full_time_card_waits_for_its_turn_and_goes_at_the_next_poll(monkeypatch):
    from tests.test_live_ping_gate import _drive_poll

    monkeypatch.setattr(C, "LOCK_WAIT_S", 0.1)
    done = {"status": "completed", "final_score": [2, 1], "snapshots": [],
            "home_team": "AS Roma", "away_team": "Atalanta BC", "league": "serie_a"}  # fmt: skip
    with _somebody_else_has_the_turn():
        sent, matchday = _drive_poll(monkeypatch, match_key="AS Roma vs Atalanta BC", match_data=done, has_bets=False)
    assert sent == [] and not matchday["matches"]["AS Roma vs Atalanta BC"].get("_ft_notified")
    assert C.full_time_sent("AS Roma vs Atalanta BC", done) is False

    sent, matchday = _drive_poll(monkeypatch, match_key="AS Roma vs Atalanta BC", match_data=done, has_bets=False)
    assert len(sent) == 1 and matchday["matches"]["AS Roma vs Atalanta BC"]["_ft_notified"] is True


def test_a_lock_that_cannot_be_taken_does_not_cost_a_card(match, chat, monkeypatch, caplog):
    import fcntl

    def refused(fd, operation):
        raise OSError("no locks on this volume")

    monkeypatch.setattr(fcntl, "flock", refused)
    game = match(FIO_CAG)
    with caplog.at_level(logging.ERROR):
        game.look("14'")
    assert chat.titles() == ["🇮🇹 ⚽ 0-1"]
    assert "lock could not be taken" in caplog.text


def test_the_same_two_clubs_on_another_day_are_another_match(match, chat):
    game = match(FIO_CAG)
    game.look("14'")
    assert f"{game.key}|2026-12-07" in json.loads(C.SENT_STATE_FILE.read_text())["matches"]
    entry = {**game.new_entry(), "commence_time": "2027-04-18T13:00:00Z"}
    now = datetime(2027, 4, 18, 13, 20, tzinfo=UTC)
    goal = {"type": "goal", "id": "777", "minute": 14, "clock": "14'", "player": "Someone", "is_home": True,
            "goal_type": "regular", "at": "2027-04-18T13:19:30Z"}  # fmt: skip
    assert C.announce(game.key, entry, [], [goal], feed={"state": "in", "clock": "15'"}, now=now) == ["goal"]
    assert len(chat.cards) == 2


def test_matches_of_last_week_leave_the_state_file(match, chat):
    game = match(FIO_CAG)
    game.look("14'")
    state = json.loads(C.SENT_STATE_FILE.read_text())
    assert len(state["matches"]) == 1 and state["updated_at"].endswith("+00:00")
    later = game.when("14'") + timedelta(days=C.STATE_KEEP_DAYS, hours=1)
    C.announce("Como vs Parma", {"commence_time": later.isoformat()}, [], [], now=later)
    assert list(json.loads(C.SENT_STATE_FILE.read_text())["matches"]) == [f"Como vs Parma|{later:%Y-%m-%d}"]


# ---------------------------------------------------------------- words and rows


@pytest.mark.parametrize(
    "play_type, sentence, how, assist",
    [
        (
            "Goal - Volley",
            "Goal! Sassuolo 2, Torino 1. Domenico Berardi (Sassuolo) left footed shot from the centre of the box to the "
            "bottom right corner. Assisted by Fedde Leysen with a headed pass following a set piece situation.",
            "Left-footed volley from the centre of the box after a set piece",
            "Fedde Leysen (headed pass)",
        ),
        (
            "Goal",
            "Goal! Udinese 1, Como 0. Hassane Kamara (Udinese) left footed shot from the centre of the box to the bottom "
            "right corner. Assisted by Jurgen Ekkelenkamp with a through ball following a fast break.",
            "Left-footed shot from the centre of the box on a fast break",
            "Jurgen Ekkelenkamp (through ball)",
        ),
        (
            "Goal - Free-kick",
            "Goal! Monza 2, Sassuolo 1. Vasilije Adzic (Sassuolo) from a free kick with a right footed shot to the top "
            "left corner.",
            "Right-footed free kick",
            "",
        ),
        (
            "Goal",
            "Goal! Lazio 2, Parma 1. Simone Lontani (Parma) left footed shot from a difficult angle and long range on "
            "the left to the bottom right corner. Assisted by Giovanni Fabbian.",
            "Left-footed shot from a difficult angle and long range on the left",
            "Giovanni Fabbian",
        ),
        (
            "Goal - Header",
            "Goal! Fiorentina 1, Cagliari 1. Mateo Pellegrino (Fiorentina) header from the centre of the box to the "
            "bottom left corner. Assisted by Álex Jiménez with a cross.Goal confirmed following VAR Review.",
            "Header from the centre of the box",
            "Álex Jiménez (cross)",
        ),
        (
            "Penalty - Scored",
            "Goal! Fiorentina 1, Bologna 2. Albert Gudmundsson (Fiorentina) converts the penalty with a right footed "
            "shot to the bottom left corner.",
            "Penalty",
            "",
        ),
    ],
)
def test_the_goal_in_words_from_the_feeds_own_sentences(play_type, sentence, how, assist):
    """ESPN's wording, copied from archived Serie A matches of 2026-27."""
    event = {"type": "goal", "goal_type": "regular", "text": sentence, "play_type": play_type}
    assert C.goal_wording(event) == {"how": how, "assist": assist}


def test_the_words_are_the_shot_tables_reader_not_a_second_one():
    """What the card says of a goal is what the shot table says of the same
    sentence: one reader (``espn_record.shot_wording``)."""
    from scripts.data import espn_record

    summary = _summary(FIO_CAG)
    home_id = E.match_teams(summary)["home"]["id"]
    header = next(e for e in E.parse_key_events(summary["keyEvents"], home_id) if e.get("id") == "56206839")
    read = espn_record.shot_wording(header["text"], header["play_type"])
    assert (read["body_part"], read["zone"], read["from_cross"]) == ("head", "the centre of the box", True)
    assert read["assist"] == "Álex Jiménez"
    assert C.goal_wording(header) == {"how": "Header from the centre of the box", "assist": "Álex Jiménez (cross)"}


def test_a_goal_with_no_sentence_says_less_and_nothing_made_up():
    assert C.goal_wording({"type": "goal", "goal_type": "regular"}) == {"how": "", "assist": ""}
    assert C.goal_wording({"type": "goal", "goal_type": "penalty"}) == {"how": "Penalty", "assist": ""}
    assert C.goal_wording({"type": "goal", "goal_type": "regular", "assist": "Beto"}) == {"how": "", "assist": "Beto"}
    assert C.goal_wording({"type": "goal", "goal_type": "ownGoal", "text": "Own Goal by X, Y."})["how"] == "Own goal"


def test_a_stat_the_feed_did_not_give_is_not_a_row():
    rows = C.stat_rows(
        {
            "shots": {"home": 9, "away": 16},
            "shots_on_target": {"home": 1},  # one side only: not a row, never a 0
            "possession": {"home": 42.1, "away": 57.9},
            "corners": {"home": None, "away": 3},
            "fouls": {"home": 0, "away": 0},  # a counted zero is a number
            "red_cards": {"home": 0, "away": 0},
        }
    )
    assert rows == [("Shots", "9", "16"), ("Possession", "42%", "58%"), ("Fouls", "0", "0")]
    assert C.stat_rows({"red_cards": {"home": 1, "away": 0}}) == [("Red cards", "1", "0")]
    assert C.stat_rows(None) == [] and C.stat_rows({}) == []


def test_the_stat_rows_of_a_real_boxscore():
    rows = C.stat_rows(E.parse_boxscore(_summary(SAS_LAZ)["boxscore"]))
    assert rows[:3] == [("Shots", "9", "16"), ("On target", "1", "8"), ("Possession", "42%", "58%")]
    assert rows[-1] == ("Red cards", "1", "0")


# ---------------------------------------------------------------- crests


class _Download:
    """A streamed answer of ``requests``: the body comes in pieces, and each
    piece may take its time."""

    status_code = 200

    def __init__(self, pieces: list[bytes], clock: list[float] | None = None, seconds_a_piece: float = 0.0):
        self.pieces, self.clock, self.seconds_a_piece = pieces, clock, seconds_a_piece
        self.read = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def iter_content(self, chunk_size=1):
        for piece in self.pieces:
            if self.clock is not None:
                self.clock[0] += self.seconds_a_piece
            self.read += 1
            yield piece


def test_a_crest_is_asked_only_of_espns_image_host(monkeypatch, _live_cards_isolated):
    import requests

    asked: list[str] = []

    monkeypatch.setattr(requests, "get", lambda url, **kwargs: asked.append(url) or _Download([b"\x89PNG", b"-crest"]))
    fetch = _live_cards_isolated.fetch_crest
    assert fetch("https://a.espncdn.com/i/teamlogos/soccer/500/109.png") == b"\x89PNG-crest"
    for address in (
        "http://a.espncdn.com/i/teamlogos/soccer/500/109.png",  # not https
        "https://elsewhere.example/109.png",
        "https://a.espncdn.com.elsewhere.example/109.png",
        "file:///etc/passwd",
        "",
    ):
        assert fetch(address) is None
    assert asked == ["https://a.espncdn.com/i/teamlogos/soccer/500/109.png"]


def test_a_crest_is_fetched_once_and_kept(monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr(C, "fetch_crest", lambda url, budget_s=0.0: asked.append(url) or b"\x89PNG-crest")
    assert C.crest_bytes("109", "https://a.espncdn.com/x.png") == b"\x89PNG-crest"
    assert C.crest_bytes("109", "https://a.espncdn.com/x.png") == b"\x89PNG-crest"
    assert len(asked) == 1 and (C.CREST_DIR / "109.png").read_bytes() == b"\x89PNG-crest"
    assert C.crest_bytes("../../etc", "https://a.espncdn.com/x.png") is None  # an id from a feed is a number
    assert len(asked) == 1


def test_a_crest_that_drips_is_dropped_when_its_time_is_up(monkeypatch, _live_cards_isolated):
    """The timeout of a request is for each read of the socket: a host that
    sends a little every second can hold a goal card for minutes inside it.
    The download is given the card's two seconds as a whole."""
    import requests

    clock = [1000.0]
    monkeypatch.setattr(C.time, "monotonic", lambda: clock[0])
    slow = _Download([b"x" * 10] * 50, clock, seconds_a_piece=0.9)
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: slow)
    fetch = _live_cards_isolated.fetch_crest
    assert fetch("https://a.espncdn.com/i/teamlogos/soccer/500/109.png", budget_s=2.0) is None
    assert slow.read == 3  # 0.9 s, 1.8 s, 2.7 s: dropped there, 47 pieces never read

    # and a body larger than any crest is dropped at the limit
    huge = _Download([b"x" * 65536] * 200)
    monkeypatch.setattr(requests, "get", lambda url, **kwargs: huge)
    assert fetch("https://a.espncdn.com/i/teamlogos/soccer/500/109.png") is None
    assert huge.read < 200


def test_a_crest_that_could_not_be_fetched_is_not_asked_for_at_every_card(monkeypatch):
    """A host that is down costs the first card its two seconds a crest, not
    every card of the match: asked again after ``CREST_RETRY_S``."""
    clock = [5000.0]
    monkeypatch.setattr(C.time, "monotonic", lambda: clock[0])
    asked: list[str] = []
    answer: list[bytes | None] = [None]
    monkeypatch.setattr(C, "fetch_crest", lambda url, budget_s=0.0: asked.append(url) or answer[0])
    for _ in range(3):
        assert C.crest_bytes("109", "https://a.espncdn.com/x.png") is None
    assert len(asked) == 1
    assert C.crest_bytes("110", "https://a.espncdn.com/y.png") is None and len(asked) == 2  # another club is asked

    clock[0] += C.CREST_RETRY_S + 1
    answer[0] = b"\x89PNG-crest"
    assert C.crest_bytes("109", "https://a.espncdn.com/x.png") == b"\x89PNG-crest" and len(asked) == 3
    assert C.crest_bytes("", "https://a.espncdn.com/x.png") is None and len(asked) == 3


# ---------------------------------------------------------------- end to end


def test_from_the_feed_to_telegram_and_back_for_the_correction(monkeypatch, tmp_path, _no_real_notifications):
    """The whole path with nothing stubbed but the network: the feed's reader,
    the monitor, the cards, the builders and the real transports over a
    stand-in Telegram. A goal is one uploaded picture; ruling it out edits
    that message's caption and sends one line."""
    import urllib.request

    from tests.test_notify_photo import TOKEN, _Telegram

    server = _Telegram()
    monkeypatch.setattr(urllib.request, "urlopen", server)
    monkeypatch.setattr(N, "_notify_telegram", _no_real_notifications[0])
    monkeypatch.setattr(N, "_telegram_call", _no_real_notifications.call)
    monkeypatch.setattr(N, "_notify_macos", lambda *a, **k: False)
    monkeypatch.setattr(N, "_sending_suppressed", lambda: False)
    monkeypatch.setattr(
        N, "_load_env_key", lambda k: {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "4242"}.get(str(k), "")
    )
    monkeypatch.setattr(N, "_should_send", lambda ch, cat, pri="": ch == "telegram")
    monkeypatch.setattr(N, "_HISTORY_PATH", tmp_path / "history.jsonl")
    monkeypatch.setattr(C, "_render", lambda card: b"\xff\xd8\xff-a-drawn-card")

    game = Match(monkeypatch, PISA_ROMA)
    game.look("54'")
    game.look("55'")
    game.look("61'", frame=_before_the_review(game.summary))
    assert server.methods() == ["sendPhoto", "sendPhoto"]
    second = server.requests[1]
    assert second["photo"] == b"\xff\xd8\xff-a-drawn-card"
    assert "<b>Matìas Soulè</b> (AS Roma) 61'" in second["fields"]["caption"]
    assert game.state()["events"]["goal:45798999"]["message_id"] == 702

    game.look("62'")
    game.look("63'")
    assert server.methods()[2:] == ["editMessageCaption", "sendMessage"]
    edit, line = server.requests[2]["fields"], server.requests[3]["fields"]
    assert edit["message_id"] == 702 and "<s>Pisa vs AS Roma 0 - 2</s>" in edit["caption"]
    assert "Goal cancelled 0-1" in line["text"]
    history = [json.loads(row) for row in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert [row["channels"].get("telegram_transport") for row in history] == ["photo", "photo", "edit", "text"]
