"""The scorer's picture from Lega Serie A (``scraper/lega_seriea.py``).

What the client must hold to: the season is read from the league's own page,
a fixture is its clubs AND its day, a player is found by shirt number and name
or not at all (two men who fit are nobody), a line-up and a picture are asked
for once, a refusal parks the source for hours with the attempt on file, and
one switch turns it off.

The payloads under ``tests/fixtures/lega/`` are the league's own answers of
2026-12-14, cut to the keys the client reads (the cut was checked against the
whole answer: ``current_season`` / ``trim_matches`` / ``trim_lineup`` give the
same for both). No test asks the site: ``_get`` is the one function that does
and every test here replaces it.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest

from scraper import lega_seriea as L

FIXTURES = Path(__file__).parent / "fixtures" / "lega"
DAY = "2026-12-07"  # Fiorentina v Cagliari


def _fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


@pytest.fixture
def sheet() -> dict:
    return L.trim_lineup(json.loads(_fixture("lineups_fiorentina_cagliari.json")))


class _Site:
    """Stands in for the league's hosts: answers by URL and counts the asks."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.status: dict[str, int] = {}  # a word of the URL -> the status to answer with
        self.picture = b"RIFF....WEBP-celebration"

    def __call__(self, url: str, budget, limit: int) -> tuple[int, bytes]:
        self.asked.append(url)
        for word, status in self.status.items():
            if word in url:
                return status, b""
        if url == L.COMPETITION_URL:
            return 200, _fixture("competition_serie_a.json")
        if url.endswith("/lineups"):
            return 200, _fixture("lineups_fiorentina_cagliari.json")
        if url.endswith("/matches"):
            return 200, _fixture("matches_sample.json")
        if url.startswith(L.MEDIA_BASE + "/playerImages/"):
            return 200, self.picture
        return 404, b""

    def count(self, word: str) -> int:
        return sum(1 for url in self.asked if word in url)


@pytest.fixture
def site(monkeypatch) -> _Site:
    """The source switched on (the suite's default is off) over a stand-in site."""
    stand_in = _Site()
    monkeypatch.setenv(L.SWITCH_ENV, "on")
    monkeypatch.setattr(L, "_get", stand_in)
    return stand_in


def _photo(**changes) -> bytes | None:
    args = {
        "home": "Fiorentina",
        "away": "Cagliari",
        "day": DAY,
        "side": "home",
        "shirt": "32",
        "name": "Mateo Pellegrino",
    }
    return L.player_photo(**{**args, **changes})


# ---------------------------------------------------------------- the season, the fixture


def test_the_season_is_the_one_the_leagues_page_marks_as_current():
    page = json.loads(_fixture("competition_serie_a.json"))
    season = L.current_season(page)
    assert season and season["title"] == "2026/2027"
    assert season["id"].startswith("serie-a::Football_Season::")
    # twenty-odd earlier seasons are tagged on the same page: none of them is taken
    assert sum(1 for tag in page["tags"] if (tag.get("extraData") or {}).get("seasonId")) > 20
    assert L.current_season({"tags": [{"title": "2025/2026", "extraData": {"seasonId": "x"}}]}) is None


def test_a_fixture_is_its_clubs_and_its_day():
    rows = L.trim_matches(json.loads(_fixture("matches_sample.json")))
    first_leg = L.find_match(rows, "Fiorentina", "Cagliari", "2026-12-07")
    assert first_leg.startswith("serie-a::Football_Match::")
    # ESPN's spelling of a club is the same club
    assert L.find_match(rows, "Internazionale", "AC Milan", "2027-02-14")
    assert L.find_match(rows, "Lazio", "AS Roma", "2026-12-13")
    # a day either side is the same fixture (a kickoff near midnight, a date in another clock)
    assert L.find_match(rows, "Fiorentina", "Cagliari", "2026-12-08") == first_leg
    # the return fixture is another match, and the same pair on a day with no match is none
    assert L.find_match(rows, "Cagliari", "Fiorentina", "2027-03-14") not in ("", first_leg)
    assert L.find_match(rows, "Fiorentina", "Cagliari", "2026-11-07") == ""
    assert L.find_match(rows, "Cagliari", "Fiorentina", "2026-12-07") == ""  # sides are not swapped
    assert L.find_match(rows, "Fiorentina", "Cagliari", "not a day") == ""


def test_a_fixture_listed_twice_on_one_day_is_nobodys():
    rows = L.trim_matches(json.loads(_fixture("matches_sample.json")))
    twice = [*rows, {**next(r for r in rows if r["home"] == "Fiorentina"), "id": "another"}]
    assert L.find_match(twice, "Fiorentina", "Cagliari", "2026-12-07") == ""


# ---------------------------------------------------------------- the man


def test_the_scorer_is_the_man_in_that_shirt_with_that_name(sheet):
    home = sheet["home"]
    assert "Pellegrino" in L.join_player(home, "32", "Mateo Pellegrino")["names"][0]
    # the feed's short form, and a name written without its accents
    assert L.join_player(home, "20", "Alex Jimenez")["names"][0] == "Álex Jiménez"
    assert L.join_player(home, "20", "Á. Jiménez")["names"][0] == "Álex Jiménez"


def test_a_shirt_whose_name_does_not_fit_is_nobody(sheet):
    """The number is not enough: a number worn by another man this week (a
    line-up of another day, a feed that mislabels) must not put his face on
    the card."""
    assert L.join_player(sheet["home"], "32", "Moise Kean") is None
    assert L.join_player(sheet["home"], "32", "") is None


def test_without_a_number_only_a_whole_name_that_one_man_has(sheet):
    home = sheet["home"]
    assert L.join_player(home, "", "Mateo Pellegrino")["shirt"] == "32"
    assert L.join_player(home, "999", "Mateo Pellegrino")["shirt"] == "32"  # nobody wears 999
    assert L.join_player(home, "", "Nobody Atall") is None


def test_two_men_who_fit_are_nobody():
    brothers = [
        {"id": "a", "shirt": "9", "names": ["Marcus Thuram", "Thuram"]},
        {"id": "b", "shirt": "19", "names": ["Khéphren Thuram", "Thuram"]},
    ]
    assert L.join_player(brothers, "", "Thuram") is None
    assert L.join_player(brothers, "9", "Thuram")["id"] == "a"
    # a number two men are listed under settles nothing either
    same_shirt = [{**brothers[0]}, {**brothers[1], "shirt": "9"}]
    assert L.join_player(same_shirt, "9", "Thuram") is None


def test_a_line_up_keeps_every_listed_man_with_his_picture_addresses(sheet):
    assert len(sheet["home"]) >= 18 and len(sheet["away"]) >= 18  # the eleven and the bench
    man = L.join_player(sheet["home"], "32", "Mateo Pellegrino")
    assert set(man["images"]) == {"celeb", "middle", "left"}
    assert all(address.startswith("playerImages/") for address in man["images"].values())


# ---------------------------------------------------------------- the client


def test_a_picture_is_found_downloaded_once_and_kept(site):
    assert _photo() == site.picture
    assert site.count("competitions/serie-a") == 1 and site.count("/lineups") == 1
    assert site.count("_celeb") == 1 and site.count("_middle") == 0
    # the line-up is asked under its season: without it the league answers 404
    assert "/seasons/serie-a::Football_Season::" in next(u for u in site.asked if u.endswith("/lineups"))

    asked_before = len(site.asked)
    assert _photo() == site.picture  # from disk
    assert _photo(shirt="20", name="Álex Jiménez") == site.picture  # another man of the same sheet: one picture more
    assert len(site.asked) == asked_before + 1 and site.count("/lineups") == 1

    index = json.loads(L.IMAGE_INDEX.read_text())
    assert len(index["players"]) == 2
    kept = next(iter(index["players"].values()))
    assert kept["variant"] == "celeb" and (L.IMAGE_DIR / kept["file"]).read_bytes() == site.picture
    attempts = json.loads(L.SOURCE_FILE.read_text())["attempts"]
    assert [a["what"] for a in attempts][:4] == ["season", "matches", "lineups", "picture celeb"]
    assert all(a["outcome"] == "ok" and a["at"].endswith("+00:00") for a in attempts)


def test_the_switch_turns_the_source_off(site, monkeypatch):
    monkeypatch.setenv(L.SWITCH_ENV, "off")
    assert _photo() is None and L.prewarm("Fiorentina", "Cagliari", DAY) is False
    assert site.asked == []
    assert not L.SOURCE_FILE.exists()


def test_a_refusal_parks_the_source_for_hours_and_is_on_file(site):
    site.status["/lineups"] = 403
    assert _photo() is None
    source = json.loads(L.SOURCE_FILE.read_text())
    assert "refused (403) on lineups" in source["parked_reason"]
    assert source["attempts"][-1] == {**source["attempts"][-1], "what": "lineups", "outcome": "http 403"}
    assert L.parked() and L._age_hours(source["parked_until"]) < -(L.PARK_HOURS - 0.1)

    asked = len(site.asked)
    del site.status["/lineups"]  # the site answers again: nobody asks it until the park is over
    assert _photo() is None and L.prewarm("Fiorentina", "Cagliari", DAY) is False
    assert len(site.asked) == asked


def test_a_parked_source_still_serves_what_is_on_disk(site):
    assert _photo() == site.picture
    source = json.loads(L.SOURCE_FILE.read_text())
    source["parked_until"] = (L._now() + timedelta(hours=3)).isoformat()
    source["parked_reason"] = "refused (429) on lineups"
    L.SOURCE_FILE.write_text(json.dumps(source))
    asked = len(site.asked)
    assert _photo() == site.picture
    assert _photo(shirt="20", name="Álex Jiménez") is None  # his picture is not on disk, and nobody is asked
    assert len(site.asked) == asked


def test_a_park_that_is_over_lets_the_source_be_asked_again(site):
    L.SOURCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    L.SOURCE_FILE.write_text(
        json.dumps({"parked_until": (L._now() - timedelta(minutes=1)).isoformat(), "parked_reason": "refused (403)"})
    )
    assert L.parked() == ""
    assert _photo() == site.picture


def test_a_line_up_not_published_yet_is_tried_a_few_times_not_at_every_goal(site):
    site.status["/lineups"] = 404
    assert _photo() is None
    assert _photo() is None  # a second goal a minute later: not asked again so soon
    assert site.count("/lineups") == 1
    path = next(L.LINEUP_DIR.glob("*.json"))
    kept = json.loads(path.read_text())
    assert kept["tries"] == 1 and kept["home"] == [] and kept["away"] == []

    # twenty minutes on it is asked again; after the last try, never
    for tries in range(1, L.EMPTY_LINEUP_TRIES):
        kept["asked_at"] = (L._now() - timedelta(minutes=L.EMPTY_LINEUP_RETRY_MIN + 1)).isoformat()
        path.write_text(json.dumps(kept))
        assert _photo() is None
        kept = json.loads(path.read_text())
        assert kept["tries"] == tries + 1
    kept["asked_at"] = (L._now() - timedelta(days=1)).isoformat()
    path.write_text(json.dumps(kept))
    assert _photo() is None
    assert site.count("/lineups") == L.EMPTY_LINEUP_TRIES
    assert L.parked() == ""  # "not there" is an answer, not a refusal


def test_the_next_pose_is_taken_when_the_celebration_is_not_there(site):
    site.status["_celeb"] = 404
    assert _photo() == site.picture
    assert site.count("_celeb") == 1 and site.count("_middle") == 1 and site.count("_left") == 0
    assert next(iter(json.loads(L.IMAGE_INDEX.read_text())["players"].values()))["variant"] == "middle"


def test_a_man_with_no_picture_at_all_is_asked_for_once(site):
    site.status["playerImages/"] = 404
    assert _photo() is None
    assert site.count("playerImages/") == len(L.VARIANTS)
    assert next(iter(json.loads(L.IMAGE_INDEX.read_text())["players"].values()))["missing"] is True
    assert _photo() is None
    assert site.count("playerImages/") == len(L.VARIANTS)


def test_a_man_with_no_picture_is_asked_for_again_after_a_month(site):
    """A man signed in January has no picture the week he arrives, and the
    league makes one. "Never again" was for the life of the index file."""
    site.status["playerImages/"] = 404
    assert _photo() is None
    del site.status["playerImages/"]
    assert _photo() is None and site.count("playerImages/") == len(L.VARIANTS)  # not inside the month

    index = json.loads(L.IMAGE_INDEX.read_text())
    (man,) = index["players"].values()
    man["asked_at"] = (L._now() - timedelta(days=L.MISSING_RETRY_DAYS + 1)).isoformat()
    L.IMAGE_INDEX.write_text(json.dumps(index))
    assert _photo() == site.picture
    assert "missing" not in next(iter(json.loads(L.IMAGE_INDEX.read_text())["players"].values()))


def test_running_out_of_time_parks_nothing_and_writes_no_man_off(site, monkeypatch):
    """The card's few seconds are ours: when they run out mid-way the source is
    not at fault and the picture is asked for again at the next goal."""
    assert L.prewarm("Fiorentina", "Cagliari", DAY) is True
    site.status["playerImages/"] = 0  # no answer...
    with monkeypatch.context() as late:
        late.setattr(L._Budget, "spent", lambda self: True)  # ...because our time was up
        assert _photo() is None
    assert L.parked() == "" and not L.IMAGE_INDEX.exists()
    assert json.loads(L.SOURCE_FILE.read_text())["attempts"][-1]["outcome"] == "not inside the budget"
    del site.status["playerImages/"]
    assert _photo() == site.picture


def test_a_server_error_waits_minutes_not_hours(site):
    site.status["/matches"] = 503
    assert _photo() is None
    source = json.loads(L.SOURCE_FILE.read_text())
    assert "no answer (503)" in source["parked_reason"]
    assert 0 < -L._age_hours(source["parked_until"]) * 60 <= L.RETRY_MIN


def test_an_address_from_the_feed_is_only_ever_a_path_under_the_media_host(site, monkeypatch):
    """The line-up is somebody else's JSON: a picture "address" that is a URL
    of another host, or climbs out of the folder, is not requested."""
    payload = json.loads(_fixture("lineups_fiorentina_cagliari.json"))
    for group in ("fielded", "benched"):
        for player in payload["home"][group]:
            player["imagery"] = {
                "playerImage_home_celeb": "https://elsewhere.example/steal.webp",
                "playerImage_home_middle": "playerImages/../../secrets.webp",
                "playerImage_home_left": "/etc/passwd",
            }
    real = site.__call__

    def tampered(url, budget, limit):
        status, body = real(url, budget, limit)
        return (status, json.dumps(payload).encode()) if url.endswith("/lineups") else (status, body)

    monkeypatch.setattr(L, "_get", tampered)
    assert _photo() is None
    assert not [u for u in site.asked if "elsewhere" in u or "secrets" in u or "passwd" in u]
    assert site.count("playerImages/") == 0


@pytest.mark.parametrize(
    "bad", ["../../../outside", "serie-a::Football_Player::../../x", "a/b", "id with spaces", "id?x=1", "", None]
)
def test_an_id_from_the_feed_names_a_file_only_when_it_is_an_id(bad):
    """An id goes into a file name (the line-up of a match, a man's picture)
    and into the address of the next request. A row whose id is not letters,
    digits, "-" and "_" between the feed's "::" is not kept at all."""
    good = "serie-a::Football_Player::7eea4a3905274129bc4fdfec8574cc43"
    sheet = L.trim_lineup({"home": {"fielded": [{"playerId": bad}, {"playerId": good, "bibNumber": "1"}]}})
    assert [man["id"] for man in sheet["home"]] == ["7eea4a3905274129bc4fdfec8574cc43"]

    clubs = {"home": {"shortName": "Milan"}, "away": {"shortName": "Inter"}, "matchDateUtc": "2026-10-31T19:45:00Z"}
    match = "serie-a::Football_Match::1d5cf6cccf184f30a80b069317f4608e"
    rows = L.trim_matches({"matches": [{"matchId": bad, **clubs}, {"matchId": match, **clubs}]})
    assert [row["id"] for row in rows] == [match]

    season = {"tags": [{"title": "2026/2027", "extraData": {"isCurrent": True, "seasonId": bad}}]}
    assert L.current_season(season) is None


def test_an_id_kept_on_file_before_ids_were_checked_asks_and_writes_nothing(site):
    """The fixture list on file is read back at every goal: a row with an id
    that climbs out of the folder is no match, whenever it was written."""
    L.SOURCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    row = {"id": "serie-a::Football_Match::../../../outside", "date": DAY, "home": "Fiorentina",
           "home_short": "Fiorentina", "away": "Cagliari", "away_short": "Cagliari"}  # fmt: skip
    L.SOURCE_FILE.write_text(
        json.dumps({
            "season": {"id": "serie-a::Football_Season::abc", "asked_at": L._now().isoformat()},
            "matches": {"season": "serie-a::Football_Season::abc", "asked_at": L._now().isoformat(), "rows": [row]},
        })
    )  # fmt: skip
    assert _photo() is None
    assert site.asked == [] and not L.LINEUP_DIR.exists()
    assert (
        L._picture({}, {"id": "../../outside", "images": {"celeb": "playerImages/x_celeb.webp"}}, L._Budget(3)) is None
    )
    assert site.asked == [] and not L.IMAGE_DIR.exists()


def test_a_scorer_nobody_can_place_gets_no_picture_and_no_download(site):
    assert _photo(name="Moise Kean") is None  # 32 is another man's shirt
    assert _photo(side="neither") is None
    assert _photo(home="Fiorentina", away="Cagliari", day="2026-10-01") is None  # no such fixture that day
    assert site.count("playerImages/") == 0


def test_the_fixture_list_is_not_asked_again_inside_a_day_for_a_match_it_does_not_hold(site):
    assert _photo(home="Como", away="Parma") is None
    assert _photo(home="Como", away="Parma") is None
    assert site.count("/matches") == 1


def test_a_download_larger_than_any_picture_is_dropped(monkeypatch):
    """``_get`` reads the body in pieces and stops past the limit: a body
    larger than anything this source serves is no answer, and is not read."""

    class _Resp:
        status_code = 200
        pieces = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def iter_content(self, chunk_size=1):
            while True:
                type(self).pieces += 1
                yield b"x" * 60

    seen = {}

    def fake_get(url, **kwargs):
        seen.update(kwargs, url=url)
        return _Resp()

    monkeypatch.setattr(L.requests, "get", fake_get)
    assert L._get("https://media-sdp.legaseriea.it/x.webp", L._Budget(3.0), limit=100) == (0, b"")
    assert _Resp.pieces == 2  # 60 bytes, 120: past the limit, and the endless body is left there
    assert seen["stream"] is True and 0 < seen["timeout"] <= 3.0
    assert "python" not in seen["headers"]["User-Agent"].lower()
    # and with no time left nothing is asked at all
    seen.clear()
    assert L._get("https://media-sdp.legaseriea.it/x.webp", L._Budget(0.0), limit=100) == (0, b"")
    assert seen == {}


def test_a_download_that_drips_is_dropped_when_the_cards_time_is_up():
    """The request's timeout is for each read of the socket; the budget is the
    card's. A body that comes a little at a time is left when it runs out."""
    left = iter([2.0, 1.0, 0.0, -1.0])

    class _Resp:
        read = 0

        def iter_content(self, chunk_size=1):
            for _ in range(50):
                type(self).read += 1
                yield b"x" * 10

    assert L.read_within(_Resp(), 10_000, lambda: next(left)) is None
    assert _Resp.read == 3

    class _Whole:
        def iter_content(self, chunk_size=1):
            yield from (b"RIFF", b"....", b"WEBP")

    assert L.read_within(_Whole(), 12, lambda: 1.0) == b"RIFF....WEBP"  # at the limit is inside it
    assert L.read_within(_Whole(), 11, lambda: 1.0) is None
