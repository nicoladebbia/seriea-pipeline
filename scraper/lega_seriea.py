"""Lega Serie A's own player pictures, for the live goal card.

The league's site serves a transparent cut-out of every squad player in his
club's shirt (a celebration pose, and two plainer ones). The goal card shows
the scorer's. Nothing else is read from this source, and no number on any page.

A light client, on purpose (the site's terms discourage automated collection):

* the season is read from the league's own competition page, never typed;
* the fixture list is asked for at most once a day, and only when a match's
  line-up is wanted and not on file;
* the line-up of a match (where each player's picture address is) is asked for
  once: a sheet with players on both sides is kept and never asked for again,
  one that came back empty is tried again ``EMPTY_LINEUP_TRIES`` times at most;
* a player's picture is downloaded once and kept (``player_images/``); a man
  with no picture is written down and not asked for again for
  ``MISSING_RETRY_DAYS``;
* a refusal (401 / 403 / 429) parks the whole source for ``PARK_HOURS`` and
  every attempt leaves its outcome in ``source.json``;
* ``GOAL_CARD_PLAYER_PHOTOS=off`` turns the source off.

A card is never held back for a picture: every call takes a budget in seconds
and answers None when it runs out (a download is read in pieces and dropped
when the time is up: a request's timeout bounds each read of the socket, not
the whole of it). The scorer is joined by club side and shirt number,
confirmed by a word of his name; two men who fit are nobody.

Everything the site answers is data: an id goes into a file name and an
address only when it is made of letters, digits, "-" and "_" (``_safe_id``),
and a picture's address only when it is a path under ``playerImages/``.

Verified 2026-12-14 (no key): the competition page, the season's matches, four
line-ups and their pictures (1024 x 1024 WebP with alpha).
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

from config.settings import DATA_DIR, atomic_write_json, env_value, unique_tmp_path
from config.team_names import normalize_team

log = logging.getLogger(__name__)

SWITCH_ENV = "GOAL_CARD_PLAYER_PHOTOS"

LEGA_DIR = DATA_DIR / "external" / "lega"
SOURCE_FILE = LEGA_DIR / "source.json"
LINEUP_DIR = LEGA_DIR / "lineups"
IMAGE_DIR = LEGA_DIR / "player_images"
IMAGE_INDEX = LEGA_DIR / "player_images.json"

COMPETITION_URL = "https://dapi.legaseriea.it/v2/content/it-it/competitions/serie-a"
API_BASE = "https://api-sdp.legaseriea.it/v1/serie-a/football"
MEDIA_BASE = "https://media-sdp.legaseriea.it"
USER_AGENT = "Mozilla/5.0"

# the celebration pose first, then the plainer ones
VARIANTS = ("celeb", "middle", "left")

PARK_HOURS = 6
RETRY_MIN = 10
SEASON_MAX_AGE_DAYS = 7
MATCHES_MAX_AGE_H = 24
EMPTY_LINEUP_TRIES = 3
EMPTY_LINEUP_RETRY_MIN = 20
MISSING_RETRY_DAYS = 30
MAX_IMAGE_BYTES = 4_000_000
MAX_JSON_BYTES = 8_000_000
ATTEMPTS_KEPT = 20
_REFUSALS = (401, 403, 429)
_ID_PART = re.compile(r"[A-Za-z0-9_-]+")


def _safe_id(value: Any) -> str:
    """An id of the league's ("serie-a::Football_Match::<hex>") when every
    part of it is letters, digits, "-" and "_"; else "". An id goes into a
    file name and into the address of the next request: one that holds a
    slash or dots is not an id."""
    text = str(value or "")
    return text if text and all(_ID_PART.fullmatch(part) for part in text.split("::")) else ""


class _Budget:
    """Seconds left for this call; a request is given what is left, no more."""

    def __init__(self, seconds: float) -> None:
        self._until = time.monotonic() + max(0.0, seconds)

    def left(self) -> float:
        return self._until - time.monotonic()

    def spent(self) -> bool:
        return self.left() < 0.25


def enabled() -> bool:
    """False when ``GOAL_CARD_PLAYER_PHOTOS`` says off."""
    return (env_value(SWITCH_ENV) or "").strip().lower() not in ("off", "0", "false", "no")


def _now() -> datetime:
    return datetime.now(UTC)


def _read_json(path: Path) -> dict[str, Any]:
    """The file's dict, or {} when it is not there. A file that is there and
    cannot be read is said once in the log and read as empty: everything in
    these files can be asked for again."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("%s cannot be read (%s): starting it again", path.name, exc)
        return {}
    return data if isinstance(data, dict) else {}


def _note_attempt(source: dict[str, Any], what: str, outcome: str) -> None:
    attempts = list(source.get("attempts") or [])
    attempts.append({"at": _now().isoformat(), "what": what, "outcome": outcome})
    source["attempts"] = attempts[-ATTEMPTS_KEPT:]


def parked(source: dict[str, Any] | None = None) -> str:
    """Why the source is not asked right now ("" when it may be)."""
    source = _read_json(SOURCE_FILE) if source is None else source
    until = str(source.get("parked_until") or "")
    try:
        if until and datetime.fromisoformat(until) > _now():
            return str(source.get("parked_reason") or "parked")
    except ValueError:
        return ""
    return ""


def read_within(resp: Any, limit: int, left: Callable[[], float]) -> bytes | None:
    """The body of a streamed answer, read in pieces; None when it is larger
    than ``limit`` or the time is up (``left()``, seconds). The timeout of a
    request bounds each read of the socket: a body that drips can run for
    minutes inside it."""
    pieces: list[bytes] = []
    size = 0
    for piece in resp.iter_content(chunk_size=65536):
        size += len(piece)
        if size > limit or left() <= 0:
            return None
        pieces.append(piece)
    return b"".join(pieces)


def _get(url: str, budget: _Budget, limit: int) -> tuple[int, bytes]:
    """(HTTP status, body). Status 0 = no answer inside the budget, or an
    answer larger than anything this source serves (read up to ``limit`` and
    dropped: the body is never taken whole first)."""
    if budget.spent():
        return 0, b""
    try:
        with requests.get(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
            timeout=max(0.5, budget.left()),
            stream=True,
        ) as resp:
            if resp.status_code != 200:
                return int(resp.status_code), b""
            body = read_within(resp, limit, budget.left)
    except (requests.RequestException, OSError) as exc:
        log.info("Lega Serie A did not answer for %s: %s", url.rsplit("/", 1)[-1], type(exc).__name__)
        return 0, b""
    return (200, body) if body is not None else (0, b"")


def _ask(source: dict[str, Any], what: str, url: str, budget: _Budget, limit: int) -> bytes | None:
    """One request, with its outcome written into ``source`` (the caller saves
    it). A refusal parks the source; any other failure waits ``RETRY_MIN``.
    A parked source is not asked: what is on disk is still read by the callers."""
    if parked(source):
        return None
    status, body = _get(url, budget, limit)
    if status == 200 and body:
        _note_attempt(source, what, "ok")
        return body
    if status in _REFUSALS:
        source["parked_until"] = (_now() + timedelta(hours=PARK_HOURS)).isoformat()
        source["parked_reason"] = f"refused ({status}) on {what}"
        log.warning("Lega Serie A refused %s (%d): not asked again for %dh", what, status, PARK_HOURS)
    elif status == 0 and budget.spent():
        # our own few seconds ran out: that says nothing about the source
        _note_attempt(source, what, "not inside the budget")
        return None
    elif status != 404:
        source["parked_until"] = (_now() + timedelta(minutes=RETRY_MIN)).isoformat()
        source["parked_reason"] = f"no answer ({status}) on {what}"
    _note_attempt(source, what, f"http {status}" if status else "no answer")
    return None


def _json(body: bytes | None) -> dict[str, Any]:
    if not body:
        return {}
    try:
        data = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _age_hours(stamp: str) -> float:
    try:
        return (_now() - datetime.fromisoformat(stamp)).total_seconds() / 3600
    except (TypeError, ValueError):
        return float("inf")


def current_season(page: dict[str, Any]) -> dict[str, str] | None:
    """{"id", "title"} of the season the competition page marks as current."""
    for tag in page.get("tags") or []:
        extra = tag.get("extraData") or {}
        if extra.get("isCurrent") and _safe_id(extra.get("seasonId")):
            return {"id": str(extra["seasonId"]), "title": str(tag.get("title") or "")}
    return None


def _season(source: dict[str, Any], budget: _Budget) -> str:
    season = source.get("season") or {}
    if season.get("id") and _age_hours(season.get("asked_at", "")) < SEASON_MAX_AGE_DAYS * 24:
        return str(season["id"])
    found = current_season(_json(_ask(source, "season", COMPETITION_URL, budget, MAX_JSON_BYTES)))
    if found:
        if found["id"] != season.get("id"):
            source.pop("matches", None)  # another season's fixtures
        source["season"] = {**found, "asked_at": _now().isoformat()}
        return found["id"]
    return str(season.get("id") or "")  # an old answer is better than none


def trim_matches(payload: dict[str, Any]) -> list[dict[str, str]]:
    """The season's fixtures as the join needs them: id, day and the two clubs."""
    rows = []
    for match in payload.get("matches") or []:
        home, away = match.get("home") or {}, match.get("away") or {}
        if not _safe_id(match.get("matchId")) or not home.get("shortName") or not away.get("shortName"):
            continue
        rows.append(
            {
                "id": str(match["matchId"]),
                "date": str(match.get("matchDateUtc") or "")[:10],
                "home": normalize_team(str(home.get("officialName") or home["shortName"])),
                "home_short": normalize_team(str(home["shortName"])),
                "away": normalize_team(str(away.get("officialName") or away["shortName"])),
                "away_short": normalize_team(str(away["shortName"])),
            }
        )
    return rows


def find_match(rows: list[dict[str, str]], home: str, away: str, day: str) -> str:
    """The league's id of a fixture: the two clubs, and its day within one of
    ``day`` (a kickoff at 20:45 in Rome is the same day in UTC, one at 00:30
    is not). "" when it is not listed or listed twice."""
    want_home, want_away = normalize_team(home), normalize_team(away)
    try:
        when = datetime.fromisoformat(day[:10]).date()
    except ValueError:
        return ""
    hits = []
    for row in rows:
        if want_home not in (row["home"], row["home_short"]) or want_away not in (row["away"], row["away_short"]):
            continue
        try:
            listed = datetime.fromisoformat(row["date"]).date()
        except ValueError:
            continue
        if abs((listed - when).days) <= 1:
            hits.append(row["id"])
    return hits[0] if len(hits) == 1 else ""


def _match_id(source: dict[str, Any], home: str, away: str, day: str, budget: _Budget) -> str:
    listed = source.get("matches") or {}
    found = find_match(listed.get("rows") or [], home, away, day)
    if found or _age_hours(listed.get("asked_at", "")) < MATCHES_MAX_AGE_H:
        return found
    season = _season(source, budget)
    if not season:
        return ""
    body = _ask(source, "matches", f"{API_BASE}/seasons/{season}/matches", budget, MAX_JSON_BYTES)
    if body is None:
        return ""
    rows = trim_matches(_json(body))
    source["matches"] = {"season": season, "asked_at": _now().isoformat(), "rows": rows}
    return find_match(rows, home, away, day)


def trim_lineup(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """{"home": [...], "away": [...]}: each listed player (starting or on the
    bench) with his shirt number, his names and his picture addresses."""
    out: dict[str, list[dict[str, Any]]] = {"home": [], "away": []}
    for side in out:
        team = payload.get(side) or {}
        for player in list(team.get("fielded") or []) + list(team.get("benched") or []):
            if not _safe_id(player.get("playerId")):
                continue
            imagery = player.get("imagery") or {}
            out[side].append(
                {
                    "id": str(player["playerId"]).rsplit("::", 1)[-1],
                    "shirt": str(player.get("bibNumber") or ""),
                    "names": [
                        str(player.get(key) or "")
                        for key in ("shortName", "displayName", "mediaFirstName", "mediaLastName", "shirtName")
                        if player.get(key)
                    ],
                    "images": {
                        variant: str(imagery.get(f"playerImage_home_{variant}") or "")
                        for variant in VARIANTS
                        if imagery.get(f"playerImage_home_{variant}")
                    },
                }
            )
    return out


def _lineup_path(match_id: str) -> Path:
    return LINEUP_DIR / f"{match_id.rsplit('::', 1)[-1]}.json"


def _lineup(source: dict[str, Any], match_id: str, budget: _Budget) -> dict[str, list[dict[str, Any]]]:
    if not _safe_id(match_id):  # a row kept on file before ids were checked
        return {"home": [], "away": []}
    path = _lineup_path(match_id)
    kept = _read_json(path)
    if kept.get("home") and kept.get("away"):
        return {"home": kept["home"], "away": kept["away"]}
    tries = int(kept.get("tries") or 0)
    if tries >= EMPTY_LINEUP_TRIES or _age_hours(kept.get("asked_at", "")) * 60 < EMPTY_LINEUP_RETRY_MIN:
        return {"home": [], "away": []}
    season = _safe_id((source.get("matches") or {}).get("season") or (source.get("season") or {}).get("id"))
    if not season:
        return {"home": [], "away": []}
    # under the season, like the fixture list: without it the answer is a 404
    url = f"{API_BASE}/seasons/{season}/matches/{match_id}/lineups"
    body = _ask(source, "lineups", url, budget, MAX_JSON_BYTES)
    if body is None and (parked(source) or budget.spent()):
        return {"home": [], "away": []}  # not an answer: this try does not count
    sheet = trim_lineup(_json(body))
    atomic_write_json(path, {"match": match_id, "asked_at": _now().isoformat(), "tries": tries + 1, **sheet})
    return sheet


def _fold(text: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", text or "") if not unicodedata.combining(c))
    for odd, simple in (("ø", "o"), ("ı", "i"), ("ł", "l"), ("đ", "d"), ("ß", "ss"), ("æ", "ae")):
        plain = plain.replace(odd, simple).replace(odd.upper(), simple)
    return plain.lower()


def _words(text: str) -> set[str]:
    cleaned = "".join(c if c.isalnum() else " " for c in _fold(text))
    return {word for word in cleaned.split() if len(word) >= 3}


def join_player(players: list[dict[str, Any]], shirt: str, name: str) -> dict[str, Any] | None:
    """The one listed player who is the scorer, or None.

    With a shirt number: the one man who wears it, when a word of the scorer's
    name is in his. Without one (or when nobody wears it): the one man whose
    names hold every word of the scorer's. Two men who fit are nobody: a card
    with no picture is right, a card with another man's is not."""
    wanted = _words(name)
    if not wanted:
        return None

    def names_of(player: dict[str, Any]) -> set[str]:
        return set().union(*(_words(n) for n in player.get("names") or [])) if player.get("names") else set()

    if shirt:
        wearing = [p for p in players if p.get("shirt") == str(shirt)]
        if len(wearing) == 1:
            return wearing[0] if wanted & names_of(wearing[0]) else None
        if len(wearing) > 1:
            return None
    fits = [p for p in players if wanted <= names_of(p)]
    return fits[0] if len(fits) == 1 else None


def _picture(source: dict[str, Any], player: dict[str, Any], budget: _Budget) -> bytes | None:
    if not _ID_PART.fullmatch(str(player.get("id") or "")):  # it names the file
        return None
    index = _read_json(IMAGE_INDEX)
    players = index.setdefault("players", {})
    kept = players.get(player["id"]) or {}
    if kept.get("file"):
        path = IMAGE_DIR / str(kept["file"])
        if path.exists():
            return path.read_bytes()
    if kept.get("missing") and _age_hours(kept.get("asked_at", "")) < MISSING_RETRY_DAYS * 24:
        return None  # the league adds a picture for a man signed in January: asked again in a month
    saw_all = True
    for variant in VARIANTS:
        address = (player.get("images") or {}).get(variant) or ""
        # an address from the feed is data: a relative path under the media host, nothing else
        if not address or "://" in address or ".." in address or not address.startswith("playerImages/"):
            continue
        body = _ask(source, f"picture {variant}", f"{MEDIA_BASE}/{address}", budget, MAX_IMAGE_BYTES)
        if body is None:
            if parked(source) or budget.spent():
                saw_all = False
                break
            continue  # this pose is not there: the next one
        name = f"{player['id']}_{variant}.webp"
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = unique_tmp_path(IMAGE_DIR / name)
        tmp.write_bytes(body)
        tmp.replace(IMAGE_DIR / name)
        players[player["id"]] = {
            "file": name,
            "variant": variant,
            "names": (player.get("names") or [])[:1],
            "fetched_at": _now().isoformat(),
            "bytes": len(body),
        }
        atomic_write_json(IMAGE_INDEX, index)
        return body
    if saw_all:
        players[player["id"]] = {
            "missing": True,
            "names": (player.get("names") or [])[:1],
            "asked_at": _now().isoformat(),
        }
        atomic_write_json(IMAGE_INDEX, index)
    return None


def _sheet_for(
    home: str, away: str, day: str, budget: _Budget, source: dict[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    match_id = _match_id(source, home, away, day, budget)
    if not match_id:
        return {"home": [], "away": []}
    return _lineup(source, match_id, budget)


def _with_source(work: Any) -> Any:
    """Run ``work(source)`` and write the source file back whatever it did: an
    attempt that failed is on file before anything else can."""
    source = _read_json(SOURCE_FILE)
    before = json.dumps(source, sort_keys=True)
    try:
        return work(source)
    finally:
        if json.dumps(source, sort_keys=True) != before:
            atomic_write_json(SOURCE_FILE, source)


def prewarm(home: str, away: str, day: str, budget_s: float = 6.0) -> bool:
    """Have a fixture's line-up on file before anybody scores, so the goal
    card's own budget goes to the picture. True when the sheet is on file."""
    if not enabled():
        return False

    def work(source: dict[str, Any]) -> bool:
        sheet = _sheet_for(home, away, day, _Budget(budget_s), source)
        return bool(sheet["home"] and sheet["away"])

    return bool(_with_source(work))


def player_photo(
    home: str, away: str, day: str, side: str, shirt: str, name: str, budget_s: float = 3.0
) -> bytes | None:
    """The scorer's cut-out (WebP bytes), or None: the source is off or parked,
    the fixture or the man is not found for certain, he has no picture, or the
    budget ran out. ``side`` is "home" / "away": the club he plays for."""
    if not enabled() or side not in ("home", "away"):
        return None

    def work(source: dict[str, Any]) -> bytes | None:
        budget = _Budget(budget_s)
        sheet = _sheet_for(home, away, day, budget, source)
        player = join_player(sheet.get(side) or [], shirt, name)
        if player is None:
            return None
        return _picture(source, player, budget)

    return _with_source(work)
