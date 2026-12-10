"""La Gazzetta dello Sport's probable line-ups: the page as it stood, dated.

``https://www.gazzetta.it/Calcio/prob_form/`` lists, for every match of the
round to come, the eleven the paper expects for each side with shirt numbers,
the bench, the open choices ("ballottaggio": two names and a percentage), who
is banned ("squalificati"), who is unavailable ("indisponibili") and who is one
caution from a ban ("diffidati"). It is rewritten through the week as the
training-ground news comes in.

Two sources of the same page, kept as the same files:

* the live page (``fetch_live``), a few times a day;
* the Internet Archive's captures of it (``backfill``): about 2,500 since 2020,
  each with the second it was taken. That is what makes the page MEASURABLE: a
  capture taken before a kickoff is what the paper said before that match, and
  the match record says who started.

This module only downloads and parses. Raw page in, gzip file out, then one
table (``build_table``): a row per man the page names for a match, with the
capture's time. Nothing here knows a player id: the join to the match record
is ``scripts/data/press_lineups.py``.

Layout under ``data/external/gazzetta/``::

    wayback_index.json            the archive's list of captures (timestamp, digest)
    snapshots/{yyyymmddHHMMSS}.html.gz   one per capture, named by the UTC second it was taken
    probabili.parquet             one row per (capture, match, club, man)

Etiquette: one request at a time with a fixed pause. The archive's "too many
requests" (429) is waited out for as long as it asks, never less than five
minutes, and the pace is slower afterwards; a capture is asked for twice at
most, and five captures in a row that could not be had end the run. A 403 ends
it at once, on the live page and on the archive. Everything is resumable: a
capture on disk is never asked for again.

Usage::

    python -m scraper.gazzetta_probabili --live       # fetch the page now, rebuild the table
    python -m scraper.gazzetta_probabili --backfill   # the archive's captures not on disk yet
    python -m scraper.gazzetta_probabili --build      # parse every capture on disk again
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html as html_lib
import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests

from config.settings import DATA_DIR, atomic_write_json, unique_tmp_path

log = logging.getLogger(__name__)

URL = "https://www.gazzetta.it/Calcio/prob_form/"
ARCHIVE_DIR = DATA_DIR / "external" / "gazzetta"
SNAPSHOT_DIR = ARCHIVE_DIR / "snapshots"
INDEX_PATH = ARCHIVE_DIR / "wayback_index.json"
TABLE_PATH = ARCHIVE_DIR / "probabili.parquet"
LIVE_STATE_PATH = ARCHIVE_DIR / "live_state.json"

CDX_URL = "http://web.archive.org/cdx/search/cdx"
WAYBACK_URL = "http://web.archive.org/web/{timestamp}id_/{original}"
FIRST_CAPTURE = "2020"
REQUEST_INTERVAL_S = 30.0  # the floor; the archive answers 429 well below its published fifteen a minute
TIMEOUT_S = 60
REFUSED_PAUSE_S = 300.0  # after a refusal the archive is left alone this long (or as long as it asks)
MAX_FAILURES_IN_A_ROW = 5
LIVE_MIN_GAP_H = 2.0  # the live page is not asked for again inside this
LIVE_EVE_GAP_H = 1.0  # ... or inside this while a fixture on it kicks off within its eve (the caller says so)
# A page that says what the newest capture says is kept again once that capture is this old: a capture's
# distance from the kickoff is when the page was READ, and the predictor serves (and later trains) a fixture
# at that distance. With no capture of it, a page unchanged since Thursday was a Thursday reading on Saturday.
KEEP_UNCHANGED_H = 6.0


class GazzettaRefused(RuntimeError):
    """The server refused the request; the run stops."""


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------


def snapshot_path(timestamp: str, root: Path | None = None) -> Path:
    return (root or SNAPSHOT_DIR) / f"{timestamp}.html.gz"


def captured_at(path: Path) -> datetime | None:
    """The UTC second a capture was taken: its file name."""
    try:
        return datetime.strptime(path.name.split(".")[0], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None


def read_snapshot(path: Path) -> str:
    with gzip.open(path, "rb") as fh:
        raw = fh.read()
    if raw[:2] == b"\x1f\x8b":  # the archive handed the page back still compressed
        raw = gzip.decompress(raw)
    return raw.decode("utf-8", "replace")


def write_snapshot(path: Path, page: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(path)
    try:
        with gzip.open(tmp, "wb") as fh:
            fh.write(page)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def snapshots(root: Path | None = None) -> list[Path]:
    base = root or SNAPSHOT_DIR
    return sorted(p for p in base.glob("*.html.gz") if captured_at(p) is not None) if base.exists() else []


# ---------------------------------------------------------------------------
# the live page
# ---------------------------------------------------------------------------


def _is_the_page(page: str) -> bool:
    """Does the body hold line-ups at all (either layout)? A consent wall or an
    error page is not a capture."""
    return "lineup-team__name" in page or "team-player" in page


def _parses(page: str) -> list[dict[str, Any]]:
    """The matches the page parses into; [] also for a page the parser cannot read."""
    try:
        return parse(page)
    except Exception:  # noqa: BLE001 - whatever the markup did to the parser, the page said nothing we can use
        return []


def live_state(root: Path | None = None) -> dict[str, Any]:
    """When the live page was last asked and what came of it (``asked_at``,
    ``outcome``: new / unchanged / refused / unreachable / no_lineups /
    unparsed); {} when it never was. ``answered_at`` is when it last gave
    line-ups the parser could read. The newest capture's own date says when the
    page last CHANGED, which in an international break is days ago with nothing
    wrong."""
    path = LIVE_STATE_PATH if root is None else root.parent / LIVE_STATE_PATH.name
    try:
        state = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def _asked(root: Path | None, now: datetime, outcome: str) -> None:
    path = LIVE_STATE_PATH if root is None else root.parent / LIVE_STATE_PATH.name
    path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {"asked_at": now.isoformat(), "outcome": outcome}
    if outcome in ("new", "unchanged"):
        state["answered_at"] = now.isoformat()
    else:
        state["answered_at"] = live_state(root).get("answered_at")
    atomic_write_json(path, state, indent=None)


def fetch_live(
    root: Path | None = None,
    *,
    now: datetime | None = None,
    session: Any = None,
    min_gap_h: float = LIVE_MIN_GAP_H,
    keep_unchanged_h: float = KEEP_UNCHANGED_H,
) -> Path | None:
    """Fetch the page as it stands and keep it, unless it was asked less than
    ``min_gap_h`` ago, or it says what the newest capture says and that capture
    is younger than ``keep_unchanged_h``. Returns the file written, or None;
    ``live_state`` keeps what happened (``unchanged`` also for a page kept
    again: the outcome is what the page said, the file is when it was read)."""
    now = now or datetime.now(UTC)
    last = live_state(root).get("asked_at")
    if last:
        try:
            if (now - datetime.fromisoformat(last)).total_seconds() < min_gap_h * 3600:
                return None
        except (ValueError, TypeError):
            pass
    try:
        resp = (session or requests).get(URL, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        log.warning("gazzetta: the live page could not be fetched (%s)", exc)
        _asked(root, now, "unreachable")
        return None
    if resp.status_code in (403, 429):
        _asked(root, now, "refused")
        raise GazzettaRefused(f"HTTP {resp.status_code} on the live page")
    if resp.status_code != 200 or not _is_the_page(resp.text):
        # Between two rounds the page is up with no line-ups in it (from the round's last kickoff until the
        # next round's elevens are written): a normal week, said at INFO. The page is read from the match
        # clock, so a WARNING here was one every two hours of every gap. A page that stays empty is the
        # health check's to name, by the age of its last answer (check_lineup_predictions).
        level = logging.INFO if resp.status_code == 200 else logging.WARNING
        log.log(level, "gazzetta: the live page answered %s with no line-ups in it", resp.status_code)
        _asked(root, now, "no_lineups")
        return None
    held = snapshots(root)
    if not _parses(resp.text):
        # the page's own markers and nothing the parser can read: the layout moved. It did not ANSWER
        # (the health check ages the page by its last answer), and one specimen is kept for whoever
        # mends the parser, not one every two hours.
        log.warning("gazzetta: the live page holds line-ups the parser cannot read (has the layout changed?)")
        if not held or _parses(read_snapshot(held[-1])):
            write_snapshot(snapshot_path(now.strftime("%Y%m%d%H%M%S"), root), resp.content)
        _asked(root, now, "unparsed")
        return None
    target = snapshot_path(now.strftime("%Y%m%d%H%M%S"), root)
    if held and _content_key(read_snapshot(held[-1])) == _content_key(resp.text):
        _asked(root, now, "unchanged")
        newest = captured_at(held[-1])
        if newest is not None and (now - newest).total_seconds() < keep_unchanged_h * 3600:
            return None  # nothing was rewritten since a capture young enough to stand for this reading
        write_snapshot(target, resp.content)
        return target
    write_snapshot(target, resp.content)
    _asked(root, now, "new")
    return target


def _content_key(page: str) -> str:
    """A digest of what the page SAYS (every match it parses into), so that an
    advert or a timestamp in the markup does not make a new capture."""
    try:
        said = parse(page)
    except Exception:  # noqa: BLE001 - a page that cannot be parsed is compared as bytes
        said = None
    body = json.dumps(said, sort_keys=True, default=str) if said else page
    return hashlib.sha1(body.encode("utf-8", "replace")).hexdigest()


# ---------------------------------------------------------------------------
# the Internet Archive's captures
# ---------------------------------------------------------------------------


def _page_path(original: str) -> str:
    return re.sub(r"^https?://(www\.)?gazzetta\.it(:\d+)?", "", original).split("?")[0].rstrip("/").lower()


def wayback_index(*, session: Any = None, first: str = FIRST_CAPTURE) -> list[dict[str, str]]:
    """Every capture of the page the archive lists (any query string: the page
    is the same with ``?match=3``), oldest first, one per distinct content."""
    resp = (session or requests).get(
        CDX_URL,
        params={
            "url": "gazzetta.it/Calcio/prob_form*",
            "output": "json",
            "fl": "timestamp,original,digest",
            "filter": "statuscode:200",
            "from": first,
        },
        timeout=300,
    )
    resp.raise_for_status()
    rows = resp.json()[1:]
    seen: set[str] = set()
    out = []
    for timestamp, original, digest in sorted(rows):
        if _page_path(original) != "/calcio/prob_form" or digest in seen:
            continue
        seen.add(digest)
        out.append({"timestamp": timestamp, "original": original, "digest": digest})
    return out


def backfill(
    root: Path | None = None,
    *,
    session: Any = None,
    interval_s: float = REQUEST_INTERVAL_S,
    kickoffs: list[datetime] | None = None,
) -> dict[str, int]:
    """Download the archive's captures that are not on disk. Resumable.

    ``kickoffs`` orders the work (``capture_order``): the last capture before
    each kickoff first, the rest after, so that a run cut short has the
    captures that say most."""
    session = session or requests.Session()
    try:
        index = wayback_index(session=session)
    except (requests.RequestException, ValueError) as exc:
        log.warning("gazzetta: the archive's index could not be read (%s)", exc)
        return {"listed": 0, "fetched": 0, "failed": 0, "error": 1}
    (root or SNAPSHOT_DIR).parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(INDEX_PATH if root is None else root.parent / "wayback_index.json", index, indent=0)
    stats = {"listed": len(index), "fetched": 0, "failed": 0, "not_the_page": 0, "refused": 0}
    pace = _Pace(interval_s)
    in_a_row = 0
    todo = [e for e in capture_order(index, kickoffs or []) if not snapshot_path(e["timestamp"], root).exists()]
    for n, entry in enumerate(todo, 1):
        try:
            page = _wayback_get(session, entry, pace)
        except GazzettaRefused as exc:
            log.error("gazzetta: %s, run stopped", exc)
            stats["refused"] = 1
            break
        if page is None:
            stats["failed"] += 1
            in_a_row += 1
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                log.error("gazzetta: %d captures in a row could not be fetched, run stopped", in_a_row)
                break
            continue
        in_a_row = 0
        text = (
            gzip.decompress(page).decode("utf-8", "replace")
            if page[:2] == b"\x1f\x8b"
            else page.decode("utf-8", "replace")
        )
        if not _is_the_page(text):
            stats["not_the_page"] += 1
            page = b""  # kept empty so that it is not asked for again
        write_snapshot(snapshot_path(entry["timestamp"], root), page)
        stats["fetched"] += 1
        if stats["fetched"] % 50 == 0:
            log.info(
                "gazzetta: %d captures fetched (%d of %d to do, one every %.0fs)",
                stats["fetched"],
                n,
                len(todo),
                pace.interval_s,
            )
    return stats


LEADS_H = (1.5, 24.0, 48.0, 72.0, 120.0)  # the capture nearest before each of these marks, per kickoff


ROUND_GAP_H = 60.0  # two kickoffs further apart than this are two rounds


def round_openers(kickoffs: list[datetime]) -> list[datetime]:
    """The first kickoff of every round: the page is one round's ten matches,
    so one capture taken before it names all twenty elevens."""
    out: list[datetime] = []
    last: datetime | None = None
    for kickoff in sorted(kickoffs):
        if last is None or (kickoff - last).total_seconds() > ROUND_GAP_H * 3600:
            out.append(kickoff)
        last = kickoff
    return out


def _season_start(when: datetime) -> int:
    return when.year if when.month >= 7 else when.year - 1


def capture_order(index: list[dict[str, str]], kickoffs: list[datetime]) -> list[dict[str, str]]:
    """The captures in the order they are worth having. A capture is wanted
    for a mark before a kickoff: the last one at least 90 minutes before a
    round's first kickoff (twenty elevens a capture), then the last one at
    least 90 minutes before each kickoff (the eve's page, what the model reads
    on the day it matters most), then the last one a day before, two, three,
    five. A season further back is worth one step less for each year, a later
    mark two: this season's rounds, last season's rounds, this season's eves
    and the rounds of two seasons ago, last season's eves and the rounds of
    three seasons ago, and so on. The archive answers a few captures an hour,
    so a run that went through every round since 2020 before any eve had the
    newest season's eves days away. Everything else last; newest first inside
    each step."""
    import bisect

    stamps = sorted(e["timestamp"] for e in index)
    chosen: dict[str, int] = {}
    newest = max((_season_start(k) for k in kickoffs), default=0)

    def choose(kickoff: datetime, lead_h: float, rank: int) -> None:
        mark = datetime.fromtimestamp(kickoff.timestamp() - lead_h * 3600, UTC).strftime("%Y%m%d%H%M%S")
        at = bisect.bisect_right(stamps, mark) - 1
        if at < 0:
            return
        # a capture from before the round's page was written says nothing about this match
        taken = datetime.strptime(stamps[at], "%Y%m%d%H%M%S").replace(tzinfo=UTC)
        if (kickoff - taken).total_seconds() > (lead_h + 96) * 3600:
            return
        step = 2 * rank + (newest - _season_start(kickoff))
        chosen[stamps[at]] = min(chosen.get(stamps[at], step), step)

    for opener in round_openers(kickoffs):
        choose(opener, LEADS_H[0], 0)
    for rank, lead_h in enumerate(LEADS_H, start=1):
        for kickoff in kickoffs:
            choose(kickoff, lead_h, rank)
    last = max(chosen.values(), default=0) + 1
    return sorted(index, key=lambda e: (chosen.get(e["timestamp"], last), -int(e["timestamp"])))


class _Pace:
    """The pause between two requests: longer after a refusal, shorter again
    after a run of answers. The archive's limit is not published and moves."""

    def __init__(self, interval_s: float) -> None:
        self.interval_s = interval_s
        self.floor_s = interval_s
        self.answers = 0

    def refused(self) -> None:
        self.interval_s = min(self.interval_s * 1.5, 120.0)
        self.answers = 0

    def answered(self) -> None:
        self.answers += 1
        if self.answers >= 15:
            self.interval_s = max(self.interval_s * 0.85, self.floor_s)
            self.answers = 0


def _wait_after_refusal(resp: Any, now: datetime | None = None) -> float:
    """How long the archive asks to be left alone: its own ``Retry-After``
    when it sends one (a number of seconds, or the time to come back at), else
    ``REFUSED_PAUSE_S``; never less than that."""
    asked = str(getattr(resp, "headers", {}).get("Retry-After") or "").strip()
    if asked.isdigit():
        return max(float(asked), REFUSED_PAUSE_S)
    try:
        until = parsedate_to_datetime(asked) if asked else None
    except (TypeError, ValueError):
        until = None
    if until is None:
        return REFUSED_PAUSE_S
    if until.tzinfo is None:
        until = until.replace(tzinfo=UTC)
    return max((until - (now or datetime.now(UTC))).total_seconds(), REFUSED_PAUSE_S)


def _wayback_get(session: Any, entry: dict[str, str], pace: _Pace) -> bytes | None:
    """One capture's bytes; b"" when the archive has no such capture, None when
    it would not serve it (asked twice, a long pause after the refusal). A 403
    is not a pace to keep to: it raises, and the run ends."""
    url = WAYBACK_URL.format(timestamp=entry["timestamp"], original=entry["original"])
    for _attempt in range(2):
        time.sleep(pace.interval_s)
        try:
            resp = session.get(url, timeout=TIMEOUT_S)
        except requests.RequestException as exc:
            log.warning("gazzetta: capture %s: %s", entry["timestamp"], str(exc)[:100])
            pace.refused()
            time.sleep(REFUSED_PAUSE_S)
            continue
        if resp.status_code == 200:
            pace.answered()
            return bytes(resp.content)
        if resp.status_code == 404:
            return b""
        if resp.status_code == 403:
            raise GazzettaRefused(f"HTTP 403 from the archive on capture {entry['timestamp']}")
        pace.refused()
        wait = _wait_after_refusal(resp)
        log.warning(
            "gazzetta: capture %s: HTTP %s (waiting %.0fs, then one every %.0fs)",
            entry["timestamp"],
            resp.status_code,
            wait,
            pace.interval_s,
        )
        time.sleep(wait)
    return None


def record_kickoffs() -> list[datetime]:
    """Every kickoff in the match record and the calendar, for ``capture_order``."""
    import pandas as pd

    path = DATA_DIR / "external" / "espn" / "matches.parquet"
    if not path.exists():
        return []
    stamps = pd.read_parquet(path, columns=["kickoff_utc"])["kickoff_utc"].dropna().drop_duplicates()
    return [t.to_pydatetime() for t in stamps if t.year >= int(FIRST_CAPTURE)]


# ---------------------------------------------------------------------------
# the page as rows
# ---------------------------------------------------------------------------

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
_NOISE = re.compile(r"<script.*?</script>|<style.*?</style>|<svg.*?</svg>|<!--.*?-->", re.S)
_NOBODY = {"", "-", "nessuno", "nessuna", "nessun", "n.d.", "nd"}

# the two layouts the page has had (the second from the 2025-26 season on)
_OLD_MATCH = re.compile(r'<div[^>]*class="match\s+fxc-wrap"')
_NEW_MATCH = re.compile(r'<div[^>]*class="bck-box-match-details"')
_LABELS = {
    "panchina": "bench",
    "ballottaggio": "ballots",
    "ballottaggi": "ballots",
    "squalificati": "banned",
    "indisponibili": "out",
    "diffidati": "warned",
    "altri": "others",
}
_NOTE = re.compile(r"<p[^>]*>\s*<strong>\s*([A-Za-zàèéìòù ]+?)\s*:?\s*</strong>(.*?)</p>", re.S)
_NUMBERED = re.compile(r"(\d{1,2})\s+([^,;]+)")
_PCTS = re.compile(r"(\d{1,3})\s*%?(?:\s*-\s*(\d{1,3})\s*%?)(?:\s*-\s*(\d{1,3})\s*%?)?\s*%?")


def _text(fragment: str) -> str:
    flat = html_lib.unescape(_TAG.sub(" ", fragment))
    return _SPACE.sub(" ", flat.replace(" ", " ").replace(" ", " ").replace("\xa0", " ")).strip()


def _clean_name(name: str) -> str:
    return _SPACE.sub(" ", name).strip(" .,;:-")


def _names(text: str) -> list[dict[str, str]]:
    """ "Aebischer (1), Soumaoro (20 giorni)" -> [{"name", "note"}]; "nessuno" -> []."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for piece in re.split(r",(?![^()]*\))", text):
        m = re.match(r"\s*([^()]*?)\s*(?:\(([^)]*)\))?\s*$", piece)
        if not m:
            continue
        name = _clean_name(m.group(1))
        if name.lower() in _NOBODY or name.lower() in seen:
            continue
        seen.add(name.lower())
        out.append({"name": name, "note": (m.group(2) or "").strip()})
    return out


def _numbered(text: str) -> list[dict[str, Any]]:
    """ "25 Pessina, 75 Giacomone" -> [{"name", "number"}]."""
    out = []
    for number, name in _NUMBERED.findall(text):
        name = _clean_name(name)
        if name and name.lower() not in _NOBODY:
            out.append({"name": name, "number": int(number)})
    return out


def _split_names(joined: str, parts: int, known: set[str]) -> list[str]:
    """The names of one open choice. They are joined by the same hyphen a
    surname can hold ("Loftus-Cheek-Fofana"): of the ways to cut the text into
    ``parts`` names, the one whose pieces the page names elsewhere."""
    if " - " in joined:
        pieces = [_clean_name(x) for x in joined.split(" - ")]
        if len(pieces) == parts:
            return pieces
    tokens = [t for t in joined.split("-")]
    if len(tokens) < parts:
        return []
    if len(tokens) == parts:
        return [_clean_name(t) for t in tokens]
    best: tuple[int, list[str]] | None = None
    from itertools import combinations

    for cuts in combinations(range(1, len(tokens)), parts - 1):
        edges = (0, *cuts, len(tokens))
        pieces = [_clean_name("-".join(tokens[a:b])) for a, b in zip(edges, edges[1:])]
        hits = sum(piece.lower() in known for piece in pieces)
        if best is None or hits > best[0]:
            best = (hits, pieces)
    return best[1] if best else []


def _ballots(text: str, known: set[str]) -> list[dict[str, Any]]:
    """ "Malen-Castro 60-40%, Dybala-Soulé 60-40%" (or "Gallo - Dorgu 60% - 40%")
    -> [{"names": [...], "pcts": [...]}]. A choice whose names or shares cannot
    be read is left out."""
    out = []
    for piece in re.split(r",|;", text):
        piece = piece.strip()
        m = _PCTS.search(piece)
        if not m or piece.lower() in _NOBODY:
            continue
        pcts = [int(g) for g in m.groups() if g is not None]
        names = _split_names(piece[: m.start()].strip(" :"), len(pcts), known)
        if len(names) == len(pcts) and all(names) and 95 <= sum(pcts) <= 105:
            out.append({"names": names, "pcts": pcts})
    return out


def _notes(fragment: str, known: set[str]) -> dict[str, Any]:
    side: dict[str, Any] = {"bench": [], "ballots": [], "banned": [], "out": [], "warned": [], "others": []}
    for label, body in _NOTE.findall(fragment):
        key = _LABELS.get(label.strip().lower())
        if key is None:
            continue
        text = _text(body)
        if key == "bench":
            side[key] = _numbered(text)
        elif key == "ballots":
            side[key] = text  # read once the bench is known too
        else:
            side[key] = _names(text)
    names = known | {p["name"].lower() for p in side["bench"]}
    side["ballots"] = _ballots(side["ballots"], names) if isinstance(side["ballots"], str) else []
    return side


def _between(fragment: str, start: str, end: str | None = None) -> str:
    at = fragment.find(start)
    if at < 0:
        return ""
    stop = fragment.find(end, at + len(start)) if end else -1
    return fragment[at : stop if stop > 0 else len(fragment)]


def _old_match(block: str) -> dict[str, Any] | None:
    home = re.search(r'class="teamhome[^"]*"[^>]*>(.*?)</h2>', block, re.S)
    away = re.search(r'class="teamaway[^"]*"[^>]*>(.*?)</h2>', block, re.S)
    lists = re.findall(r'<ul class="team-players">(.*?)</ul>', block, re.S)
    if not home or not away or len(lists) < 2:
        return None
    shapes = [_text(x).split(":")[-1].strip() for x in re.findall(r'class="modulo"[^>]*>(.*?)</span>', block, re.S)]
    coaches = [
        _text(x).split(":")[-1].strip() for x in re.findall(r'class="mister"[^>]*>(.*?)</span>\s*</div>', block, re.S)
    ]
    when = re.search(r'class="matchDateTime"[^>]*>(.*?)</div>', block, re.S)
    details = _between(block, 'class="matchDetails"')
    sides = {}
    for i, (side, marker, other) in enumerate(
        (("home", 'class="homeDetails"', 'class="awayDetails"'), ("away", 'class="awayDetails"', None))
    ):
        starters = []
        for item in re.findall(r"<li>(.*?)</li>", lists[i], re.S):
            name = re.search(r'class="team-player"[^>]*>(.*?)</span>', item, re.S)
            number = re.search(r'class="numero"[^>]*>(.*?)</span>\s*</span>', item, re.S)
            digits = re.sub(r"\D", "", _text(number.group(1))) if number else ""
            if name and _clean_name(_text(name.group(1))):
                starters.append({"name": _clean_name(_text(name.group(1))), "number": int(digits) if digits else None})
        notes = _notes(_between(details, marker, other), {str(p["name"]).lower() for p in starters})
        sides[side] = {
            "formation": shapes[i] if i < len(shapes) else None,
            "coach": coaches[i] if i < len(coaches) else None,
            "starters": starters,
            **notes,
        }
    return {
        "home": _text(home.group(1)),
        "away": _text(away.group(1)),
        "when": _text(when.group(1)) if when else "",
        "sides": sides,
    }


def _new_match(block: str) -> dict[str, Any] | None:
    clubs = [_text(x) for x in re.findall(r'class="details-team__name"[^>]*>(.*?)</a', block, re.S)]
    if len(clubs) < 2:
        return None
    info = re.findall(r'class="match-details__info-match[^"]*"[^>]*>(.*?)</div>', block, re.S)
    facts = [
        dict(
            (k.strip().lower(), _text(v)) for k, v in re.findall(r"<strong>\s*([^<:]+):?\s*</strong>(.*?)</p>", x, re.S)
        )
        for x in info
    ]
    when = _text(info[1]) if len(info) > 1 else ""
    sides = {}
    for i, side in enumerate(("home", "away")):
        lineup = _between(block, f'class="lineup-team is--{side}"', "</ul>")
        starters = []
        for item in re.findall(r'<li class="lineup-team__player">(.*?)</li>', lineup, re.S):
            name = re.search(r'class="lineup-team__name"[^>]*>(.*?)</span>', item, re.S)
            number = re.search(r'class="lineup-team__number"[^>]*>(.*?)</span>', item, re.S)
            digits = re.sub(r"\D", "", _text(number.group(1))) if number else ""
            if name and _clean_name(_text(name.group(1))):
                starters.append({"name": _clean_name(_text(name.group(1))), "number": int(digits) if digits else None})
        mine = "".join(re.findall(rf'<p class="is--{side}"[^>]*>.*?</p>', block, re.S))
        fact = facts[0 if side == "home" else 2] if len(facts) > 2 else {}
        sides[side] = {
            "formation": fact.get("modulo") or None,
            "coach": fact.get("allenatore") or None,
            "starters": starters,
            **_notes(mine, {str(p["name"]).lower() for p in starters}),
        }
    return {"home": clubs[0], "away": clubs[1], "when": when, "sides": sides}


def parse(page: str) -> list[dict[str, Any]]:
    """The matches a page lists, each ``{"home", "away", "when", "updated",
    "sides": {"home": {...}, "away": {...}}}`` with, per side, ``formation``,
    ``coach``, ``starters`` and ``bench`` (name, number), ``ballots`` (names,
    shares), ``banned`` / ``out`` / ``warned`` / ``others`` (name, note). A
    match whose two elevens are not both there is left out."""
    page = _NOISE.sub("", page)
    updated = re.search(r'class="lastUpdate"[^>]*>(.*?)</', page, re.S)
    stamp = _text(updated.group(1)) if updated else ""
    if _NEW_MATCH.search(page):
        blocks, reader = _NEW_MATCH.split(page)[1:], _new_match
    else:
        blocks, reader = _OLD_MATCH.split(page)[1:], _old_match
    out = []
    for block in blocks:
        own = re.search(r'class="lastUpdate"[^>]*>(.*?)</', block, re.S)
        match = reader(block)
        if match is None or any(len(match["sides"][s]["starters"]) != 11 for s in ("home", "away")):
            continue
        match["updated"] = _text(own.group(1)) if own else stamp
        out.append(match)
    return out


TABLE_COLUMNS = (
    "captured_at",
    "home",
    "away",
    "when",
    "updated",
    "team",
    "is_home",
    "formation",
    "coach",
    "name",
    "number",
    "role",
    "note",
    "warned",
    "ballot_pct",
    "ballot_with",
)


def capture_rows(page: str, taken: datetime) -> list[dict[str, Any]]:
    """A row per man a capture names for a match: ``role`` is starter, bench,
    out (unavailable), banned or other; ``warned`` is one caution from a ban;
    ``ballot_pct`` is his share of an open choice and ``ballot_with`` the other
    name(s) in it."""
    from config.team_names import normalize_team

    rows: list[dict[str, Any]] = []
    for match in parse(page):
        home, away = normalize_team(match["home"]), normalize_team(match["away"])
        for side in ("home", "away"):
            block = match["sides"][side]
            warned = {w["name"].lower() for w in block["warned"]}
            share: dict[str, tuple[int, str]] = {}
            for ballot in block["ballots"]:
                for name, pct in zip(ballot["names"], ballot["pcts"]):
                    share[name.lower()] = (pct, " / ".join(n for n in ballot["names"] if n != name))
            base = {
                "captured_at": taken,
                "home": home,
                "away": away,
                "when": match["when"],
                "updated": match["updated"],
                "team": home if side == "home" else away,
                "is_home": side == "home",
                "formation": block["formation"],
                "coach": block["coach"],
            }
            listed = (
                [("starter", p) for p in block["starters"]]
                + [("bench", p) for p in block["bench"]]
                + [("out", p) for p in block["out"]]
                + [("banned", p) for p in block["banned"]]
                + [("other", p) for p in block["others"]]
            )
            for role, man in listed:
                key = man["name"].lower()
                pct, rival = share.get(key, (None, None))
                rows.append(
                    base
                    | {
                        "name": man["name"],
                        "number": man.get("number"),
                        "role": role,
                        "note": man.get("note") or None,
                        "warned": key in warned,
                        "ballot_pct": pct,
                        "ballot_with": rival,
                    }
                )
    return rows


def build_table(root: Path | None = None, out_path: Path | None = None) -> dict[str, int]:
    """Parse every capture on disk into ``probabili.parquet``. A capture already
    in the table is not parsed again. One that parses into nothing leaves no
    row, so it is read again at every build and counted (``empty``: an old
    layout, an error page the archive kept; a parser that learns the layout
    picks it up)."""
    import pandas as pd

    out_path = out_path or TABLE_PATH
    held = None
    if out_path.exists():
        try:
            held = pd.read_parquet(out_path)
        except (OSError, ValueError) as exc:
            log.warning("gazzetta: %s is unreadable (%s): every capture is parsed again", out_path.name, exc)
    done = set(held["captured_at"].unique()) if held is not None and len(held) else set()
    stats = {"captures": 0, "parsed_now": 0, "empty": 0}
    fresh: list[dict[str, Any]] = []
    for path in snapshots(root):
        taken = captured_at(path)
        if taken is None:
            continue
        stats["captures"] += 1
        stamp = pd.Timestamp(taken)
        if stamp in done:
            continue
        try:
            rows = capture_rows(read_snapshot(path), taken) if path.stat().st_size > 64 else []
        except (OSError, EOFError, ValueError) as exc:
            log.warning("gazzetta: capture %s is unreadable (%s)", path.name, exc)
            continue
        stats["parsed_now"] += 1
        if not rows:
            stats["empty"] += 1
        fresh.extend(rows)
    if not fresh and held is not None:
        return stats | {"rows": int(len(held))}
    table = pd.DataFrame(fresh, columns=list(TABLE_COLUMNS))
    table["captured_at"] = pd.to_datetime(table["captured_at"], utc=True)
    table["number"] = pd.to_numeric(table["number"], errors="coerce")
    table["ballot_pct"] = pd.to_numeric(table["ballot_pct"], errors="coerce")
    if held is not None and len(held):
        table = pd.concat([held, table], ignore_index=True)
    table = table.sort_values(["captured_at", "home", "team"], kind="stable").reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(out_path)
    try:
        table.to_parquet(tmp, index=False)
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return stats | {"rows": int(len(table))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--live", action="store_true", help="fetch the page now")
    parser.add_argument("--backfill", action="store_true", help="download the archive's captures not on disk")
    parser.add_argument("--build", action="store_true", help="parse the captures on disk into the table")
    parser.add_argument("--interval", type=float, default=REQUEST_INTERVAL_S, help="seconds between archive requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.backfill:
        log.info("gazzetta backfill done: %s", backfill(interval_s=args.interval, kickoffs=record_kickoffs()))
    if args.live:
        try:
            log.info("gazzetta live: %s", fetch_live())
        except GazzettaRefused as exc:
            log.error("gazzetta refused the request: %s", exc)
            return 2
    if args.build or args.live or args.backfill:
        log.info("gazzetta table: %s", build_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
