# ESPN specimens

Real payloads from `site.api.espn.com`, kept so the parsers are tested against
what ESPN actually serves.

## Live-monitor specimens (2026-09-05)

`scoreboard_ita1_2026-09-05.json`, `summary_4018749{37,39}.json`,
`summary_401874781.json`, `summary_401885449_live84.json` — used by
`tests/test_live_espn.py` and friends.

## Archive specimens (2026-12-04)

Two finished Serie A matches from the archive `scraper/espn_archive.py` writes
(`data/external/espn/`), one per coordinate encoding, in the archive's own
on-disk format (gzip JSON, `_archive` stamp included):

- `archive_summary_2025-2026_736891.json.gz`: Genoa 2-2 Fiorentina, 2025-11-09.
  OLD coordinate encoding (0-1). Header goal, penalty scored, penalty saved,
  yellow cards, eight substitutions, the referee in the old officials shape
  (`order: 1`, no `position`), and one shot ESPN left untyped (Masini, 90'+1'):
  the boxscore says 10 Genoa shots, the typed plays say 9.
- `archive_summary_2026-2027_401874980.json.gz`: Sassuolo 2-6 Lazio, 2026-10-27.
  NEW coordinate encoding (0-100). Own goal, straight red card at 31', header
  goal, two saved penalties, half-time substitutions, attendance 0 and no
  officials listed.
- `archive_scoreboard_2025-2026_20251109.json.gz` and
  `archive_scoreboard_2026-2027_20261027.json.gz`: the day file each match
  belongs to, trimmed to that one event, the season calendar kept whole.

Used by `tests/test_espn_record.py`, `tests/test_espn_archive.py` and
`tests/test_build_espn_record.py`.

Each summary is trimmed to the keys the parser reads (`boxscore`, `rosters`,
`keyEvents`, `commentary`, `gameInfo`, `header`, plus the downloader's
`_archive`) and stripped of what it never reads (links, logos, images, ids
ESPN repeats as `uid` / `guid`, stat descriptions, wall-clock stamps, goal-mouth
coordinates). The trim was checked the only way that counts: for both matches
`espn_record.parse_summary(full) == espn_record.parse_summary(trimmed)`.

### Regenerate

Run from the repo root, with the archive on disk:

```python
import gzip, json
from pathlib import Path

ARCHIVE = Path("data/external/espn")
OUT = Path("tests/fixtures/espn")
MATCHES = (("2025-2026", "736891"), ("2026-2027", "401874980"))

SUMMARY_KEYS = ("boxscore", "rosters", "keyEvents", "commentary", "gameInfo", "header", "_archive")
# Never read by the parser, wherever they sit.
DROP = {
    "links", "linksv4", "logo", "logos", "headshot", "flag", "uid", "guid", "jerseyImages", "images", "media",
    "wallclock", "source", "color", "alternateColor", "uniform", "broadcasts", "geoBroadcasts", "broadcast",
    "details", "odds", "records", "record", "form", "shortText", "notes", "groups",
    "goalPositionX", "goalPositionY", "fieldPosition2X", "fieldPosition2Y", "shootout", "plays",
    "subbedInFor", "subbedOutFor", "league", "season", "format",
}


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 keeps the bytes reproducible
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as fh:
        fh.write(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in DROP}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def trim_summary(summary):
    out = {k: strip(summary[k]) for k in SUMMARY_KEYS if k in summary}
    out["_archive"] = summary["_archive"]  # the downloader's own stamp, kept whole
    for team in out["rosters"]:
        for entry in team["roster"]:
            entry["stats"] = [
                {k: s[k] for k in ("name", "value", "displayValue") if k in s} for s in entry.get("stats") or []
            ]
    for event in out["keyEvents"]:  # the parser reads coordinates off the commentary plays only
        event.pop("fieldPositionX", None)
        event.pop("fieldPositionY", None)
    for team in out["boxscore"]["teams"]:
        team["statistics"] = [{k: s[k] for k in ("name", "displayValue") if k in s} for s in team["statistics"]]
    return out


def trim_scoreboard(board, event_id):
    league = (board.get("leagues") or [{}])[0]
    events = [strip(e) for e in board["events"] if str(e.get("id")) == event_id]
    for event in events:
        for comp in event["competitions"]:
            for side in comp["competitors"]:
                side.pop("statistics", None)
    return {
        "leagues": [{k: league[k] for k in ("id", "name", "slug", "calendar") if k in league}],
        "events": events,
        "_archive": board.get("_archive"),
    }


for season, event_id in MATCHES:
    summary = read(ARCHIVE / "summaries" / season / f"{event_id}.json.gz")
    day_file = next(
        p
        for p in sorted((ARCHIVE / "scoreboards" / season).glob("*.json.gz"))
        if any(str(e.get("id")) == event_id for e in read(p).get("events") or [])
    )
    write(OUT / f"archive_summary_{season}_{event_id}.json.gz", trim_summary(summary))
    write(OUT / f"archive_scoreboard_{season}_{day_file.name}", trim_scoreboard(read(day_file), event_id))
```

## Live-card specimens (`live_cards/`, 2026-12-14)

What the live Telegram cards are tested on (`tests/test_live_cards.py`, the bottom of `tests/test_live_espn.py`):
ESPN's own summaries, cut to the keys the live path reads. A cut is kept only when every reader of that path gives the
same answer for the whole summary and for the cut one (`parse_key_events`, `parse_notices`, `match_teams`,
`parse_boxscore`, `shirt_numbers`, the header's score and clock): the script that cut them asserts it.

| file | match | what it holds |
|---|---|---|
| `summary_401875107.json.gz` | Fiorentina 3-1 Cagliari, 2026-12-07 | a header from a cross, a goal nobody assisted, a straight red (87'), a goal on a fast break at 90'+2', added time 2 and 4 minutes |
| `summary_736855.json.gz` | Fiorentina 2-2 Bologna, 2025-10-26 | two penalties given for handball (one by the VAR, at 90'+1') and scored, a penalty taken back by the VAR (47'), a goal ruled out before it was ever listed (66'), a second yellow (83') |
| `summary_737028.json.gz` | Pisa 1-2 AC Milan, 2026-02-13 | a penalty won by a named man and put against the post, a second yellow at 90'+1' |
| `summary_736795.json.gz` | Pisa 0-1 AS Roma, 2025-08-30 | "GOAL OVERTURNED BY VAR" for a goal by the man who had scored six minutes before |
| `live_401874783_*.json.gz` | Juventus v Monza, 2026-12-14, recorded WHILE it was played | the feed in play: a goal first seen with nobody among its participants but the scorer (the sentence names the man who made it), the same goal half a minute later, a half given "0 minutes of added time", the header's own live status |

An archive is the match after its last whistle. Two things it cannot hold are rebuilt in the tests from the match's own
events, and the tests say so where they do it: the feed before the VAR rules a goal out (the goal still listed, no
"overturned" line yet) and the award of a penalty the VAR then takes back (the feed drops an award's lines when it is
overturned).

The cut (run from a checkout that has the archive; the live frames are ESPN's `summary?event=` answer as saved):

```python
def keep(d, *keys):
    return {k: d[k] for k in keys if isinstance(d, dict) and k in d}


def team(t):
    out = keep(t or {}, "id", "displayName", "shortDisplayName", "name", "location", "abbreviation", "color", "alternateColor")
    logos = (t or {}).get("logos") or []
    if logos:
        out["logos"] = [keep(logos[0], "href")]
    return out


def cut(s):
    comp = s["header"]["competitions"][0]
    status = comp.get("status") or {}
    header = {"id": s["header"].get("id"), "competitions": [{
        "id": comp.get("id"), "date": comp.get("date"),
        "status": {"type": keep(status.get("type") or {}, "state", "detail", "shortDetail", "completed", "name"),
                   **keep(status, "displayClock", "period")},
        "competitors": [{**keep(c, "homeAway", "score", "id"), "team": team(c.get("team"))}
                        for c in comp.get("competitors") or []],
    }]}
    key_events = []
    for k in s.get("keyEvents") or []:
        e = keep(k, "id", "text", "wallclock")
        e["type"] = keep(k.get("type") or {}, "id", "text", "type")
        e["clock"] = keep(k.get("clock") or {}, "displayValue", "value")
        if k.get("team"):
            e["team"] = keep(k["team"], "id", "displayName")
        if k.get("participants"):
            e["participants"] = [{"athlete": keep(p.get("athlete") or {}, "id", "displayName")} for p in k["participants"]]
        key_events.append(e)
    commentary = []
    for c in s.get("commentary") or []:
        e = keep(c, "sequence", "text")
        e["time"] = keep(c.get("time") or {}, "displayValue")
        play = c.get("play") or {}
        if play:
            e["play"] = {**keep(play, "id"), "type": keep(play.get("type") or {}, "id", "text", "type")}
        commentary.append(e)
    box = {"teams": [{**keep(t, "homeAway"), "team": keep(t.get("team") or {}, "id", "displayName"),
                      "statistics": [keep(x, "name", "displayValue") for x in t.get("statistics") or []]}
                     for t in (s.get("boxscore") or {}).get("teams") or []]}
    rosters = [{**keep(r, "homeAway"), "team": keep(r.get("team") or {}, "id", "displayName"),
                "roster": [{**keep(p, "jersey", "starter", "subbedIn", "subbedOut"),
                            "athlete": keep(p.get("athlete") or {}, "id", "displayName", "shortName"),
                            "position": keep(p.get("position") or {}, "abbreviation")}
                           for p in r.get("roster") or []]}
               for r in s.get("rosters") or []]
    return {"header": header, "keyEvents": key_events, "commentary": commentary, "boxscore": box, "rosters": rosters}
```

`tests/fixtures/lega/` holds the league's own answers the player-picture client is tested on
(`tests/test_lega_seriea.py`): the competition page, eight fixtures of the season's list, one match's line-ups.

