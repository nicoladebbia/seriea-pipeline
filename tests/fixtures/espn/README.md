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
