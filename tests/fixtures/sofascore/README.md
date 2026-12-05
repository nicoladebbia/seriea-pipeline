# Sofascore API specimens

Real Sofascore API responses, captured 2026-07-16 with `curl_cffi`
(`impersonate="chrome124"`), all HTTP 200. Not hand-written mocks.

These exist because **Sofascore reachability is transient**. The project
CLAUDE.md records a 403 ban (2026-06-11); it had lifted by 2026-07-16, and it
can return. A saved specimen keeps `live_sofascore`
buildable *and verifiable* during a ban, instead of parsing against an
unverified source.

| File | Endpoint | Event | Why this event |
|---|---|---|---|
| `event_incidents.json` | `/event/{id}/incidents` | **13981681** Sassuolo v Hellas Verona | Serie A, and the oracle holds a block for it — so the parse is checked against real stored output |
| `event_statistics.json` | `/event/{id}/statistics` | **13981681** | Same match. Carries `expectedGoals`, which minor-league matches don't |
| `event_lineups.json` | `/event/{id}/lineups` | **13981681** | Same match. Includes Laurienté, who has a real assist — the only way to tell `goalAssist` from `assists` |
| `event_incidents_var.json` | `/event/{id}/incidents` | **13981716** Genoa v Udinese | The only specimen carrying a `varDecision` incident |
| `live_events.json` | `/sport/football/events/live` | — | Match-list shape; proves the endpoint was live when captured |

`tests/test_live_sofascore.py` maps all of these through the real parsers and
compares against the oracle in `data/live/*.json`.
