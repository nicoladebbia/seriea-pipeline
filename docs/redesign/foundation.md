# Redesign foundation (wave 1)

Notturna is the look for every page: a Serie A night under floodlights. This file covers what wave 1 built and how the next pages plug into it.

## Files

| File                            | What it is                                                                                                                                |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `web/templates/shell.html`      | The one base template, for every page. It holds the 56px top bar, the iPhone tab bar, the fonts and the shared script.               |
| `web/static/css/notturna.css`   | The tokens, the shell and every shared component. Page-only CSS goes in the page's `{% block head %}`.                                    |
| `web/static/js/notturna.js`     | The global `N`: time in Italy time, the live loop, the components as HTML builders, the Sheet, ⌘K and the advisor.                        |
| `web/static/fonts/*.woff2`      | Big Shoulders Display (700–900) and Manrope (400–700), self-hosted and variable. Neither font has → ← ⌘, so use `N.icon('left'/'right')`. |
| `web/today.py`, `web/crests.py` | The `/api/today` composition, and the crest and kit colour per club from the ESPN calendars.                                              |
| `web/templates/today.html`      | Today (`/`). The old dashboard is gone: `/old` redirects here.                                                                            |

**Never edit `shell.html` or `today.html` with a tool that runs prettier: it breaks the Jinja.** Change them with a Python replace and check `git diff --stat` afterwards. The CSS and JS files can be formatted.

## Plugging a page in

```jinja
{% extends "shell.html" %}
{% block title %}League · SerieAI{% endblock %}
{% block head %}<style>/* page CSS, prefix your classes (l-…) */</style>{% endblock %}
{% block content %}<div id="league">…</div>{% endblock %}
{% block scripts %}<script>
N.shell();                       // ⌘K + the status dot (fetches /api/status every 60 s)
function renderLeague(d) { … }    // build with N.patch so unchanged parts keep their DOM and scroll
N.live({url: '/api/…', render: renderLeague, onError: (e, had) => …});
</script>{% endblock %}
```

- The route passes `section` (`today`, `money`, `league` or `fanta`) so the nav marks the page. The four links live in the `nav` list at the top of `shell.html`: Today `/`, Money `/money`, League `/league`, Fanta `/fanta`. The match page and System have no entry (a fixture and the status dot open them).
- If a page's own payload carries `status` and `next_kickoff` (as `/api/today` does), call `N.shell({ownStatus: true})` and `N.setStatus(status, next)` in the render. That saves the second fetch.
- `tests/test_page_scripts_parse.py` runs `node --check` on every inline script. It also needs top-level `function name(` declarations in a page it cuts, so keep page logic as top-level functions.

## The live rules (in `N`)

- `N.live({url, render, onError})` fetches the URL and caches the result. It re-renders from the cache every 30 s, so ages, countdowns and "not scanned yet" re-derive. It re-fetches every 60 s while the tab is visible, and again when the tab comes back. A failed refresh calls `onError(e, lastData)`. Keep what is on screen and say it is behind.
- `N.tick()` runs every second. It rewrites the text of every `[data-until="<iso>"]` (a countdown) and every `[data-age="<iso>"]` (an age), and it never rebuilds the DOM. So write ages as `<span data-age="…"></span> old`, never as a string.
- `N.patch(el, html)` writes only when the HTML changed. Save and restore `scrollLeft` around it for a rail. Rails move sideways only and never jump.

## Time

Every time on a page is Italy time.

| Helper                | What it gives                                      |
| --------------------- | -------------------------------------------------- |
| `N.time.hm`           | `20:45`                                            |
| `N.time.day`          | `Sat 12 Dec`                                       |
| `N.time.when`         | `Today · 20:45`                                    |
| `N.time.weekday`      | `Sat 12`                                           |
| `N.time.zone(t)`      | `CET` or `CEST`, named from the instant itself     |
| `N.time.romeMidnight` | Rome midnight, safe across daylight saving changes |
| `N.time.romeHour`     | The hour in Rome                                   |
| `N.time.dayKey`       | The day key                                        |
| `N.time.local`        | The viewer's own time, for a `title`               |

## Components

Each component is a function that returns HTML. The CSS classes are in `notturna.css`.

| Builder                                                                        | Class                  | Notes                                                                                                                                    |
| ------------------------------------------------------------------------------ | ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `N.verdict(ou, kickoffMs)` → `{k,label,detail,title}`; `N.pill(v, 'lg'\|'sm')` | `.n-pill[data-k]`      | See the status table below. It reads the gate's own `ou.bet` and recomputes nothing.                                                     |
| `N.money('real'\|'paper')`                                                     | `.n-money[data-money]` | Says "Real money" (solid green) or "Paper" (dashed sodium) in words.                                                                     |
| `N.priceStamp({odds, books, source, priced_at, takeable, why_not})`            | `.n-price`             | Shows the price, its source, its age (live) and "can / can't be taken", with the reason as a title. With no odds it says "No price yet". |
| `N.tierChip(tier, desc)`                                                       | `.n-tier[data-tier]`   | Pass the tier from the API, never a constant. A missing tier renders nothing.                                                            |
| `N.plate({name, crest}, size)`                                                 | `.n-plate`             | A cream plate behind the ESPN crest. With no crest on file it shows the initial.                                                         |
| `N.kit(hex)`                                                                   |                        | The club's ESPN kit colour, lifted when it is near black (Venezia, Juventus, Udinese, Parma). Use it for duotone posters.                |
| `N.icon(name, size)`                                                           |                        | Stroke SVGs: search, close, spark, clock, check, alert, ball, shield, user, chat, left, right.                                           |
| `.n-chip`, `.n-btn` (`--primary`, `--danger`), `.n-round`                      |                        | Quiet chips, pill buttons and round arrow buttons.                                                                                       |
| `.n-skel`, `.n-state[data-kind="error"]`                                       |                        | The loading placeholder, sized like the real block so nothing jumps, and the empty or error box.                                         |

Verdict statuses, from `_ou_signal`:

| Status      | Pill                                                                              |
| ----------- | --------------------------------------------------------------------------------- |
| `selected`  | Bet                                                                               |
| `candidate` | Candidate, commits at T-30                                                        |
| `near_miss` | Near (a positive edge under the bar)                                              |
| `no_edge`   | No edge                                                                           |
| `no_odds`   | No price yet                                                                      |
| `no_model`  | No model                                                                          |
| `gated`     | Gated                                                                             |
| `none`      | "Not scanned yet" more than 30 minutes from kickoff, "No signal" closer than that |

`tests/test_today_payload.py` fails if a status is missing.

## The Sheet

The Sheet is the only overlay. Never use `alert`, `confirm` or `prompt`. It is a native `<dialog>`, so focus is trapped, Esc closes it, and focus returns where it was. It has a header with an icon, a pinned close button, a scrolling body and pill buttons. On iPhone it becomes a bottom sheet.

- `N.sheet({icon, title, sub, body, actions:[{label, kind, onClick}], onClose})` returns a handle with `.setBody()`, `.setActions()` and `.close()`.
- `await N.confirm({title, body, confirm, danger})` returns true or false.
- `N.wait({title, steps:[…]})` returns a handle for long waits. It shows the real step names and an elapsed clock. Use `w.step(i, 'running'|'done'|'failed', note)` for each step and `w.finish(msg, ok)` at the end.
- `N.command()` opens ⌘K (also bound to ⌘K / Ctrl-K). It searches matches (`/api/today`), clubs (`/api/teams/overview`) and players (`/api/players`). All three load on the first open only. A query that is not a name can go to the advisor.
- `N.ask(question)` streams `/api/chat` into a Sheet. It handles the `text`, `tool_use`, `data_note`, `error` and `done` events. Lines are buffered across chunks, and the session id is kept in `sessionStorage`. A 4xx or 5xx error body (no key, budget) is shown in the Sheet. This replaced the floating chat bubble, which is deleted with the old pages.

- `N.safeUrl(href)` returns the address when it is http(s), mailto or relative, else null; `N.webUrl(href)` only for `https?://`. Use them for any link built from text we did not write (the advisor's answer, an RSS item). Never put such a value in an inline handler string: use a `data-` attribute and one listener.

## Tokens

The tokens are in `:root` of `notturna.css`. Change a value there, never in a page.

- **Ground:** `--night #0c1411` · `--turf #13201b` · `--turf-2 #1a2a23` · `--turf-3 #22352c`
- **Lines:** `--chalk` (12%) · `--chalk-2` (22%)
- **Text:** `--flood #ece8da` · `--flood-2 #c9c6b8` · `--mist #8e9c93`
- **Signal colours:** each has one job.
  - `--sodium #f2a93b`: the bet line, paper, focus and "now".
  - `--real #5fd394`: real money and a selected or won bet only.
  - `--edge-neg #e07a6a`: lost, live or critical.
- **Type:**
  - `--display` (Big Shoulders): `--fs-hero` 120, `--fs-h1` 76, `--fs-h2` 36, `--fs-h3` 26.
  - `--text` (Manrope): 18, 15, 13 and 12.
  - Numbers use `.num`, which sets tabular figures.
- **Spacing and radius:**
  - Spacing: `--s1`…`--s8` (4 to 72), `--gutter` 48px (16px under 760px).
  - Radius: `--r-pill`, `--r-card` 22, `--r-poster` 32, `--r-sheet` 24.
- **Motion:** `--ease cubic-bezier(.23,1,.32,1)` for UI moves and `--ease-move` for on-screen movement.
  - Presses scale to .97.
  - Hover effects sit behind `(hover: hover) and (pointer: fine)`.
  - `prefers-reduced-motion` cuts every animation.
- **Breakpoint:** 760px. Below it the nav moves to the bottom tab bar, which respects `env(safe-area-inset-bottom)` and `viewport-fit=cover`.

## Data rules the components keep

- Only O/U Over 1.5 and 2.5 is bet. No 1X2 number reaches Today or a pill.
- A value with no source renders empty, never 0. `N.has()` is the test.
- Real versus paper comes from `money_state.lines[].money`, through `web.advisor._bet_markets_verdict(gates)` with the risk gates read from `risk_state.json`. A GET never runs a gate that writes.
- `/api/today` composes the existing payload functions: `_dashboard_payload`, `_match_clock_payload`, `_open_bets_payload` and `_data_freshness_payload`, plus the standings. Reuse those functions for Money and League rather than reading the files again.

## Links and old URLs

- `N.url` is the one place a shared component gets a link: `match` opens `/match/<slug>` (`web/match_page.py`), `club` and `player` open `/league/<club>` and `/league/<club>/<player>`, `system` opens `/system`.
- Every pre-redesign URL answers a 301 to its page (`web/redirects.py::REDIRECTS`, the map in `architecture.md` §2); `tests/test_redirects.py` holds it. The old templates, scripts and the floating chat bubble are deleted.

## What to reuse next

- **Money:** the `t-line` card pattern for each line, `N.priceStamp` for each bet, and `N.confirm` for anything that changes the journal.
- **Match:** the poster markup (`.t-poster`, `.t-kit`, `.t-grain`). Move it into `notturna.css` when a second page needs it.
- **League:** `N.plate` and `N.kit` from `/api/teams/overview`, which now carries `crest` and `color`.
