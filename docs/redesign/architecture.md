# SerieAI: proposed information architecture

The backend stays the same (models, engine, data files, every `/api/*` route). This document says what the pages are, what each one answers first, and which routes feed it. The page-by-page reasons are in `audit.md`.

## 1. Principles that decide every page

1. **One question per page, answered in the first screen.** Everything else is behind a quiet chip, tab or fold.
2. **Money truth first, in words.** Every money surface opens with one sentence built from the engine's own state:
   - real or paper per bet line (`market_rules[*].money`, incumbents' `real_stakes`);
   - whether today's prices can be taken (`price_is_takeable`: source and age);
   - the gate's verdict per match (`ou.bet.status`).

   Nothing in the page recomputes a verdict.

3. **Only O/U Over 1.5 / 2.5 is money.** The 1X2 appears only on the Match page, labelled "1X2 model · display, no bet", and never with a gap to the price. See §5 for paper angles.
4. **One source per count.**
   - Bankroll and ROI live on Money only.
   - The global top bar carries one status dot plus the next kickoff.
   - ROI on stake and bankroll growth are never shown under one name.
5. **A missing number is an empty cell**, with the reason on hover or tap ("no price yet", "not scanned yet: kickoff in 4d").
6. **Artwork first.** Club crests are the imagery: large, on plates so dark crests (Juventus, Inter, Udinese) stay visible. On Today the number printed on the artwork is the O/U model's Over at the bet line, never the 1X2 favourite.
7. **Live, not a screenshot.** Every age and countdown is derived on a 30s tick from the payload's timestamps. The payload is polled every 60s while the tab is visible (today's rule, kept).
8. **Time zone named once.** Kickoffs are shown in Italy time (the league's own clock) with the owner's local time on hover. The header says "times CET".
9. **No browser dialogs.** Confirmations and long waits (refresh, settle, full run) open the app's own sheet, which has a header with an icon, real step names from the `/status` routes, and an elapsed clock.

## 2. Sections and navigation

```
┌───────────────────────────────────────────────────────────────────────────────┐
│ SerieAI   Today   Money   League   Fanta          ⌘K Search or ask   ● 12:30  │  ← one bar, 56px
└───────────────────────────────────────────────────────────────────────────────┘
                                                                 status dot ┘  └ next kickoff
```

- **Today** (`/`): START HERE.
- **Money** (`/money`): what is staked, what earns real money, the record.
- **League** (`/league`): table, results, clubs, players, transfer window.
- **Fanta** (`/fanta`): the owner's fantasy team.
- **Match** (`/match/<slug>`): one URL per fixture, with pre, live and post states. Reached from Today, League, Club and search. Not in the nav.
- **System** (`/system`): reached from the status dot only.
- **⌘K command bar:** search clubs, players and matches, or ask the advisor. Replaces `/advisor`, `/players` and the floating bubble.

On iPhone the bar becomes a bottom tab bar (Today / Money / League / Fanta) with the status dot and ⌘K (a search icon) in a slim top bar. Horizontal rails scroll sideways only, with `scroll-snap`. Nothing on the page jumps when data reloads, because the rails reserve their height.

Old URLs redirect: `/predictions` → `/`, `/prediction/<slug>` → `/match/<slug>`, `/projections` → `/`, `/betting`, `/open-bets`, `/analytics` and `/track-record` → `/money`, `/live` → `/`, `/standings` and `/teams` → `/league`, `/matches` → `/league/results`, `/rosters` and `/transfers` → `/league/window`, `/advisor` → `/`.

## 3. Page specs

### Today `/`: "Is there anything I should do, and when?"

First screen:

1. **The verdict sentence** (one line, large). Built from the state that day:

   > "No real-money bet today. Both bet lines are on paper, and the only prices on file are 3 days old (football-data, 4 Dec), so none can be taken."

   On a day with a ticket it reads: "1 bet placed: Over 1.5 Lazio v Roma at 1.42, €12.40. Kicks off in 1h 10m."

2. **Next kickoff hero:** the next fixture as artwork (crests). It shows the countdown, the engine's verdict pill for that match (SELECTED / CANDIDATE / NEAR / NO EDGE / NOT SCANNED YET / NO PRICE) and the model's Over at the bet line printed on the art. While a match is live, the hero becomes the live card (score, minute, bet tracking).
3. **This week rail:** every fixture of the next ten days, one card each, sideways only. Each card shows the verdict pill, kickoff and the O/U model figure with its line. Each card links to Match.

Below the fold:

- **Paper angles today.** A quiet chip that opens the pick engine's in-band LEANs, each marked PAPER, with its indicative price and price date.
- **Recently settled.** The last result per bet line (from the journal), one line.

Feeds:

- `/api/dashboard`: fixtures, `ou`, `pick`, `component_methods.over_under_ml`, stamps.
- `/api/match-clock`: status, countdowns, live score and minute.
- `/api/betting`: `market_rules`, `risk_state`. Used only for the sentence; see gap G1.
- `/api/open-bets`: the ticket line.
- `/api/data-freshness`: the status dot.
- `/api/live` while a match is live.

### Match `/match/<slug>`: "What does the engine say about this match, and why?"

One page with three states.

- **Pre-match, first screen:**
  1. Crest hero: kickoff, venue, weather label, line-up status (predicted / confirmed).
  2. **The money row:** the engine's verdict for the bet line, quoted. "Over 2.5: model 49.3% against market 54.1%. Edge −5.4%, needs +7 to +10. No bet." Plus the price, its source and its age, and whether it can be taken.
  3. **The goal picture:** the O/U ladder (0.5 to 4.5) with the bet lines marked, expected total goals, and the two expected-goal numbers.
- **Pre-match, below:**
  - **Measured markets.** Tier-A rows only, from `/api/match-markets` and `/api/projections`. Each shows its tier from the API.
  - **Paper angles** (see §5).
  - **Line-ups.** Pitch with predicted XI and start %, the formation as "10 of last 10", and absences.
  - **1X2 model (display).** The H/D/A bar, the legs beside it and the five SHAP drivers.
  - **Prices.** The books side by side and the movement.
  - **Head to head and form.**
  - **All markets.** A search box over the 577 rows, never a wall.
- **Live:** score, minute, events, live stats (ESPN) and the tracking of every journal bet on the fixture. Controls stay in System.
- **Post-match:** the record (stats by half, timeline, shot map, line-ups, players) and how each bet line graded.

Feeds:

- `/api/match-markets/<slug>`: engine_bet, markets, players, shortlist, tiers, pick.
- `/api/dashboard` row: xG, form, odds, books, line-ups, weather.
- `/api/predictions/context`: h2h, standings.
- `/api/projections`: the measured rows. See gap G4.
- `/api/live/match/<slug>` and `/api/match-clock`: live.
- `/api/match/<date>/<home>/<away>` and `/api/match-events/...`: post-match.
- `/api/lineup-prediction/<team>`.

### Money `/money`: "What is my money doing, and what is allowed to bet?"

First screen:

1. **On the table.** Open real bets with their arithmetic (`/api/open-bets`), or one line: "Nothing staked. Next T-30 check 12:00 for Venezia v Sassuolo."
2. **The bankroll line.** €1,019.19, then peak €1,253.62 and drawdown 18.7%, then the stake level the gates apply now. That level is one number with its two factors named: "×0.5 ladder · ×0.5 drawdown".
3. **What can bet.** Two cards, O/U Over 1.5 and O/U Over 2.5. Each says REAL or PAPER in words, gives the gate's reason, and shows a progress bar to the bar (n/30, ROI, CLV movement).

Below:

- **Paper markets earning their way.** The progress list from `/api/market-record` `markets`.
- **The record.** The journal curve over its whole span, with ROI as "+0.8% ± 10.2" and its SE always beside it. The table by market defaults to Serie A and the markets the engine can bet, with a "show history" chip for the rest.
- **Closing-line value,** with its honesty note.
- **Bet history,** paged.
- **Model record (display models, no money).** The `/api/track-record` table, compact.
- **Every priced row, graded** (`paper_board`, one fold, three chips). Open now: the player rows of fixtures still to play with a positive edge, best first (our probability, fair odds, the price with its book and age, takeable or not, tier, line-up basis). Record: per market the graded rows beside its paper record against the bar, and the three policies' return with its SE and z (the fixture as the unit). Calibration: what we said against what happened.

Feeds:

- `/api/open-bets`.
- `/api/betting` (`bankroll`, `risk_state`, `market_rules`).
- `/api/market-record`.
- `/api/analytics` (`ledger.get_metrics()`).
- `/api/track-record`.
- `/api/analytics/export`.
- `scripts/betting/priced_rows.board` (the priced-row table, read at the request; no route of its own).

### League `/league`: "Where does everyone stand?"

- **Table** (default): 8 columns, with an "advanced" toggle that adds xPts, xG, xGA, Elo, home / away. Crests appear here.
- **Results:** a sideways matchweek rail with one matchweek's results shown.
- **Window:** the 15 biggest moves, then a search over every transfer.
- **Club** `/league/<club>`: crest hero, next match, form, predicted XI pitch, squad leaders, and three tabs (Squad, Transfers, Seasons).
- **Player** `/league/<club>/<player>`: today's player page, restyled with a focal stat.

Feeds:

- Table: `/api/teams/overview`, `/api/standings/<league>`.
- Results: `/api/matches`, `/api/matches/seasons`.
- Club: `/api/team/<name>`, `/api/team/<name>/match-history`, `/api/lineup-prediction/<team>`, `/api/rosters` filtered, `/api/transfers` filtered.
- Player: `/api/player/<team>/<name>`.
- Search: `/api/players`.

### Fanta `/fanta`: "Who do I play this round?"

Three tabs.

- **This round:** the consigliata XI on the pitch, plus deadline countdown, risk alerts and news.
- **Market:** free agents, trades.
- **League:** table, rivals, the forecast ledger with calibration behind a fold.

Feeds: the ten `/api/fantacalcio/*` routes, unchanged.

### System `/system`: "Is anything broken?"

1. Problems now, in words, from one verdict. The status dot reads the same verdict.
2. Actions: refresh, snapshot, settle, full run. Each opens a sheet with live steps and a clock.
3. Jobs (launchd) and automations.
4. Live-loop controls (moved from `/live`).
5. Notifications.
6. Logs.

Feeds: today's System routes, unchanged.

## 4. Endpoint gaps

| #   | Gap                                                                                                                                                                                                    | Why it matters                                                                             | Suggested fix (backend, later phase)                                                                                                                                                      |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1  | **No light payload for Today.** The page needs `/api/dashboard` (about 100 KB) plus `/api/betting` (347 KB, only for `market_rules` and `risk_state`) plus clock, open bets and freshness: five calls. | Poll cost and first paint on iPhone over Tailscale.                                        | `/api/today`, which composes the existing readers: fixtures with ou / pick / over_under_ml / clock, the money sentence parts, the open-bets summary and one status verdict. No new logic. |
| G2  | **No crest or club-id field.** ESPN logo URLs exist only inside the raw scoreboards.                                                                                                                   | Artwork-first needs them on every club reference.                                          | Add `crest` (ESPN CDN URL, keyed by ESPN team id) to the club rows of `/api/teams/overview` and to fixture rows.                                                                          |
| G3  | **The served O/U number for an unpriced fixture** is not in `ou`: `ou.model_over` is null and the bet is `no_odds`. The number exists only under `component_methods.over_under_ml`.                    | Today should show the model's Over for every fixture, labelled "model only, no price yet". | Fill `ou.model_over` / `ou.line` from the goal row whether or not a price exists. Keep `bet.status = no_odds`.                                                                            |
| G4  | **Two per-match market sources:** `/api/projections` (measured view) and `/api/match-markets/<slug>` (pick view), which build overlapping rows.                                                        | The Match page needs one list.                                                             | `/api/match-markets/<slug>?measured=1`, or have the projections builder return one match.                                                                                                 |
| G5  | **Two picks for one match** (audit I7): `picks.json` against the per-request `build_match_pick`.                                                                                                       | One source per count.                                                                      | Match reads `picks.json`'s line for the headline and uses the per-request build only for the rows.                                                                                        |
| G6  | **Money sentence parts are spread out:** `market_rules.money`, incumbents' `real_stakes_reason`, `price_is_takeable` per row and `risk_state`.                                                         | The sentence must not be assembled by guesswork in the browser.                            | `money_state` in `/api/today`: `{lines: [{market, money, reason}], prices: {source, priced_at, takeable, why_not}, stake_level: {ladder, cut}}`.                                          |
| G7  | **No kickoff time zone** in the payloads: UTC ISO strings, rendered in the browser's zone.                                                                                                             | §1.8.                                                                                      | None needed; the formatter uses `Europe/Rome` explicitly.                                                                                                                                 |

## 5. Conflict to decide: paper 1X2 angles

The pick engine (CLAUDE.md, "Pick engine") paper-journals an in-band LEAN on every market it can price, the 1X2 included, so that a market can earn real stakes by its record. The redesign brief says 1X2 is never presented as a bet or an edge. Today both happen on the same page (`/prediction/<slug>` "Worth betting: 1x2 1 +9.9%").

**Proposal:**

- Today and Money never show a 1X2 angle.
- The Match page shows paper angles in a section titled "Paper angles: the pick engine's practice book, no money". Each row carries a PAPER pill, the price date and whether that price can be taken.
- Its 1X2 rows say "1X2 · paper, display model" and sit below the O/U rows.
- The 1X2 probability bar elsewhere on the page never shows a gap.

The owner decides whether 1X2 paper angles should be listed at all. Removing them is a pick-engine change, out of scope here.

## 6. Shared components (all three directions)

- **Verdict pill.** Six states, read from `ou.bet.status` and the clock: SELECTED, CANDIDATE, NEAR (positive edge under the bar), NO EDGE (edge ≤ 0), NOT SCANNED YET (blank verdict, far kickoff), NO PRICE (`no_odds`).
- **Money badge:** REAL / PAPER, in words, never a colour alone.
- **Price stamp:** "@ 1.84 · best of 3 books · football-data · 4 Dec · can't be taken". The age is re-derived on the tick.
- **Tier chip:** A / B / C with the API's tier description on hover.
- **Crest plate:** a circular or squircle plate behind every crest, with a light inner ring, so dark crests read on dark grounds.
- **Sheet:** the one overlay (header with icon, close button pinned, pill buttons), used for confirmations, waits, the advisor and filters.
