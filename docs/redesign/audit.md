# SerieAI dashboard: page-by-page audit

Snapshot: 2026-12-07, about 15:25 UTC, live site at http://127.0.0.1:5001. Two Serie A matches were on that day (Venezia v Sassuolo 17:30Z, Fiorentina v Cagliari 19:45Z) and ten more were in the next week. Every page was screenshotted at 1440px, full height, into `docs/redesign/audit-shots/NN-<page>.png`. The data behind the mockups is frozen in `docs/redesign/data/snapshot.json`.

What was true that day:

- Both bet lines (O/U Over 1.5 and O/U Over 2.5) are on PAPER. `/api/betting` → `market_rules[*].money` is `"paper"`, and every incumbent in `/api/market-record` has `real_stakes: false`.
- The price file is football-data.co.uk's free `fixtures.csv`, sampled on 4 Dec, so it was 72h old. Nobody can take those prices.
- No real-money bet was possible on any match, and the site never says so in one sentence.

## 0. Findings that cut across pages (read these first)

### Integrity: places where the site breaks the project's own money rules

| #   | Where                       | What                                                                                                                                                                                                                                                                                  | Rule it breaks                                                                                                                                                                                       |
| --- | --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| I1  | `/predictions` (02)         | The "VALUE BETS 2 · avg edge 4.8%" and "BEST EDGE +4.9% Fiorentina v Cagliari" tiles are the 1X2 `market_edge` (model minus market on the 1X2 pick). Rows also carry green "+5%" chips.                                                                                               | The 1X2 model places no bet, and its gap to the price is not an edge.                                                                                                                                |
| I2  | `/predictions` (02)         | "3/4 models pick HOME" counts the legs beside the model. Since 2026-12-05 those legs hold no share of the served number.                                                                                                                                                              | A count that reads like a vote when nothing is being voted on.                                                                                                                                       |
| I3  | `/prediction/<slug>` (03)   | A green "Value Bets" card, a "Betting Recommendation: model − market +4.8% / −7.2% / +2.4%" block, and a "Worth betting · 3" list that opens with **1x2 "1" +9.9% and "2" +7.3%**.                                                                                                    | 1X2 shown as a bet. The pick engine journals 1X2 _paper_ angles by design (CLAUDE.md, Pick engine), so this is a conflict between two documents. The proposed resolution is in `architecture.md` §5. |
| I4  | `/betting` (05)             | The page is titled "Value Bets". Every match row's main label is a 1X2 HOME / AWAY / DRAW pick with a HIGH / VERY HIGH confidence badge.                                                                                                                                              | The money page leads with the market that is not bet.                                                                                                                                                |
| I5  | `/betting` (05)             | Four statements about stakes, all at once: a "Stakes reduced to 50%" banner; a "Stake level 25%" tile; a "Real-money gate → **BETTING REAL MONEY NOW**" heading over two cards marked "HALF STAKE ×0.5"; and in `market_rules`, both lines are `money: paper`.                        | One count, one source. The true state is "paper", and that word appears only in the small print.                                                                                                     |
| I6  | `/analytics` (09)           | "Model Health" ranks a `factor #5` leg that was deleted on 2026-12-05. "Win Rate by Confidence" charts ELITE / STRONG / MEDIUM-HIGH buckets, which are typed labels. The "Record by Market" table mixes Premier League and switched-off markets (AH, DNB, spreads, 1X2) into one ROI. | Labels must be read from walk-forward files. The 2026-12 rules removed these.                                                                                                                        |
| I7  | `/` vs `/prediction/<slug>` | Venezia v Sassuolo has **two different picks**. The dashboard row (from `picks.json`) says LEAN Under 2.5 +9.8%. The match page (`/api/match-markets`, rebuilt per request) says LEAN 1x2 "1" +9.9%.                                                                                  | One source per count.                                                                                                                                                                                |
| I8  | `/system` (21) vs `/` (01)  | Pipeline status says "**Healthy · All data fresh**" while the dashboard shows a red "DO NOT BET … odds 72h 44m old" banner, and the Health Monitor fold on the same page says "2 issues".                                                                                             | Three clocks disagreeing.                                                                                                                                                                            |
| I9  | `/open-bets` (06)           | "Candidates for the coming days are listed below", and nothing is listed below.                                                                                                                                                                                                       | An empty state that promises content.                                                                                                                                                                |
| I10 | `/track-record` (08)        | The "2 MARKETS PREDICTED" tile sits above four market rows.                                                                                                                                                                                                                           | A count that doesn't match the rows it describes.                                                                                                                                                    |

### Duplicates and the same number in several places

- **Bankroll** appears in the dashboard stat tile, the dashboard "qualifying bets" strip, the sidebar footer on every page, `/analytics`, `/system` and the advisor greeting.
- **ROI** is written four ways: "+1%" (sidebar), "+1% ±10" (dashboard), "+0.81%" (analytics) and "growth +1.9%" (advisor). They are two different quantities, ROI on stake and bankroll growth, shown under one name.
- **Staleness** is shown three ways on the dashboard (header dot, strip, banner) and differently again on `/betting` ("Odds 3d 0h ago").
- **`/teams` and `/standings` are the same template** (`teams.html`) under two URLs. The screenshots are byte-identical.
- **Players (14) and Squads (18)** are both 20 accordions, one per club, with different counts: 518 players (match record) against 578 (Transfermarkt). Neither page says why they differ.
- **Advisor** exists both as a page (20) and as a floating bubble that covers content on every page (see the bubble over the standings' "Next" column and over the betting rows).
- Upcoming fixtures are listed **four** times: Dashboard, Predictions, Value Bets and Projections, each grouped by day and each with a different row design.

### Size and calm

- `/transfers` is **36,063px** tall. `/fantacalcio` is 7,072px with 12 sections. `/prediction/<slug>` is 5,141px and ends in a 460-row market wall.
- The sidebar has 17 items in four groups. Four labels don't match their URLs: "Value Bets" goes to `/betting`, "Results" to `/matches`, "Squads" to `/rosters`, "Pipeline" to `/system`.
- Kickoffs are shown in the Mac's local Eastern time (17:30Z is shown as "12:30") and nothing names the time zone.
- There is no artwork anywhere. Clubs are three-letter coloured squares (`LAZ`, `ROM`) or a single letter ("I" on the Inter page). The ESPN crests are already in the match record's raw archive.
- The visual language is one dark-grey card kit repeated everywhere: tracked all-caps eyebrows, mono numerals and a purple accent. No page has a focal point. The dashboard's most important line (DO NOT BET) is the one red rectangle, and it shows on almost every day.

## 1. Page by page

Verdict key: **keep** (content moves to the new page named), **merge into X**, **cut**.

### 01 Dashboard `/` (`dashboard.html`, 1,048 lines)

- **For:** the O/U triage table, one row per fixture: KO, O/U Over model vs market, the gate's verdict pill.
- **Feeds:** `/api/dashboard`, `/api/betting`, `/api/match-clock`, `/api/lineup-assessment`, `/api/live`, `/api/quota`, `/api/system`.
- **Right:** the five-column rule (the verdict is read and never recomputed; NO EDGE is separate from NEAR; rows sort by verdict tier). These rules survive into the new home.
- **Wrong:**
  - The top is four stat tiles (bankroll, win rate, ROI, next match) plus a strip that repeats bankroll and ROI. None of them changes today's decision.
  - The banner turns the two priced rows to 30% opacity, so the only two rows with numbers are the hardest to read.
  - Ten of twelve rows say "— NO ODDS" with no model number at all, although `component_methods.over_under_ml` holds the model's Over 1.5 / 2.5 for all twelve.
  - "0 bets · slip 20h · candidates 2h" is repeated under every day group.
  - Win rate is shown as a headline number (55%), which says nothing about money at average odds of about 1.4.
- **Verdict:** keep the table's rules and rebuild it as **Today**. Cut the tiles and move the bankroll to **Money**.

### 02 Predictions `/predictions` (585 lines)

- **For:** a 1X2 list: pick, H-D-A bar, xG, confidence badge, "models agree" count.
- **Feeds:** `/api/dashboard`, `/api/predictions/context`, `/api/lineup-assessment`, `/api/quota`.
- **Wrong:**
  - Integrity findings I1 and I2.
  - Confidence badges (HIGH / VERY HIGH) restate the H-D-A bar.
  - League-position numbers in coloured boxes beside the club name read as scores.
  - It is the same fixture list as the dashboard, in a different design.
- **Verdict:** **cut** as a page. The 1X2 bar moves to the match page as display, labelled "1X2 model, no bet". The fixture list lives once, on Today.

### 03 Prediction detail `/prediction/<slug>` (1,896 lines)

- **For:** everything about one upcoming match.
- **Feeds:** `/api/match-markets/<slug>`, `/api/dashboard`, `/api/betting`, `/api/predictions/context`, `/api/match-clock`, `/api/live/match/<slug>`.
- **Right:**
  - The engine verdict sentence ("Priced by the gate, no edge: Over 2.5 the model is at or below the market price (-5.5%, band 7–10)").
  - The "The model and the legs beside it" chart.
  - Predicted line-ups with start %.
  - The Prices card that says a price movement "says nothing about the result beyond the price itself".
  - Tiers read from the API.
- **Wrong:**
  - Integrity findings I3 and I7.
  - The headline is "Venezia Win, HIGH", so the page opens on the 1X2.
  - Eighteen cards in two columns with no order of importance.
  - "Key Factors" chips (COLD AWAY / COLD HOME) are labels with no number behind them.
  - "Every market" is a 460-row wall (117 match markets, 460 player lines) in seven-column grids.
  - The Conditions card is a single row.
  - At 5,141px, the money verdict is the third card down.
- **Verdict:** **keep content and merge into Match** (pre-match state). Order: money verdict first, then the model's goal picture, then the paper angles, then context. The market wall becomes a search, not a page section.

### 04 Projections `/projections` (433 lines)

- **For:** measured score-range markets per match (tier A first): HT/FT, Vince o quasi, first to score, who makes more shots / corners / fouls, and the player block.
- **Feeds:** `/api/projections`.
- **Right:** the best "measured first" discipline on the site (tier from the walk-forward files, an explainer line, the unmeasured rows folded away).
- **Wrong:** it is a second per-match page beside `/prediction/<slug>`, with overlapping rows. Twelve accordions, one open.
- **Verdict:** **merge into Match** as its "Measured markets" section. Cut as a page.

### 05 Value Bets `/betting` (2,250 lines)

- **For:** today's slip, stake level, open bets, market rules, the real-money gate and paper markets earning their way.
- **Feeds:** `/api/betting` (347 KB), `/api/market-record`, `/api/match-clock`, plus refresh and settle actions.
- **Right:** the "Real-money gate" card and the paper-markets progress bars ("needs 50 bets (has 37)") are honest and well explained.
- **Wrong:**
  - Integrity findings I4 and I5.
  - The twelve match rows are 1X2 picks with "no value" on the right.
  - The five stat tiles include "Avg edge 0.0%" with zero bets.
  - The Market Rules fold hides the only table that says "paper".
- **Verdict:** **merge into Money**. The gate card and the paper progress become Money's "What earns real money" section. The match list is cut (it lives on Today).

### 06 Open bets `/open-bets` (113 lines)

- **For:** every pending real bet with the arithmetic behind it, plus an EARLY flag.
- **Feeds:** `/api/open-bets`.
- **Wrong:** four zero tiles and finding I9. The page has content only on match days, between T-30 and the whistle.
- **Verdict:** **merge into Money** as its top block ("On the table now"). With no open bet it becomes one line.

### 07 Live `/live` (800 lines)

- **For:** in-play cards, bet tracking per match, poll controls (odds interval, live interval, pings, in-play mode).
- **Feeds:** `/api/live`, `/api/live/auto-poll`, `/api/live/config`, `/api/live/trigger`.
- **Wrong:**
  - Empty most of the week. A satellite emoji with "Hit Poll Now" as its empty state.
  - Five controls in a row, three of them `<select>`s with system styling.
  - The text "Odds poll #0 | 0 API calls | Updated 10:23:18 | no live prices on the lean Odds API profile" is jammed into the bar.
- **Verdict:** **merge**. A live match becomes the Match page's live state, and Today's hero shows it while it is on. The poll and ping controls move to System → Live loop.

### 08 Track record `/track-record` (214 lines)

- **For:** archived 1X2 / BTTS / DC / O/U-from-xG predictions graded against results, edge against the base rate.
- **Feeds:** `/api/track-record`.
- **Right:** the explainer is honest ("nothing on this page is bet for real") and n=7 is flagged "below floor".
- **Wrong:** finding I10. Seven graded matches on a whole page. The headline tile "0 beat the base rate" is next to a green +28.6 row.
- **Verdict:** **merge into Money → Model record** as one compact table under the money record, clearly labelled "display models, no money".

### 09 Analytics `/analytics` (955 lines)

- **For:** the ledger: P&L curve, ROI, CLV, record by market, bet history, export.
- **Feeds:** `/api/analytics`, `/api/analytics/export`, `/api/settle`.
- **Right:** the CLV card's honesty line ("170 of these 174 closing prices were written after the match … do not say when they were quoted").
- **Wrong:**
  - Finding I6.
  - Thirteen stat tiles across two rows ("Verified ROI n/a", "Today no bets", "Last 7 days quiet").
  - The P&L chart's x-axis stops at 2026-04-18 while the bet history runs to 2026-09-20.
  - A "[health] [odds_fetch]" warning sits in the middle of the money page.
- **Verdict:** **merge into Money**. Keep the curve (journal-derived, whole span), one record table filtered to Serie A and the markets the engine can bet (with a toggle for history), the CLV card and the bet history. Cut the confidence chart and Model Health.

### 10 Fantacalcio `/fantacalcio`, `/fanta`, `/asta` (877 lines)

- **For:** the owner's fantasy team: suggested XI, roster with fanta averages, news, rivals' form, free agents, trades, rival line-ups, league table, forecasts and their calibration.
- **Feeds:** ten `/api/fantacalcio/*` routes.
- **Right:** a real tool he uses weekly (the xi-advisor pushes Telegram cards). The pitch with the consigliata XI is the strongest visual on the site.
- **Wrong:**
  - Twelve stacked sections on 7,072px.
  - Svincolati alone lists about 30 players in four tables.
  - The calibration-by-source table is a developer view.
- **Verdict:** **keep as its own section (Fanta)** with three tabs: _This round_ (XI + news + risk alerts), _Market_ (free agents, trades), _League_ (table, rivals, forecasts).

### 11 Standings `/standings` and 12 Teams `/teams` (`teams.html`, 825 lines, one template)

- **For:** the table with xPts, xG, xGA, Elo, home / away and the next fixture, plus a grid and a compare mode.
- **Feeds:** `/api/teams/overview`, `/api/teams/compare`.
- **Right:** the table is good: zone bands, form chips, next opponent.
- **Wrong:**
  - Two URLs for one page.
  - Seventeen columns at once.
  - "Full league standings with advanced metrics" adds nothing.
  - Coloured three-letter badges stand in for crests.
- **Verdict:** **keep as League → Table**. Default to eight columns (pos, club, P, GD, Pts, form, xG diff, next) with an "advanced" toggle that adds the rest.

### 13 Team `/team/<name>` (3,020 lines, the biggest template)

- **For:** form strip, attack and defence numbers, xG vs goals chart, home / away, vs next opponent, squad leaders, predicted formation, season-by-season record, recent form.
- **Feeds:** `/api/team/<name>`, `/api/team/<name>/match-history`, `/api/match-events/...`.
- **Wrong:**
  - The last-20 strip and a second "last 20" strip under it repeat each other.
  - Ten stat tiles.
  - "Recent form last 5" at the bottom repeats the top strip.
  - Eight season bars nobody compares.
  - Tabs (Overview / Match History / Stats & Trends / Next Match) duplicate sections on the same page.
- **Verdict:** **keep as League → Club**. Crest hero, next match (linking to Match), form, the predicted XI pitch, squad leaders, plus Squad and Transfers tabs (see 18 and 19).

### 14 Players `/players` (345 lines)

- **For:** a player index by club with goals, xG and squad value.
- **Feeds:** `/api/players`.
- **Wrong:** 20 accordions to reach a player. The search is the only useful control.
- **Verdict:** **merge** into a global search (⌘K) plus the Club page's squad tab. Cut as a page.

### 15 Player `/player/<team>/<name>` (782 lines)

- **For:** profile, season numbers, xG per match, match log, career, market value.
- **Feeds:** `/api/player/<team>/<name>`.
- **Right:** clean and correct; per-90 rates; honest bar legend.
- **Wrong:** eight equal stat tiles with no focal number. A "LM" initials disc instead of a photo or the club crest.
- **Verdict:** **keep as League → Player** (reached from search, Club and Match). Restyle only.

### 16 Results `/matches` (415 lines)

- **For:** played matches by matchweek with shots, xG bars and scorers, plus season stats.
- **Feeds:** `/api/matches`, `/api/matches/seasons`.
- **Wrong:**
  - Six summary tiles (BTTS %, Over 2.5 % of the season) that change nothing.
  - Fourteen matchweek accordions.
  - The row date is wrapped ("12-\n06").
- **Verdict:** **merge into League → Results**, one matchweek at a time with a sideways matchweek rail.

### 17 Match detail (played) `/match/<date>/<home>/<away>` (615 lines)

- **For:** the post-match record: stats by half, players, timeline, shot map, line-ups, context.
- **Feeds:** `/api/match/<date>/<home>/<away>`.
- **Right:** the record's own numbers; no fabricated ratings.
- **Wrong:** a separate page and URL scheme from the pre-match page, so a match has two homes depending on whether it has been played.
- **Verdict:** **merge into Match** as its post-match state (one URL per fixture: before, during and after).

### 18 Squads `/rosters` (389 lines)

- **For:** the Transfermarkt squad per club with values and NEW arrivals.
- **Feeds:** `/api/rosters`, `/api/transfer-changes`.
- **Wrong:** duplicates Players (14). The note says "Salaries: none shown", so it is a permanent apology.
- **Verdict:** **merge into Club → Squad tab**. One squad view per club, record numbers and Transfermarkt value side by side, and the count source named.

### 19 Transfers `/transfers` (161 lines template, 36,063px rendered)

- **For:** every in and out per club this window.
- **Feeds:** `/api/transfers`.
- **Wrong:** everything renders at once: 20 clubs × two columns, about 900 rows. Loans to Serie D clubs carry the same weight as a €30m sale.
- **Verdict:** **merge into Club → Transfers tab**, plus one League-level "Window" view: the 15 biggest moves by fee or value, then a search.

### 20 Advisor `/advisor` (156 lines, `advisor.js`)

- **For:** chat over the record and the slip (`/api/chat*`).
- **Right:** the greeting is the most honest sentence on the site: "Nothing clears the engine's bar right now. Sometimes the best move is no move."
- **Wrong:**
  - Also exists as a floating bubble that covers content on every page.
  - The suggested questions include "What are today's best value bets?", which invites the 1X2.
- **Verdict:** **cut as a page and as a bubble**. It becomes a command bar (⌘K) that does search and chat in one place, opened from the top bar. The answers stream into a side sheet with the app's own look.

### 21 Pipeline `/system` (2,016 lines)

- **For:** pipeline status, actions (snapshot, full run, extra markets, poll, settle, smart refresh), 15 launchd jobs, 17 in-process automations, the match clock, data health, history, notifications, logs.
- **Feeds:** about 20 endpoints (`/api/system`, `/api/scheduler/status`, `/api/credits`, `/api/logs`, `/api/notifications/*`, `/api/refresh/*`, `/api/settle*`, `/api/match-record/*`).
- **Wrong:** finding I8. The "Healthy" headline is computed from the pipeline run, not from the price age that decides betting.
- **Verdict:** **keep as System**, out of the main nav. It is reached from one status dot in the top bar, which goes amber or red from the same verdict that mutes Today. Order: what is wrong now, then actions, then jobs, then logs.

## 2. Summary of verdicts

| Page              | Verdict                | Goes to                                           |
| ----------------- | ---------------------- | ------------------------------------------------- |
| Dashboard         | rebuild                | **Today**                                         |
| Predictions       | cut                    | Today list + Match (1X2 as display)               |
| Prediction detail | merge                  | **Match** (pre)                                   |
| Projections       | merge                  | Match → Measured markets                          |
| Value Bets        | merge                  | **Money** (gate, paper progress)                  |
| Open bets         | merge                  | Money → On the table                              |
| Live              | merge                  | Match (live state), Today hero, System (controls) |
| Track record      | merge                  | Money → Model record                              |
| Analytics         | merge                  | Money (curve, record, CLV, history)               |
| Fantacalcio       | keep, split in tabs    | **Fanta**                                         |
| Standings / Teams | keep one               | **League** → Table                                |
| Team              | keep                   | League → Club                                     |
| Players           | cut                    | search + Club → Squad                             |
| Player            | keep                   | League → Player                                   |
| Results           | merge                  | League → Results                                  |
| Match (played)    | merge                  | Match (post)                                      |
| Squads            | merge                  | Club → Squad                                      |
| Transfers         | merge                  | Club → Transfers + League → Window                |
| Advisor           | cut as page and bubble | ⌘K command bar                                    |
| Pipeline          | keep, out of nav       | **System** (status dot)                           |

Twenty-one templates become five sections (Today, Money, League, Fanta, plus System behind a dot), two detail pages (Match, and Club / Player under League) and one command bar.
