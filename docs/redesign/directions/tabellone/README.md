# Direction C: Tabellone

A stadium scoreboard crossed with a trading desk. All 12 fixtures fit on one screen at 1440. Prices are amber scoreboard digits and the model is cyan, so the eye can tell at once which number is whose. The money state is always in a side column.

- `home.html` / `home-1440.png` / `home-390.png`: a START HERE strip (the money sentence, open bets, drawdown, price age), then the board. Each row has the kickoff, both crests, twin model/price bars, the edge ruler and the engine's verdict. Rows with no price recede. The side column holds whose money (PAPER per line), the bankroll against its peak and the pause limit, paper angles and feed ages.
- `match.html` / `match-1440.png` / `match-390.png`: a scoreboard header with an amber countdown, then the engine verdict with a large edge ruler, the price panel ("CAN'T BE TAKEN", PAPER), the O/U ladder as a price board, the predicted XI as two tables with start % (under 70% in amber), and a filterable table of every market with tier chips. The 1X2 is "DISPLAY · NO BET". Books and paper angles close the page.

**Signature:** the edge ruler. The engine's own band [min, max] is shaded, zero is marked, and the engine's edge is a tick that sits visibly outside the band. It shows why there is no bet without recomputing anything.

## Tokens
| Token | Value | Use |
|---|---|---|
| `--ink` | #0e1726 | page |
| `--deck` / `--deck-2` | #142033 / #1b2940 | panels, tracks |
| `--rule-2` | #2b3d5a | rules |
| `--text` / `--text-2` / `--text-3` | #e6ecf5 / #a9b6c9 / #71819a | text |
| `--price` | #ffb000 | every price, PAPER, countdown |
| `--model` | #5fd4e0 | every model number, the band |
| `--neg` / `--pos` | #ff7a66 / #62d98f | negative edge / tier A, a win |

- Type: IBM Plex Sans Condensed 400/600 for text (40 / 30 / 17 / 15 / 13) and IBM Plex Mono 400/600 for every number.
- Spacing: a 12px grid gap, 16px panel padding and 24px gutters.
- Radius: 10 for panels, 5–6 for controls, 2–3 for bars.
- Motion: row hover only.

**Defaults rejected:** near-black with one acid accent, mono labels everywhere, and colour carrying meaning without a label: M and P are written on every bar.
**Best for:** the T-30 moment and the Money section. **Risk:** it reads as a tool, not a place to browse, so the artwork is small.

The data is a frozen snapshot of the live API (`../../data/snapshot.json`). Ages and countdowns tick.
