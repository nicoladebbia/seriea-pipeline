# Direction B: Programma

The matchday programme, made calm. A light, editorial page on a cool chalk ground. The verdict is written as a headline in plain words, and each fixture is one quiet row. It is the closest to the owner's "small and calm" Home that he called super nice.

- `home.html` / `home-1440.png` / `home-390.png`: the date, then the verdict headline "No real-money bet today." with one sentence on why, then the two lines with their PAPER tags. A next-up card has crests, a countdown and an Over% ring. Below that come the week ribbon and the fixture list, grouped by day. Each row shows the model bar with a market tick and the engine's pill.
- `match.html` / `match-1440.png` / `match-390.png`: a crest header, then the verdict written as a sentence, with a dumbbell of model against market. Side cards cover the price, whose money it is, and Over 1.5. A "How many goals" staircase has the bet lines in blue. Then come the measured markets, a pitch, the 1X2 card "display, no bet", a books table, a paper-angles fold and search.

**Signature:** the week ribbon. Every fixture is placed at its real kickoff time, days with no Serie A fold to a sliver, and a blue "Now" line moves with the clock.

## Tokens
| Token | Value | Use |
|---|---|---|
| `--chalk` | #f1f3ee | page |
| `--sheet` | #ffffff | cards |
| `--ink` / `--ink-2` / `--ink-3` | #0f1d17 / #4a5a52 / #7c8a83 | text |
| `--line` / `--line-2` | #dce2db / #c8d0c8 | rules |
| `--azzurro` | #1f5fe0 | bet lines, Now, focus, a selected bet |
| `--amber` / `--amber-soft` | #b86e00 / #fff3dc | PAPER, stale prices |
| `--pos` / `--neg` | #13804b / #c2452d | won / lost, tier A |

- Type: Schibsted Grotesk 400–800 (64 / 44 / 30 / 20 / 15 / 13), tabular numbers.
- Spacing: 4 / 8 / 12 / 16 / 24 / 32 / 48 / 64.
- Radius: 12 for rows, 14 for small cards, 20–24 for cards.
- Elevation: a ring plus a soft shadow (`--lift`), no borders.

**Defaults rejected:** cream "editorial", dark by default, card grids of equal weight, and any badge that is not the engine's own.
**Best for:** daily use and reading on an iPhone. **Risk:** less spectacle than A, and the crest artwork is smaller.

The data is a frozen snapshot of the live API (`../../data/snapshot.json`). The Now line and the countdowns move.
