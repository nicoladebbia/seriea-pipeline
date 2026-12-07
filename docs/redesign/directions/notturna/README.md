# Direction A: Notturna

A Serie A night under floodlights. The artwork leads. Every fixture is a poster split diagonally in the two clubs' kit colours, with the crests on cream plates. The number printed on the art is the O/U model's Over % at the bet line, the "rating on the image" the owner asked for, and never the 1X2. The money truth sits above the art, in one sentence.

- `home.html` / `home-1440.png` / `home-390.png`: START HERE (the money sentence and the two lines' PAPER status), then the next-kickoff poster with a countdown, then a "This week" rail that moves only sideways. Paper angles and the last settled bet sit behind quiet chips.
- `match.html` / `match-1440.png` / `match-390.png`: a poster hero, then the money card overlapping it (engine verdict, model vs market, the price stamp "can't be taken", PAPER), the goal picture (O/U ladder, bet lines in amber), the measured tier-A markets, a line-ups pitch with start %, a 1X2 card labelled "display, no bet", prices, a paper-angles fold and a search over every row.

**Signature:** the kit-duotone poster with the model rating set in 120px condensed display type on the art.

## Tokens
| Token | Value | Use |
|---|---|---|
| `--night` | #0c1411 | page |
| `--turf` / `--turf-2` | #13201b / #1a2a23 | cards |
| `--chalk` | rgba(236,232,218,.12) | hairlines |
| `--flood` / `--flood-2` | #ece8da / #c9c6b8 | text |
| `--mist` | #8e9c93 | secondary text |
| `--sodium` | #f2a93b | bet lines, PAPER, focus |
| `--real` | #5fd394 | REAL money only, W in form |
| club kits | per club (decoration only) | poster duotones |

- Type: Big Shoulders Display 800–900 (display: 120 / 76 / 52 / 34 / 26) and Manrope 400–700 (text: 15 / 13 / 12).
- Spacing: 8-pt scale, with 48px page gutters (14px on mobile) and 72px between sections.
- Radius: pill 999, card 20–22, poster 32. Easing: cubic-bezier(.23,1,.32,1).

**Defaults rejected:** a table-first dashboard, neon on black, tracked all-caps eyebrows, and a 1X2 pick as the hero.
**Best for:** an owner who wants to browse and come back. **Risk:** density. With 12 fixtures you scroll a rail rather than scanning a list.

The data is a frozen snapshot of the live API (`../../data/snapshot.json`, 2026-12-07 16:28 CET). Countdowns and ages tick from that moment.
