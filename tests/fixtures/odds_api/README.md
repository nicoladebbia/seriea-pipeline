# The Odds API specimen

`event_envelope.json` is a **real** Odds API event envelope, not a hand-written
mock. Provenance: extracted 2026-07-16 from `data/cache/odds_totals_69392f7a4131.json`,
a bulk `/odds` response this codebase fetched and cached itself (Serie A,
2026-04-17 Sassuolo v Como). Its 25-bookmaker `bookmakers` array was stripped —
that is the **only** edit, and stripping it is what turns the `/odds` envelope
into the `/events` shape.

It exists because the Odds API key is deactivated for the off-season
(`DEACTIVATED_KEY`, HTTP 401), so `fetch_upcoming_matches` could not be built or
tested against a live call. This is the closest thing to a live specimen
available, and it pins every field the parser reads.

## What it establishes

`tests/test_fetch_upcoming_matches.py` maps this record through the real
`_event_to_match` and asserts the output. That makes the parser's schema claim
tested against genuine API data rather than asserted.

The four fields the parser depends on — `id`, `home_team`, `away_team`,
`commence_time` — are confirmed twice: here, and by the working consumer at
`odds_fetcher.py:776-783` that already extracts the same four from `/events`.

## What it does NOT establish

That live `/events` matches this envelope. It should — `/events` is this minus
`bookmakers` — but that is unconfirmed until the key is reactivated and real
fixtures exist (mid-August). See AUGUST_RUNBOOK.md.

Re-capture from a live `/events` call once the key is active, rather than
hand-editing this file.


## The whole-number player lines (`event_player_sot_whole_lines_20261213.json`)

A real cut, not a mock: the four events of `data/odds_snapshots/pick_markets_*.json.gz`
(13 and 14 December 2026) in which both William Hill and 1xBet price
`player_shots_on_target`, with those two books and that one market only, every outcome as the
feed returned it. William Hill quotes the line at 0.5, 1.0, 2.0 and 3.0; 1xBet at 0.5, 1.5, 2.5,
3.5.

It is the evidence behind `picks.WHOLE_LINE_MEANS` (William Hill's "Over 1.0" is the model's
Over 1.5, "Over 2.0" its Over 2.5, "Over 3.0" is not mapped): `tests/test_picks.py` takes the
three readings of a whole line again from this file, and `tests/test_priced_rows.py` prices
Lazio v Roma from it. Four matches, one book: cut it again from newer snapshots before adding a
book or a market to the table.
