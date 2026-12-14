"""Pick engine: one line for EVERY upcoming Serie A match, every market priced.

Decision (2026-09-05, Nicola): "Pick every match, real money only on VALUE".

Three labels, one rule each:
  VALUE   the betting engine's own verdict (a selected bet in the unified slip,
          or a morning candidate that commits at T-30). Read from the slip,
          never recomputed here — shrinkage and bands live in
          betting_unified.py.
  LEAN    the best positive-edge angle across every market the system prices
          (ensemble 1x2, O/U blend, Poisson artifact, goal-process simulator,
          player floors incl. goalscorer/assists) against a REAL bookmaker
          price, with 0 < edge <= MAX_EDGE_PCT. Paper-journaled at a flat
          stake in its own journal (PICKS_JOURNAL_PATH) on the T-30 timing, so
          each market builds the CLV/ROI record it needs to earn real stakes
          the way O/U 1.5 did. Never money.
  NO_EDGE the most probable priced outcome, shown with its price and why it is
          not a bet (market already prices it, or the only edges are above the
          overconfidence cap).

Prices come from three artifacts: odds_full.json (h2h, totals), odds_extra_
markets.json (btts, double chance, DNB, alt totals) and pick_markets_raw.json
(per-event first-half, HT/FT, correct score and the eight player-prop markets;
scripts/data/odds_fetcher.fetch_pick_markets). Model rows come from
web/match_markets.build_match_markets — the same list the prediction page
shows, so a pick here is always a row the reader can see there.

Grading: settle_picks() grades what the data can grade — full-time markets from
the settlement results, first-half markets from data/parsed/goal_timeline.parquet,
player props from player_match_stats.parquet — and leaves the rest pending
with one summary line, never a warning per bet.
"""
from __future__ import annotations

import json
import logging
import unicodedata
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Any

from config.settings import DATA_DIR
from config.settings import UPCOMING_DIR as UPCOMING

log = logging.getLogger(__name__)

PICKS_FILE = UPCOMING / "picks.json"
PICKS_JOURNAL_PATH = DATA_DIR / "betting" / "picks_journal.json"
PICK_MARKETS_RAW = UPCOMING / "pick_markets_raw.json"
GOAL_TIMELINE = DATA_DIR / "parsed" / "goal_timeline.parquet"
PMS_PATH = DATA_DIR / "external" / "sofascore" / "player_match_stats.parquet"

LABEL_VALUE, LABEL_LEAN, LABEL_NO_EDGE = "VALUE", "LEAN", "NO_EDGE"
MIN_ODDS = 1.10            # below this the price carries no information
OVERCONFIDENCE_CAP = 12.0  # = bet_journal.MAX_EDGE_PCT; >10% edge ran 38% WR live
PICK_JOURNAL_WINDOW_H = 3.0  # journal a LEAN only inside the T-30 timing window
LIVE_PICK_SOURCE = "the-odds-api.com"  # the only writer of pick_markets_raw.json (odds_fetcher.fetch_pick_markets)
MIN_STAT_ROWS_FOR_DNP = 22   # a match's player stats are "in" when both XIs (≥22 rows) are on disk
MIN_PROB_PCT = 20.0        # a "+9% edge" on a 3% event is inside the model's own error
_TIER_RANK = {"A": 0, "B": 1, "C": 2}
# "Insolite": every priced family outside the mainstream match markets. Shown
# per match in their own slot so a player prop or a first-half angle is visible
# even when a plain 1x2 / totals row wins the headline.
_MAIN_BET_TYPES = {"1x2 finale", "Under/over", "Doppia chance", "Goal", "Draw no bet", "Handicap asiatico"}

# ---------------------------------------------------------------------------
# Model row -> price key. A row with no entry here is shown but never priced
# (Vince o quasi, Minuti, Multi goal, rare events: no market on this feed).
# ---------------------------------------------------------------------------
_H2H_SEL = {"1": "home", "X": "draw", "2": "away"}
_PLAYER_BET_TYPES = {
    "Tiri totali del giocatore": "player_shots",
    "Tiri in porta": "player_shots_on_target",
    "Giocatore marcatore": "player_goal_scorer_anytime",
    "Assist giocatore": "player_assists",
}

# A player line quoted at a WHOLE number, per (bookmaker, market): the model's .5
# line it is the same bet as. Only what the prices themselves settle is listed;
# a whole-number line with no entry here keeps its own key, which no model row
# maps to, so it is never priced (and `grade`'s refund-on-the-line never meets it).
#
# William Hill, shots on target, Over (the only book and market that does it in
# the archive: data/odds_snapshots/pick_markets_*.json.gz, 2026-12-13/14, four
# events, 114 players it prices beside 1xBet's .5 ladder; the cut is
# tests/fixtures/odds_api/event_player_sot_whole_lines_20261213.json). Its ladder
# is 0.5, 1.0, 2.0, 3.0. Three readings of "Over N" and what each predicts:
#   "N or more" (= Over N-0.5): no. It quotes 0.5 AND 1.0 for the same player at
#     prices never closer than 1.52x, and its 1.0 pays e^1.04 of 1xBet's Over 0.5.
#   "more than N, stake back on exactly N": no for 1.0. On the 26 players it has
#     at Over 0.5 <= 1.60 (where the readings come apart; the two books' Over 0.5
#     agree there within 2%, sd 7%), William Hill pays e^0.47 (60%) MORE than that
#     bet is worth on 1xBet's own ladder (1 + P(0) / P(2+)): no book pays that.
#   "more than N" (= Over N+0.5): yes for 1.0 (William Hill 1.0 against 1xBet
#     Over 1.5: +4%, sd 17%) and for 2.0 (against Over 2.5: -5%, sd 25%, where the
#     refund reading would have it pay 19% over fair).
# 3.0 pays 31% UNDER 1xBet's Over 3.5 and 23% under the refund price: the prices
# do not say which bet it is. Left out, with every other book and market.
# tests/test_picks.py takes every number here again from the cut.
WHOLE_LINE_MEANS: dict[tuple[str, str], dict[float, float]] = {
    ("William Hill", "player_shots_on_target"): {1.0: 1.5, 2.0: 2.5},
}


def _deaccent(s: str) -> str:
    n = unicodedata.normalize("NFD", s or "")
    return "".join(c for c in n if not unicodedata.combining(c)).lower()


def _tokens(name: str) -> tuple[str, ...]:
    return tuple(t for t in _deaccent(name).replace("-", " ").replace(".", " ").split() if t)


def _ou_parts(selection: str) -> tuple[str, float] | None:
    parts = (selection or "").split()
    if len(parts) != 2 or parts[0] not in ("Over", "Under"):
        return None
    try:
        return parts[0].lower(), float(parts[1])
    except ValueError:
        return None


def _ah_parts(selection: str) -> tuple[str, float] | None:
    """('home' | 'away', the side's own handicap) of an Asian handicap row
    ("Casa -1.5", "Ospite +0.5"), or None."""
    parts = (selection or "").split()
    if len(parts) != 2 or parts[0] not in ("Casa", "Ospite"):
        return None
    try:
        return ("home" if parts[0] == "Casa" else "away"), float(parts[1])
    except ValueError:
        return None


def price_key_for_row(row: dict) -> tuple | None:
    """The price-book key a model row is priced against, or None."""
    bt, sel = row.get("bet_type"), row.get("selection")
    if bt == "1x2 finale" and sel in _H2H_SEL:
        return ("h2h", _H2H_SEL[sel], None, None)
    if bt == "Draw no bet" and sel in ("1", "2"):
        return ("draw_no_bet", _H2H_SEL[sel], None, None)
    if bt == "Handicap asiatico":
        ah = _ah_parts(sel)
        return ("spreads", ah[0], ah[1], None) if ah else None
    if bt == "1° tempo 1x2" and sel in _H2H_SEL:
        return ("h2h_h1", _H2H_SEL[sel], None, None)
    if bt == "Under/over":
        ou = _ou_parts(sel)
        return ("totals", ou[0], ou[1], None) if ou else None
    if bt == "1° tempo under/over":
        ou = _ou_parts(sel)
        return ("totals_h1", ou[0], ou[1], None) if ou else None
    if bt == "Doppia chance" and sel in ("1X", "X2", "12"):
        return ("double_chance", sel, None, None)
    if bt == "Goal" and sel in ("Sì", "No"):
        return ("btts", "yes" if sel == "Sì" else "no", None, None)
    if bt == "Goal 1° tempo" and sel in ("Sì", "No"):
        return ("btts_h1", "yes" if sel == "Sì" else "no", None, None)
    if bt == "Doppia chance 1° tempo" and sel in ("1X", "X2", "12"):
        return ("double_chance_h1", sel, None, None)
    if bt == "Risultato esatto":
        return ("correct_score", sel, None, None)
    if bt == "Primo tempo / Finale":
        return ("halftime_fulltime", sel, None, None)
    mk = _PLAYER_BET_TYPES.get(bt)
    if mk and row.get("player"):
        player = _deaccent(row["player"])
        if mk in ("player_goal_scorer_anytime",):
            return (mk, "yes", None, player)
        if mk == "player_assists":
            return (mk, "over", 0.5, player)
        ou = _ou_parts(sel)
        return (mk, ou[0], ou[1], player) if ou else None
    return None


def side_and_line(market_key: str | None, selection: str | None) -> tuple[str, float] | None:
    """('over' | 'under' | 'home' | 'away', the line) of a row that sits on a
    ladder of lines, or None. The pick journal stores it (``extra.side`` /
    ``extra.line``) and the grader reads it back."""
    if market_key == "player_assists":
        return ("over", 0.5)
    if market_key == "spreads":
        return _ah_parts(selection or "")
    return _ou_parts(selection or "")


def outcome_family(market_key: str | None, selection: str | None, player: str | None) -> tuple:
    """The lines of one count in one direction are ONE outcome looked at through
    several thresholds: a player's shots over 0.5 / 1.5 / 2.5, the match's goals
    over 1.5 / 2.5, the home side at -0.5 / -1.5. They win and lose together, so
    the paper journal takes one line of a family and the priced-row record's
    report counts a family once. A row on no ladder is its own family."""
    parts = side_and_line(market_key, selection)
    who = _deaccent(player or "")
    return (market_key, who, parts[0]) if parts else (market_key, who, selection)


# ---------------------------------------------------------------------------
# Price book
# ---------------------------------------------------------------------------
def _entry(prices: list[tuple[float, str]]) -> dict | None:
    prices = [(float(o), b) for o, b in prices if o and float(o) > 1.0]
    if not prices:
        return None
    best = max(prices)
    return {"odds": round(best[0], 3), "book": best[1], "avg": round(mean(o for o, _ in prices), 3),
            "n_books": len(prices)}


def _match_player(sofa_name: str, feed_names: list[str]) -> str | None:
    """Feed name for a Sofascore name: exact (accent-folded), then the
    Sofascore tokens as a subset of the feed tokens ('Gonçalo Ramos' ->
    'Goncalo Matias Ramos'), then unique surname + first initial. None on miss
    or ambiguity — a wrong player is worse than no price."""
    st = _tokens(sofa_name)
    if not st:
        return None
    ft = {f: _tokens(f) for f in feed_names}
    exact = [f for f, t in ft.items() if t == st]
    if len(exact) == 1:
        return exact[0]
    sub = [f for f, t in ft.items() if set(st) <= set(t)]
    if len(sub) == 1:
        return sub[0]
    loose = [f for f, t in ft.items() if t and t[-1] == st[-1] and t[0][:1] == st[0][:1]]
    return loose[0] if len(loose) == 1 else None


def build_price_book(odds_match: dict | None, extra_match: dict | None,
                     pick_event: dict | None, *, extra_stamp: dict | None = None) -> dict[tuple, dict]:
    """Every real price for one match keyed (market, selection, point, player).

    Each entry carries ``source`` and ``priced_at``: who published the price
    and when THEY sampled it. The bulk odds row holds its own; the per-event
    extras file holds one for the file (``extra_stamp``, see ``_extra_stamp``);
    a per-event capture is the Odds API's at its ``fetched_at``. A price with
    no stamp is kept and shown, and is never one a bet could be taken at
    (``journal_lean``).
    """
    book = _unstamped_price_book(odds_match, extra_match, pick_event)
    om, stamp = odds_match or {}, extra_stamp or {}
    bulk = {"source": om.get("source"), "priced_at": om.get("priced_at")}
    extras = {"source": stamp.get("source"), "priced_at": stamp.get("priced_at")}
    event = {"source": LIVE_PICK_SOURCE, "priced_at": (pick_event or {}).get("fetched_at")}
    for entry in book.values():
        origin = entry.pop("_from")
        entry.update(bulk if origin == "bulk" else extras if origin == "extras" else event)
    return book


def _extra_stamp(extra_file: dict | None, match_key: str | None = None) -> dict:
    """Source and sampling time of one match's lines in the per-event extras
    file. Its ``source`` reads "the-odds-api.com (per-event endpoint)": the host
    is the source. A lean capture keeps another slot's rows for up to the cache
    window (``captured``: match -> when its lines were bought), so a match's
    stamp is the OLDER of its own and the file's: the file's alone would date a
    kept row by a later capture it was not part of."""
    from scripts.utils.match_timing import to_utc
    raw = extra_file or {}
    source = str(raw.get("source") or "").split(" ")[0] or None
    priced_at = raw.get("priced_at") or raw.get("fetched_at")
    own = (raw.get("captured") or {}).get(match_key) if match_key else None
    if own:
        own_at, file_at = to_utc(own), to_utc(priced_at)
        if file_at is None or (own_at is not None and own_at < file_at):
            priced_at = own
    return {"source": source, "priced_at": priced_at}


def _unstamped_price_book(odds_match: dict | None, extra_match: dict | None,
                          pick_event: dict | None) -> dict[tuple, dict]:
    """The prices, each tagged ``_from`` bulk / extras / event for ``build_price_book``."""
    book: dict[tuple, dict] = {}
    om = odds_match or {}
    h2h = om.get("h2h") or {}
    n = int(h2h.get("bookmakers_count") or 0)
    for sel in ("home", "draw", "away"):
        o = h2h.get(f"best_{sel}")
        if o and n:
            book[("h2h", sel, None, None)] = {"odds": float(o), "book": "best of market",
                                              "avg": h2h.get(sel), "n_books": n, "_from": "bulk"}
    for t in om.get("totals") or []:
        try:
            line = float(t.get("line"))
        except (TypeError, ValueError):
            continue
        nb = int(t.get("bookmakers_count") or 0)
        for side in ("over", "under"):
            o = t.get(f"best_{side}")
            if o and nb:
                book[("totals", side, line, None)] = {"odds": float(o), "book": "best of market",
                                                      "avg": t.get(side), "n_books": nb, "_from": "bulk"}
    xm = extra_match or {}
    for line_s, t in (xm.get("alternate_totals") or {}).items():
        try:
            line = float(line_s)
        except (TypeError, ValueError):
            continue
        nb = int(t.get("bookmakers_count") or 0)
        for side in ("over", "under"):
            o = t.get(f"best_{side}")
            if o and nb and ("totals", side, line, None) not in book:
                book[("totals", side, line, None)] = {"odds": float(o), "book": "best of market",
                                                      "avg": t.get(side), "n_books": nb, "_from": "extras"}
    bt = xm.get("btts") or {}
    for sel in ("yes", "no"):
        o = bt.get(f"best_{sel}")
        if o:
            book[("btts", sel, None, None)] = {"odds": float(o), "book": "best of market",
                                               "avg": bt.get(sel), "n_books": int(bt.get("bookmakers_count") or 1),
                                               "_from": "extras"}
    dnb = xm.get("draw_no_bet") or {}
    for sel in ("home", "away"):
        o = dnb.get(f"best_{sel}")
        if o:
            book[("draw_no_bet", sel, None, None)] = {"odds": float(o), "book": "best of market",
                                                      "avg": dnb.get(sel), "n_books": int(dnb.get("bookmakers_count") or 1),
                                                      "_from": "extras"}
    for sel, d in (xm.get("double_chance") or {}).items():
        o = (d or {}).get("best")
        if o:
            book[("double_chance", sel, None, None)] = {"odds": float(o), "book": "best of market",
                                                        "avg": d.get("avg"), "n_books": int(d.get("bookmakers_count") or 1),
                                                        "_from": "extras"}
    if pick_event:
        home_raw, away_raw = pick_event.get("home_raw", ""), pick_event.get("away_raw", "")
        side_of = {home_raw: "home", away_raw: "away", "Draw": "draw"}
        letter_of = {home_raw: "H", away_raw: "A", "Draw": "D"}
        # specimen 2026-09-05 (Roma vs Atalanta): 'AS Roma or Draw', 'Atalanta BC
        # or Draw', 'AS Roma or Atalanta BC' — the bookmaker's own team strings
        dc_of = {f"{home_raw} or Draw": "1X", f"{away_raw} or Draw": "X2",
                 f"{home_raw} or {away_raw}": "12", f"{away_raw} or {home_raw}": "12"}
        raw: dict[tuple, list[tuple[float, str]]] = {}
        for bm in pick_event.get("bookmakers") or []:
            title = bm.get("title", "?")
            for m in bm.get("markets") or []:
                mk = m.get("key")
                for o in m.get("outcomes") or []:
                    name, desc, point, price = o.get("name"), o.get("description"), o.get("point"), o.get("price")
                    key = None
                    if mk == "h2h_h1" and name in side_of:
                        key = (mk, side_of[name], None, None)
                    elif mk == "totals_h1" and name in ("Over", "Under") and point is not None:
                        key = (mk, name.lower(), float(point), None)
                    elif mk in ("btts", "btts_h1") and name in ("Yes", "No"):
                        key = (mk, name.lower(), None, None)
                    elif mk in ("double_chance", "double_chance_h1") and name in dc_of:
                        key = (mk, dc_of[name], None, None)
                    elif mk == "draw_no_bet" and name in (home_raw, away_raw):
                        key = (mk, side_of[name], None, None)
                    elif mk in ("spreads", "alternate_spreads") and name in (home_raw, away_raw) and point is not None:
                        # one book key for the main line and the alternates: the line is in the key
                        key = ("spreads", side_of[name], float(point), None)
                    elif mk == "halftime_fulltime" and name and "/" in name:
                        a, b = name.split("/", 1)
                        if a in letter_of and b in letter_of:
                            key = (mk, f"{letter_of[a]}/{letter_of[b]}", None, None)
                    elif mk == "correct_score" and name and "|" in name:
                        goals = {}
                        for part in name.split("|"):
                            team, _, g = part.rpartition(":")
                            if team in (home_raw, away_raw) and g.isdigit():
                                goals[team] = int(g)
                        if len(goals) == 2:
                            key = (mk, f"{goals[home_raw]}-{goals[away_raw]}", None, None)
                    elif mk and mk.startswith("player_") and desc:
                        if name == "Yes":
                            key = (mk, "yes", None, _deaccent(desc))
                        elif name in ("Over", "Under") and point is not None:
                            player_line = float(point)
                            if name == "Over":  # a whole-number line the prices settle the meaning of
                                player_line = WHOLE_LINE_MEANS.get((title, mk), {}).get(player_line, player_line)
                            key = (mk, name.lower(), player_line, _deaccent(desc))
                    if key is not None:
                        raw.setdefault(key, []).append((price, title))
        for key, prices in raw.items():
            e = _entry(prices)
            if e:
                book[key] = {**e, "_from": "event"}
    return book


def _feed_players(book: dict[tuple, dict]) -> dict[str, list[str]]:
    out: dict[str, set[str]] = {}
    for mk, _sel, _pt, player in book:
        if player:
            out.setdefault(mk, set()).add(player)
    return {mk: sorted(v) for mk, v in out.items()}


# ---------------------------------------------------------------------------
# Candidates and labels
# ---------------------------------------------------------------------------
def book_key_for_row(row: dict, feed: dict[str, list[str]]) -> tuple | None:
    """The key a row is priced under in ONE price book: ``price_key_for_row``
    with the player's name as that book's feed spells it (``feed`` =
    ``_feed_players(book)``). None when the row has no market on the feed or the
    feed's names do not settle who the player is."""
    key = price_key_for_row(row)
    if key is None or not key[3]:
        return key
    feed_name = _match_player(row["player"], feed.get(key[0]) or [])
    return None if feed_name is None else (key[0], key[1], key[2], feed_name)


def annotate_rows(rows: list[dict], book: dict[tuple, dict]) -> int:
    """Attach the real price (odds, book, n_books, implied, edge) IN PLACE to
    every row that has one; returns how many were priced. Player names are
    matched per market against the feed's own list."""
    feed = _feed_players(book)
    n = 0
    for r in rows:
        key = book_key_for_row(r, feed)
        if key is None:
            continue
        mk = key[0]
        e = book.get(key)
        if not e or e["odds"] < MIN_ODDS:
            continue
        p = (r.get("probability_pct") or 0) / 100.0
        if p <= 0:
            continue
        # a refund (draw no bet, a whole Asian line) returns the stake: the
        # expected return is p x odds + push, not p x odds
        push = (r.get("push_pct") or 0) / 100.0
        r.update({"market_key": mk, "odds": e["odds"], "book": e["book"], "n_books": e["n_books"],
                  "implied_pct": round(100.0 / e["odds"], 1),
                  "edge_pct": round((p * e["odds"] + push - 1) * 100, 1),
                  "price_source": e.get("source"), "priced_at": e.get("priced_at")})
        n += 1
    return n


def price_rows(rows: list[dict], book: dict[tuple, dict]) -> list[dict]:
    """Copies of the rows that carry a price (see annotate_rows)."""
    rows = [dict(r) for r in rows]
    annotate_rows(rows, book)
    return [r for r in rows if r.get("odds") is not None]


def match_price_book(match_key: str, league: str = "serie_a") -> dict[tuple, dict]:
    """The price book for one match from the three odds artifacts on disk."""
    odds_file = "odds_full.json" if league == "serie_a" else f"odds_full_{league}.json"
    odds = (_read(UPCOMING / odds_file, {}) or {}).get("matches", {})
    extra_file = _read(UPCOMING / "odds_extra_markets.json", {}) or {}
    ev = _pick_event_for(_read(PICK_MARKETS_RAW, {}), match_key)
    return build_price_book(odds.get(match_key), (extra_file.get("matches") or {}).get(match_key), ev,
                            extra_stamp=_extra_stamp(extra_file, match_key))


def attach_prices(match_key: str, payload: dict, league: str = "serie_a") -> dict:
    """For the prediction page: price every market/player row of a
    build_match_markets payload in place, then serve the pick line AND the
    staked shortlist from ONE ranking of those rows.

    The line is rebuilt here from the live prices rather than copied out of
    PICKS_FILE. That file is a snapshot taken when the slate last ran, and
    reading it while the grid below priced the same rows live gave the page two
    edges for one bet (+8.6% in the banner, +9.8% in the grid, 2026-09-08).
    Only the provenance a live rebuild cannot know — when the slate ran, whether
    the LEAN was paper-journaled — is carried over from the file.
    """
    from scripts.betting.bankroll_loader import compute_current_bankroll, load_bankroll_config
    from scripts.betting.betting_unified import BettingConfig, _league_betting_enabled

    book = match_price_book(match_key, league)
    # copies: simulator rows come from goal_process._SERVED_CACHE and are shared
    # across requests — pricing must never write into them
    payload["markets"] = [dict(r) for r in payload.get("markets") or []]
    payload["players"] = [dict(r) for r in payload.get("players") or []]
    n = annotate_rows(payload["markets"], book) + annotate_rows(payload["players"], book)
    payload["n_priced"] = n

    cfg = BettingConfig.for_league(league)
    band = (cfg.min_edge_pct, cfg.max_edge_pct)
    try:
        betting_enabled = _league_betting_enabled(league)
    except Exception:  # noqa: BLE001 - fail closed: an unreadable gate stakes nothing
        betting_enabled = False
    slip = _read(UPCOMING / "unified_bet_slip.json", {}) or {}
    candidates = _read(UPCOMING / "betting_candidates.json", {}) or {}
    try:
        from scripts.betting.market_promotion import load_state
        promo_state = load_state()
    except Exception:  # noqa: BLE001 - the shortlist degrades to paper, never 500s
        promo_state = {"markets": {}}
    # The stake is sized against AVAILABLE capital, not the balance — the two
    # differ by whatever is on open bets, and the sidebar shows the balance
    # (EUR 1029.02 there against EUR 1004 here, 2026-09-08). Carry both so the
    # page can say which number it divided by.
    try:
        info = compute_current_bankroll(load_bankroll_config())
        bankroll = float(info.get("available_balance") or 0.0)
        pending = float(info.get("pending_stakes") or 0.0)
    except Exception:  # noqa: BLE001
        bankroll, pending = 0.0, 0.0

    rows = payload["markets"] + payload["players"]
    stamp_money(rows, promo_state)
    priced = rank_candidates(price_rows(rows, book), band)
    payload["pick"] = build_match_pick(match_key, rows, book, slip=slip, candidates=candidates,
                                       band=band, priced=priced)
    slate = _read(PICKS_FILE, {}) or {}
    stored = next((p for p in slate.get("picks") or [] if p.get("match") == match_key), None)
    day = (stored or {}).get("date") or str(payload.get("kickoff_utc") or "")[:10]
    held = _journaled_families(match_key, day) if day else {}
    payload["pick"]["paper"] = [_paper_view(c) for c in paper_candidates(payload["pick"], priced, held)]
    payload["shortlist"] = build_shortlist(priced, match_key=match_key, slip=slip, cfg=cfg,
                                           promo_state=promo_state, bankroll=bankroll,
                                           betting_enabled=betting_enabled,
                                           kickoff=payload.get("kickoff_utc"))
    payload["shortlist"]["band"] = [band[0], OVERCONFIDENCE_CAP]
    payload["shortlist"]["pending_stakes"] = round(pending, 2)
    if stored is not None:
        payload["pick"]["generated_at"] = slate.get("generated_at")
        for k in ("journaled_bet_id", "prices_fetched_at"):
            payload["pick"][k] = stored.get(k)
    return payload


def row_money(row: dict, promo_state: dict | None) -> str | None:
    """Whose money a row's bet would be, as the gates stand: ``display`` (the
    1X2, never a bet), ``engine`` (an O/U bet line: the betting engine and its
    stake gate decide, shown in the match's money block), ``real`` (a market
    the promotion gate has promoted), ``paper`` (a priced row of any other
    market: the pick engine's practice book), None (no price: nothing to take)."""
    if row.get("bet_type") == "1x2 finale":
        return "display"
    if row.get("bet_type") == "Under/over" and row.get("bet_line") and str(row.get("selection", "")).startswith("Over"):
        return "engine"
    mk = row.get("market_key")
    if not mk:
        return None
    status = (((promo_state or {}).get("markets") or {}).get(mk) or {}).get("status")
    return "real" if status == "promoted" else "paper"


def stamp_money(rows: list[dict], promo_state: dict | None, now: datetime | None = None) -> None:
    """IN PLACE: ``money`` (``row_money``) on every row, and on a priced row
    ``takeable`` / ``why_not`` (``price_is_takeable``: the same rule that keeps
    an old or sampled price out of the record that promotes a market)."""
    from scripts.betting.betting_unified import price_is_takeable
    now = now or datetime.now(UTC)
    for r in rows:
        if r.get("odds") is not None:
            ok, why = price_is_takeable(str(r.get("priced_at") or ""), now, str(r.get("price_source") or ""))
            r["takeable"], r["why_not"] = ok, (why or None)
        r["money"] = row_money(r, promo_state)


def _sel_text(c: dict) -> str:
    return f"{c['player']} {c['selection']}" if c.get("player") else c["selection"]


def rank_candidates(cands: list[dict], band: tuple[float, float]) -> list[dict]:
    """Credible first: inside the band, then tier (A measured > B label > C
    base rate), then a multi-book price over a single book, then edge.
    Long shots (p < MIN_PROB_PCT) and edges above the cap are flagged and
    sink: with 40+ priced rows per match the largest edge is a max over
    noise, so the headline must be the most MEASURED angle, not the biggest."""
    lo, _hi = band
    for c in cands:
        c["overconfident"] = c["edge_pct"] > OVERCONFIDENCE_CAP
        c["longshot"] = (c.get("probability_pct") or 0) < MIN_PROB_PCT
        c["thin"] = (c.get("n_books") or 0) < 2
        c["in_band"] = lo <= c["edge_pct"] <= OVERCONFIDENCE_CAP and not c["longshot"]
    return sorted(cands, key=rank_key)


def rank_key(c: dict) -> tuple:
    """Where a flagged candidate sorts (see ``rank_candidates``). The one order:
    the priced-row record's "open now" list sorts rows of several matches by it."""
    return (bool(c["overconfident"] or c["longshot"]), not c["in_band"],
            _TIER_RANK.get(c.get("tier"), 3), bool(c["thin"]), -c["edge_pct"])


def _engine_verdict(match_key: str, slip: dict, candidates: dict) -> dict | None:
    for b in slip.get("selected_bets") or []:
        if isinstance(b, dict) and b.get("match") == match_key:
            return {"stage": "selected", **b}
    for c in (candidates.get("candidates") if isinstance(candidates, dict) else None) or []:
        if isinstance(c, dict) and c.get("match") == match_key:
            return {"stage": "candidate", **c}
    return None


def _engine_note(match_key: str, c: dict, slip: dict) -> str | None:
    """When the LEAN is a bet the real engine priced and rejected, say so with
    the engine's reason: its edge (shrunk, Pinnacle de-vigged, per-line band)
    is the one that counts for money; this one is the raw gap."""
    if c.get("bet_type") != "Under/over":
        return None
    for nm in slip.get("near_misses") or []:
        if not isinstance(nm, dict) or nm.get("match") != match_key:
            continue
        if str(nm.get("selection", "")).lower() == str(c.get("selection", "")).lower():
            band = f" (band {nm.get('min_edge')}-{nm.get('max_edge')}%)" if nm.get("min_edge") is not None else ""
            e = nm.get("edge_pct")
            at = f" at {e:+.1f}%" if isinstance(e, int | float) else ""
            return f"engine rejected it: {nm.get('reason')}{at}{band}"
    return None


def _pick_view(c: dict) -> dict:
    return {k: c.get(k) for k in ("group", "bet_type", "selection", "player", "team", "tier", "source",
                                  "probability_pct", "push_pct", "odds", "book", "n_books", "implied_pct",
                                  "edge_pct", "in_band", "thin", "market_key", "engine_note", "price_source", "priced_at",
                                  "lineup", "xi_status", "start_pct", "start_prob")}


# ---------------------------------------------------------------------------
# What money a row can take. The GATE decides; this only reports what it said.
# ---------------------------------------------------------------------------
# Card bet_type -> the market_rules categories betting_unified gates on
# (_get_market_category). A family with no category there is not a market the
# real engine can bet at all, whatever edge the card shows for it.
_RULE_CATEGORY = {
    "Under/over": ("O/U_Over", "O/U_Under"),
    "Doppia chance": ("DC",),
    "Goal": ("BTTS",),
}
# 1x2 is the one family where the engine reads ONE category per SELECTION and
# that category's own enable flag (_get_market_category). Iterating the three
# and taking the first enabled would let an away pick claim the home rule's
# money the day 1X2 is re-enabled for home only — all three are off today, so
# this costs nothing yet and is wrong the moment it does not.
_1X2_CATEGORY = {"1": "1X2", "x": "1X2_Draw", "2": "1X2_Away"}


def real_money_rule(c: dict, cfg: Any) -> dict | None:
    """The market_rules entry that would govern this row as a REAL bet, or None
    when no ENABLED rule covers it. Read live from BettingConfig — a market
    switched off in the engine is switched off here in the same second, and a
    line outside `allowed_lines` (O/U only bets 1.5 and 2.5) is not covered."""
    if c.get("bet_type") == "1x2 finale":
        cat = _1X2_CATEGORY.get(str(c.get("selection") or "").strip().lower())
        cats = (cat,) if cat else ()
    else:
        cats = _RULE_CATEGORY.get(c.get("bet_type")) or ()
    if not cats:
        return None
    ou = _ou_parts(c.get("selection") or "")
    for cat in cats:
        if cat.startswith("O/U"):
            if ou is None or (ou[0] == "under") != (cat == "O/U_Under"):
                continue
        rule = cfg.market_rules.get(cat) or {}
        if not rule.get("enabled"):
            continue
        lines = rule.get("allowed_lines")
        if lines is not None and (ou is None or ou[1] not in lines):
            continue
        return {"category": cat, **rule}
    return None


def _promo_distance(market_key: str | None, promo_state: dict) -> str:
    """How far this paper market is from real stakes, in the gate's own words.
    A market with no row has never had a paper bet settle: 0 of the bar."""
    from scripts.betting.market_promotion import PROMOTION_BAR
    row = ((promo_state or {}).get("markets") or {}).get(market_key or "")
    if not row:
        return f"0/{PROMOTION_BAR['min_settled']} settled"
    return str(row.get("distance") or "at the bar")


def money_state(c: dict, *, slip_bet: dict | None, engine_reason: str | None,
                promo_state: dict, cfg: Any, bankroll: float,
                betting_enabled: bool = True) -> dict:
    """What this row can be staked, and by whose decision. Five states:

      selected  the engine picked this exact bet -> ITS stake, read from the slip
      rejected  the market DOES bet real money but the gate said no on this match
      promoted  market_promotion promoted this paper market -> promoted_stake()
      paper     still building its paper record -> the flat paper stake + distance
      blocked   long shot or edge above the cap -> nothing, whatever the market

    No hypothetical euro figure is ever produced for a market that has not
    earned real stakes: the gate is the product (project CLAUDE.md), and a
    number on the page is the thing that gets acted on.

    `betting_enabled` is the LEAGUE gate (`_league_betting_enabled`), and it
    sits above every real-money branch: on a gated league (EPL) no row can be
    staked whatever its market rule or promotion says. Without it an EPL O/U
    Over 2.5 read "O/U_Over bets real money, but the engine did not select this
    row" — true of the market, false of the league, on a page a reader acts on.
    """
    from scripts.betting.market_promotion import is_promoted, promoted_stake

    p = (c.get("probability_pct") or 0) / 100.0
    odds = c.get("odds")
    if slip_bet is not None:
        eur = slip_bet.get("stake_amount") or slip_bet.get("stake") or 0.0
        return {"kind": "selected", "real": True, "eur": round(float(eur), 2),
                "note": "the engine's own selection — real stake, committed at T-30"}
    if engine_reason:
        return {"kind": "rejected", "real": True, "eur": 0.0, "note": engine_reason}
    if (c.get("edge_pct") or 0) <= 0:
        return {"kind": "no_edge", "real": False, "eur": 0.0,
                "note": f"the market prices it at {c.get('implied_pct')}% against the model's "
                        f"{c.get('probability_pct')}% — nothing to bet at this price"}
    if c.get("overconfident"):
        return {"kind": "blocked", "real": False, "eur": 0.0,
                "note": f"edge above the {OVERCONFIDENCE_CAP:.0f}% cap — model overconfidence, not value"}
    if c.get("longshot"):
        return {"kind": "blocked", "real": False, "eur": 0.0,
                "note": f"model gives it {c.get('probability_pct')}%, under the {MIN_PROB_PCT:.0f}% floor — "
                        "an edge on a rare event is inside the model's own error"}
    rule = real_money_rule(c, cfg) if betting_enabled else None
    if rule is not None:
        return {"kind": "rejected", "real": True, "eur": 0.0,
                "note": f"{rule['category']} bets real money, but the engine did not select this row "
                        f"on this match — its edge is shrunk and de-vigged against Pinnacle, the "
                        f"{c.get('edge_pct')}% here is the raw gap"}
    mk = c.get("market_key")
    if mk and betting_enabled and is_promoted(mk, promo_state):
        eur = promoted_stake(p, float(odds or 0), bankroll)
        return {"kind": "promoted", "real": True, "eur": eur,
                "note": "promoted by its own paper record — real stake at half Kelly"}
    from scripts.betting.betting_unified import PAPER_STAKE
    if not betting_enabled:
        return {"kind": "paper", "real": False, "eur": PAPER_STAKE,
                "note": "paper only: this league is gated for real money — no row here can be staked"}
    return {"kind": "paper", "real": False, "eur": PAPER_STAKE,
            "note": f"paper only: {_promo_distance(mk, promo_state)} toward real stakes"}


def _shortlist_view(c: dict, stake: dict) -> dict:
    return {**_pick_view(c), "overconfident": c.get("overconfident"),
            "longshot": c.get("longshot"), "stake": stake,
            "exotic": c.get("bet_type") not in _MAIN_BET_TYPES}


def build_shortlist(priced: list[dict], *, match_key: str, slip: dict, cfg: Any,
                    promo_state: dict, bankroll: float, betting_enabled: bool = True,
                    kickoff: str | None = None,
                    n_bets: int = 10, n_other: int = 6) -> dict:
    """The ranked answer to "what do I bet, and how much".

    `bets`    every priced row with a positive edge that is neither a long shot
              nor above the cap, in the RANKER's own order (in band > tier >
              multi-book > edge) — not by edge, because with 40+ priced rows the
              biggest number is a max over noise.
    `flagged` positive-edge rows the ranker sank, each with the reason it sank.
    `avoid`   the other half of the question: rows the market prices ABOVE the
              model, biggest disagreement first — the bets that look obvious
              (a 65% "Over 1.5") and are already priced past.
    """
    # A fixture pair repeats every season, so "Napoli vs Bologna" alone is not
    # an identity — the date-blind journal dedup ate every real bet for nine
    # days (2026-09-05). Both dates are compared only when both are known: the
    # slip carries `date`, the payload the odds `commence_time`, and on the
    # live slate they agree (2026-09-13 vs 2026-09-13T16:00:00Z).
    day = (kickoff or "")[:10] or None

    def _same_day(b):
        return not day or not b.get("date") or str(b["date"])[:10] == day

    sel_bets = [b for b in (slip.get("selected_bets") or [])
                if isinstance(b, dict) and b.get("match") == match_key and _same_day(b)]
    misses = [m for m in (slip.get("near_misses") or [])
              if isinstance(m, dict) and m.get("match") == match_key and _same_day(m)]

    def _slip_for(c):
        for b in sel_bets:
            if str(b.get("selection", "")).lower() == str(c.get("selection", "")).lower():
                return b
        return None

    def _reason_for(c):
        for m in misses:
            if str(m.get("selection", "")).lower() == str(c.get("selection", "")).lower():
                # The engine's edge is model-minus-sharp in POINTS, after
                # shrinkage and the Pinnacle de-vig; the card's is EV per unit
                # staked. Same word, two quantities — name the unit or the two
                # numbers on one row look like a bug.
                e, band = m.get("edge_pct"), ""
                if m.get("min_edge") is not None:
                    band = f", its band is {m.get('min_edge')}–{m.get('max_edge')}pp"
                at = f" at {e:+.1f}pp" if isinstance(e, int | float) else ""
                return f"engine rejected it — {m.get('reason')}{at}{band}"
        return None

    def _view(c):
        return _shortlist_view(c, money_state(c, slip_bet=_slip_for(c), engine_reason=_reason_for(c),
                                              promo_state=promo_state, cfg=cfg, bankroll=bankroll,
                                              betting_enabled=betting_enabled))

    positive = [c for c in priced if c["edge_pct"] > 0 and not c["overconfident"] and not c["longshot"]]
    flagged = [c for c in priced if c["edge_pct"] > 0 and (c["overconfident"] or c["longshot"])]
    # `avoid` is ranked by MODEL PROBABILITY, not by how negative the edge is:
    # sorting by edge fills the list with 3% events at -40%, which nobody was
    # going to bet. The useful trap is the outcome that looks obvious — a 65%
    # "Over 1.5" the market already prices at 79%.
    negative = sorted((c for c in priced if c["edge_pct"] <= 0 and not c["longshot"]),
                      key=lambda c: -(c.get("probability_pct") or 0))
    negative += sorted((c for c in priced if c["edge_pct"] <= 0 and c["longshot"]),
                       key=lambda c: c["edge_pct"])
    # The ranker orders by how CREDIBLE an angle is, which is the right order
    # for paper. A bet the gate cleared for real money outranks all of it and
    # must be the first row on the card — sorting is stable, so the ranker's
    # order survives inside each group. (Napoli–Bologna, 2026-09-08: the one
    # bet carrying real money sat fourth, under three paper rows.)
    _MONEY_FIRST = {"selected": 0, "promoted": 1}
    views = [_view(c) for c in positive]
    views.sort(key=lambda b: _MONEY_FIRST.get(b["stake"]["kind"], 2))
    bets, more = views[:n_bets], views[n_bets:]
    real = [b for b in views if b["stake"]["real"] and b["stake"]["eur"] > 0]
    # both sums are over every positive row, not the visible ten: the money line
    # says "on this match", and a paper row pushed into `more` is still one
    paper = [b for b in views if not b["stake"]["real"] and b["stake"]["eur"] > 0]
    return {"bets": bets, "more": more, "n_more": len(more),
            "real_bets": [{"selection": b.get("selection"), "bet_type": b.get("bet_type"),
                           "player": b.get("player"), "odds": b.get("odds"),
                           "eur": b["stake"]["eur"]} for b in real],
            "flagged": [_view(c) for c in flagged[:n_other]],
            "avoid": [_view(c) for c in negative[:n_other]],
            "n_bets": len(positive), "n_flagged": len(flagged), "n_avoid": len(negative),
            "bankroll": round(float(bankroll or 0), 2),
            # the headline answer to "what do I actually put money on": the sum
            # of what the GATE cleared, which on most matches is nothing at all
            "real_eur": round(sum(b["stake"]["eur"] for b in real), 2),
            "real_pct": (round(100.0 * sum(b["stake"]["eur"] for b in real) / bankroll, 2)
                         if bankroll else None),
            "n_real": len(real), "paper_eur": round(sum(b["stake"]["eur"] for b in paper), 2),
            "n_paper": len(paper)}


def build_match_pick(match_key: str, rows: list[dict], book: dict[tuple, dict], *,
                     slip: dict, candidates: dict, band: tuple[float, float],
                     priced: list[dict] | None = None) -> dict:
    """The line for one match: label, headline pick, three alternatives, counts.

    `priced` lets a caller that already ranked the rows pass that list in, so
    the banner and any table beside it are the SAME objects and cannot show
    two different edges for one bet (the prediction page did, 2026-09-08:
    +8.6% in the banner from picks.json against +9.8% live in the grid)."""
    priced = rank_candidates(price_rows(rows, book), band) if priced is None else priced
    verdict = _engine_verdict(match_key, slip, candidates)
    positive = [c for c in priced if c["edge_pct"] > 0 and not c["overconfident"] and not c["longshot"]]
    over = [c for c in priced if c["overconfident"] and not c["longshot"]]
    longshots = [c for c in priced if c["longshot"] and c["edge_pct"] > 0]
    exotic = [c for c in positive if c.get("bet_type") not in _MAIN_BET_TYPES]
    out: dict[str, Any] = {"match": match_key, "n_rows": len(rows), "n_priced": len(priced),
                           "n_positive": len(positive), "n_overconfident": len(over),
                           "n_longshot_edges": len(longshots),
                           "alternatives": [_pick_view(c) for c in positive[:6]],
                           # positive-edge angles outside 1x2 / totals / DC (player props,
                           # first half, HT/FT, first team to score, exact score ...)
                           "exotic": [_pick_view(c) for c in exotic[:3]],
                           "n_exotic_positive": len(exotic)}
    if not exotic:
        # nothing outside the main markets beats its price: show the most
        # probable priced player prop (else any exotic row) with its price, so
        # the reader sees the market is ahead of the model there
        pool = [c for c in priced if c.get("bet_type") not in _MAIN_BET_TYPES and not c["overconfident"]]
        players_first = [c for c in pool if c.get("player")] or pool
        if players_first:
            out["exotic_fallback"] = _pick_view(max(players_first, key=lambda c: c.get("probability_pct") or 0))
    for c in positive[:1]:
        note = _engine_note(match_key, c, slip)
        if note:
            c["engine_note"] = note
    if verdict is not None:
        out["label"] = LABEL_VALUE
        out["stage"] = verdict["stage"]
        out["pick"] = {"bet_type": verdict.get("market"), "selection": verdict.get("selection"),
                       "odds": verdict.get("best_odds") or verdict.get("odds"),
                       "book": verdict.get("best_bookmaker") or verdict.get("bookmaker"),
                       "edge_pct": verdict.get("edge_pct"), "probability_pct": None
                       if verdict.get("model_prob") is None else round(float(verdict["model_prob"]) * 100, 1),
                       "stake": verdict.get("stake_amount") or verdict.get("stake"), "tier": "engine"}
        out["reason"] = ("the betting engine's own selection: real stake, committed at T-30"
                         if verdict["stage"] == "selected" else
                         "morning candidate: the engine commits it at T-30 if the price holds")
        # a LEAN can ride alongside the real bet as the paper record, but never
        # the same bet twice (the real journal already holds it)
        vsel = str(verdict.get("selection") or "").lower()
        other = [c for c in positive
                 if not (c.get("bet_type") == "Under/over" and str(c.get("selection", "")).lower() == vsel)]
        out["lean"] = _pick_view(other[0]) if other else None
        return out
    if positive:
        best = positive[0]
        out["label"] = LABEL_LEAN
        out["pick"] = _pick_view(best)
        out["reason"] = (f"model {best['probability_pct']}% vs market {best['implied_pct']}% "
                         f"({best['book']}, {best['n_books']} book{'s' if best['n_books'] != 1 else ''}); "
                         + ("edge inside the credible band, paper stake" if best["in_band"] else
                            f"edge below the {band[0]:.0f}% band, paper only")
                         + (f"; {best['engine_note']}" if best.get("engine_note") else ""))
        return out
    out["label"] = LABEL_NO_EDGE
    out["pick"] = None
    if priced:
        top = max(priced, key=lambda c: c.get("probability_pct") or 0)
        out["most_probable"] = _pick_view(top)
        if over and not positive:
            out["reason"] = (f"only edges above the {OVERCONFIDENCE_CAP:.0f}% cap (best "
                             f"{over[0]['edge_pct']:+.1f}%): model overconfidence, not value")
        else:
            out["reason"] = (f"most probable is {_sel_text(top)} at {top['probability_pct']}%, "
                             f"but the market prices it at {top['implied_pct']}% ({top['odds']}): no edge")
    else:
        out["reason"] = "no market price for any row (per-event odds not fetched yet or no lineup)"
    return out


# ---------------------------------------------------------------------------
# Slate
# ---------------------------------------------------------------------------
def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _pick_event_for(store: dict, match_key: str) -> dict | None:
    """The stored per-event prices of a match. The store is keyed by the feed's
    event id and keeps a played match for weeks, and a pairing comes round
    every season: of two events of the same two clubs it is the one that
    kicks off last (the fixture being priced or settled), never the first one
    the file happens to list."""
    fits = [ev for ev in (store.get("events") or {}).values() if f"{ev.get('home')} vs {ev.get('away')}" == match_key]
    if not fits:
        return None
    return max(fits, key=lambda ev: _kickoff(ev.get("commence")) or datetime.min.replace(tzinfo=UTC))


def _taken_before_kickoff(ev: dict | None) -> bool:
    """Whether a stored event's prices were sampled before its match began. One
    that cannot be dated is not a pre-match price."""
    taken, kickoff = _kickoff((ev or {}).get("fetched_at")), _kickoff((ev or {}).get("commence"))
    return bool(taken and kickoff and taken <= kickoff)


def _kickoff(iso: str | None) -> datetime | None:
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def build_picks(league: str = "serie_a", *, journal: bool = False,
                now: datetime | None = None) -> dict:
    """Build the slate (every upcoming match of `league`), write PICKS_FILE,
    and — on the T-30 path only (`journal=True`) — paper-journal each LEAN
    whose kickoff is inside PICK_JOURNAL_WINDOW_H."""
    from scripts.betting.betting_unified import BettingConfig
    from web.match_markets import assemble_market_inputs, build_match_markets

    cfg = BettingConfig()
    band = (cfg.min_edge_pct, cfg.max_edge_pct)
    now = now or datetime.now(UTC)
    pred_file = "predictions.json" if league == "serie_a" else f"predictions_{league}.json"
    preds_raw = _read(UPCOMING / pred_file, {})
    preds = preds_raw.get("predictions", []) if isinstance(preds_raw, dict) else preds_raw
    odds_file = "odds_full.json" if league == "serie_a" else f"odds_full_{league}.json"
    odds = (_read(UPCOMING / odds_file, {}) or {}).get("matches", {})
    extra_file = _read(UPCOMING / "odds_extra_markets.json", {}) or {}
    extra = extra_file.get("matches") or {}
    store = _read(PICK_MARKETS_RAW, {})
    slip = _read(UPCOMING / "unified_bet_slip.json", {}) or {}
    candidates = _read(UPCOMING / "betting_candidates.json", {}) or {}
    today = now.strftime("%Y-%m-%d")
    try:
        from scripts.betting.market_promotion import load_state
        promo_state = load_state()   # which paper markets have earned real stakes
    except Exception:  # noqa: BLE001
        promo_state = {"markets": {}}

    picks, n_journaled = [], 0
    to_record: list[dict] = []   # fixtures inside the T-30 window: every priced row, for the priced-row record
    from scripts.betting.bet_journal import _load_journal
    paper_bets = dict(_load_journal(PICKS_JOURNAL_PATH).get("bets") or {})
    for pred in preds:
        if not isinstance(pred, dict) or pred.get("league", "serie_a") != league:
            continue
        if (pred.get("date") or "9999")[:10] < today:
            continue
        match_key = pred.get("match", "")
        inputs = assemble_market_inputs(match_key, pred=pred, load_json=_read, league=league)
        payload = build_match_markets(match_key, engine_bet=None, **inputs)
        # match rows AND player rows: the first slate priced only "markets" and
        # never saw a player prop (caught by the exotic fallback, 2026-09-05)
        rows = (payload.get("markets") or []) + (payload.get("players") or [])
        om = odds.get(match_key) or {}
        ev = _pick_event_for(store, match_key)
        book = build_price_book(om, extra.get(match_key), ev, extra_stamp=_extra_stamp(extra_file, match_key))
        # ONE ranked list: the line, the paper journal and the priced-row record
        # all read these objects, so no two of them can hold two edges for one bet
        priced = rank_candidates(price_rows(rows, book), band)
        line = build_match_pick(match_key, rows, book, slip=slip, candidates=candidates, band=band, priced=priced)
        ko = _kickoff(om.get("commence_time") or (ev or {}).get("commence"))
        if ko and ko < now:
            # kicked off: the /picks card listed Roma–Atalanta 40 minutes into
            # the match (2026-09-05) because the date filter is day-resolution
            continue
        xi_states = {r.get("lineup") for r in (payload.get("players") or []) if r.get("lineup")}
        line["lineup_state"] = ("confirmed" if xi_states == {"confirmed"} else
                                "predicted" if "predicted" in xi_states else
                                "recent" if xi_states else None)
        line.update({"date": pred.get("date"), "kickoff_utc": ko.isoformat() if ko else None,
                     "league": league, "home_team": pred.get("home_team"), "away_team": pred.get("away_team"),
                     "prices_fetched_at": (ev or {}).get("fetched_at")})
        # what the T-30 run takes on paper for this match, in journal order: the
        # card and the journal read this one list. It knows what an earlier run
        # inside the window already took (a family's line is the first taken),
        # so it never names a line the journal will not hold.
        held = _journaled_families(match_key, pred.get("date") or today, paper_bets)
        paper = paper_candidates(line, priced, held)
        line["paper"] = [_paper_view(c) for c in paper]
        if journal and ko and timedelta(0) <= (ko - now) <= timedelta(hours=PICK_JOURNAL_WINDOW_H):
            to_record.append({"match": match_key, "date": pred.get("date") or today, "kickoff": ko, "league": league,
                              "home_team": pred.get("home_team"), "away_team": pred.get("away_team"),
                              "rows": priced, "book": book})
            # the headline, the best exotic angle AND every other in-band angle
            # build a record: the promotion bar is per MARKET (50 settled), and
            # a market that only ever takes the second slot never reaches it.
            # add_bet dedups match+selection; edges above its cap are rejected there
            ids = []
            real_ids = []
            for cand in paper:
                if cand.get("held"):
                    # an earlier run's line whose price has left the band: it
                    # stands as it was taken, at the price it was taken at
                    if cand["held"] not in ids:
                        ids.append(cand["held"])
                    continue
                bet_id = journal_lean(match_key, pred.get("date") or today, cand, league, placed_at=now)
                if bet_id and bet_id not in ids:
                    ids.append(bet_id)
                    # a market that cleared the promotion bar is ALSO a real
                    # bet, Kelly-sized, linked to this paper entry
                    real_id = _mirror_if_promoted(bet_id, promo_state)
                    if real_id:
                        real_ids.append(real_id)
            if ids:
                n_journaled += len(ids)
                line["journaled_bet_id"] = ids[0]
                line["journaled_bet_ids"] = ids
            if real_ids:
                line["real_bet_ids"] = real_ids
        picks.append(line)

    order = {LABEL_VALUE: 0, LABEL_LEAN: 1, LABEL_NO_EDGE: 2}
    picks.sort(key=lambda p: (p.get("date") or "", order.get(p["label"], 3),
                              -((p.get("pick") or {}).get("edge_pct") or 0)))
    out = {"generated_at": now.isoformat(), "league": league, "band": list(band),
           "overconfidence_cap": OVERCONFIDENCE_CAP,
           "counts": {lab: sum(1 for p in picks if p["label"] == lab) for lab in order},
           "n_journaled": n_journaled, "picks": picks}
    if journal:
        # Every priced row of the fixtures being journaled, kept to be graded
        # (scripts/betting/priced_rows.py). The paper journal above is the
        # record of BETS; this is the record of what was priced. A table that
        # cannot be read or written never costs the journal or the slate: it is
        # said here, in the slate file and by health_check.check_priced_rows.
        try:
            from scripts.betting import priced_rows
            out["priced_rows"] = priced_rows.record(to_record, now=now)
        except Exception as e:  # noqa: BLE001
            log.error("Priced-row record not written: %s", e, exc_info=True)
            out["priced_rows"] = {"error": f"{type(e).__name__}: {e}"}
    from config.settings import atomic_write_json
    atomic_write_json(PICKS_FILE, out)
    log.info("Picks: %d matches (%s), %d paper entries journaled", len(picks),
             ", ".join(f"{v} {k}" for k, v in out["counts"].items()), n_journaled)
    return out


def paper_candidates(line: dict, ranked: list[dict] | None = None,
                     held: dict[tuple, dict] | None = None) -> list[dict]:
    """What a T-30 run would journal on paper for a built line (see
    ``_journal_candidates``): the slate, the match page and the /picks card all
    show this list, so none of them names a paper bet the journal does not take."""
    lean = line.get("pick") if line.get("label") == LABEL_LEAN else line.get("lean")
    return _journal_candidates(line, lean, ranked, held)


def _journal_candidates(line: dict, lean: dict | None, ranked: list[dict] | None = None,
                        held: dict[tuple, dict] | None = None) -> list[dict]:
    """What the T-30 run paper-journals for one match, in order: the headline
    (even below the band — it is what the card shows), the best exotic angle,
    then every other angle INSIDE the credible band. An angle below the band is
    shown, not journaled: the record must be of bets the engine would size, or
    the bar it feeds measures the wrong thing.

    ``ranked`` is the match's whole ranked list (``rank_candidates``). Until
    2026-12-14 only the lists the card displays were read (six alternatives,
    three exotics): a match with twenty in-band player rows journaled the two
    or three that happened to be on the card, about eight prop picks a round,
    and a prop market was years from the bar's 50 settled. Without it, a line
    read back from the slate file answers with its own ``paper`` list (what the
    run that built it took: the T-30 ticket's count asks this way), and a line
    with no such list with the display lists, as before.

    One entry per selection, and ONE line per outcome family, the best-ranked
    (``outcome_family``): a player's shots over 0.5 and over 1.5 are one event
    seen twice, and two rows of it in the record count one result as two.

    ``held``: outcome family -> the line the pick journal already holds for
    this fixture (``_journaled_families``). A match is journaled by two or
    three runs and the price moves between them: the family's line is the
    first one taken. When another line of a held family ranks first now, the
    list names the journal's line in its place (``_the_journals_line``), so it
    never names a line the journal will not hold: the first version filtered
    the journal's writes alone, and the slate, the card and the match page
    listed a bet nobody had taken."""
    if ranked is None and isinstance(line.get("paper"), list):
        return [c for c in line["paper"] if isinstance(c, dict)]
    out: list[dict] = []
    seen: set[tuple] = set()
    families: set[tuple] = set()
    head = [lean, (line.get("exotic") or [None])[0]]
    pool = ranked if ranked is not None else (line.get("alternatives") or []) + (line.get("exotic") or [])
    rest = [c for c in pool if c.get("in_band")]
    priced_as = {_journal_line(c): c for c in reversed(pool)} if held else {}
    for cand in head + rest:
        if not cand or not cand.get("market_key"):
            continue
        family = outcome_family(cand.get("market_key"), cand.get("selection"), cand.get("player"))
        theirs = (held or {}).get(family)
        if theirs is not None and theirs["line"] != _journal_line(cand):
            # an earlier run took another line of this family (the price moved
            # and another threshold ranks first now): the family has its line
            cand = _the_journals_line(priced_as.get(theirs["line"]), theirs)
            if cand is None:
                continue
        key = (cand.get("market_key"), cand.get("selection"), cand.get("player"))
        if key in seen or family in families:
            continue
        seen.add(key)
        families.add(family)
        out.append(cand)
    return out


def _journal_line(cand: dict) -> tuple:
    """(market, selection, folded player): how a line is told from another of
    its family, in a candidate and in a journal row alike."""
    return (cand.get("market_key"), cand.get("selection"), _deaccent(cand.get("player") or ""))


def _the_journals_line(now: dict | None, theirs: dict) -> dict | None:
    """The line the journal holds for a family, as this run names it.

    Still inside the band, it is a candidate like any other and is taken again
    at this run's price (what a second run has always done with a line it still
    selects). Outside it, it stands as taken: the list shows it at the journal's
    own price and the run writes nothing (``held`` = its bet id), or the row of
    a paper bet would be re-priced to a price nobody selected. A line the feed
    no longer prices has no row to show and is left off the list; the journal
    still holds it."""
    if now is None:
        return None
    if now.get("in_band"):
        return now
    odds = theirs.get("odds")
    return {**now, "odds": odds, "book": theirs.get("book"), "edge_pct": theirs.get("edge_pct"),
            "implied_pct": round(100.0 / odds, 1) if isinstance(odds, int | float) and odds > 1 else None,
            "priced_at": theirs.get("priced_at"), "price_source": theirs.get("price_source"),
            "held": theirs["bet_id"]}


def _paper_view(c: dict) -> dict:
    """A paper candidate as the slate keeps it; ``held`` (the journal's bet id)
    only on a line an earlier run took and this one left as it was."""
    view = _pick_view(c)
    if c.get("held"):
        view["held"] = c["held"]
    return view


def _journaled_families(match_key: str, date: str, bets: dict | None = None) -> dict[tuple, dict]:
    """Outcome family -> the line the pick journal already holds for this
    fixture (its clubs AND its day): ``line`` (market, selection, folded
    player), its ``bet_id`` and the price it was taken at. A T-30 run prices
    every fixture inside three hours, so a match is journaled by two or three
    runs; the family's line is the first one taken. ``bets``: the journal's
    rows by id when the caller has read them (a slate build reads once)."""
    from scripts.betting.bet_journal import _load_journal
    if bets is None:
        bets = _load_journal(PICKS_JOURNAL_PATH).get("bets") or {}
    held: dict[tuple, dict] = {}
    for bet_id, bet in bets.items():
        if bet.get("match") != match_key or str(bet.get("date") or "")[:10] != str(date)[:10]:
            continue
        extra = bet.get("extra") or {}
        player = extra.get("player")
        selection = bet.get("selection") or ""
        if player:  # journal_lean wrote "Player Over 0.5"
            selection = selection.replace(f"{player} ", "", 1)
        held.setdefault(outcome_family(bet.get("market"), selection, player), {
            "line": (bet.get("market"), selection, _deaccent(player or "")), "bet_id": bet_id,
            "odds": bet.get("odds"), "book": bet.get("bookmaker"), "edge_pct": bet.get("edge_pct"),
            "priced_at": extra.get("priced_at"), "price_source": extra.get("price_source")})
    return held


def _mirror_if_promoted(picks_bet_id: str, state: dict | None) -> str | None:
    """Real-journal mirror of a paper pick whose market is promoted
    (scripts/betting/market_promotion.py). Reads the paper entry back so the
    real one carries exactly what was journaled. Never raises: a failure here
    must not stop the paper record."""
    try:
        from scripts.betting.bet_journal import _load_journal
        from scripts.betting.market_promotion import is_promoted, journal_promoted
        entry = (_load_journal(PICKS_JOURNAL_PATH).get("bets") or {}).get(picks_bet_id)
        if not entry or entry.get("status") != "pending" or not is_promoted(entry.get("market") or "", state):
            return None
        return journal_promoted(entry, picks_bet_id)
    except Exception as e:  # noqa: BLE001
        log.warning("promoted mirror failed for %s: %s", picks_bet_id, e)
        return None


def journal_lean(match_key: str, date: str, lean: dict, league: str, *, placed_at: datetime) -> str:
    """Flat-stake paper entry in PICKS_JOURNAL_PATH. Selection embeds the
    player so two players' 'Over 0.5' never collide on the journal's
    match+selection dedup; the dedup is scoped to the market too, because
    '1' is both the full-time and the first-half home win and 'Dimarco Over
    0.5' is shots as well as shots on target (found by the fan-out test:
    the full-time 1x2 was blocked as a duplicate of the first-half one)."""
    from scripts.betting.bet_journal import add_bet
    from scripts.betting.betting_unified import PAPER_STAKE, price_is_takeable
    mk = lean.get("market_key")
    ou = side_and_line(mk, lean.get("selection"))
    # The record written here is what promotes a market to real stakes, so each
    # entry says what its price was. With no Odds API capture the slate is
    # priced from the free fixtures file ("best of market" over a sample a day
    # or more old): shown, settled, and not evidence (market_promotion).
    takeable, _why = price_is_takeable(str(lean.get("priced_at") or ""), placed_at, str(lean.get("price_source") or ""))
    return add_bet({
        "match": match_key, "date": date, "league": league,
        "market": lean["market_key"], "selection": _sel_text(lean),
        "bet_type": lean.get("bet_type"), "player": lean.get("player"), "team": lean.get("team"),
        "model_prob": round((lean.get("probability_pct") or 0) / 100.0, 4),
        # implied_pct is 1/odds of the PLACED price: written as sharp_implied_prob
        # it made every paper CLV exactly 0.0 (a fake measurement). CLV for a
        # pick comes from the closing price the grader passes at settle time.
        "sharp_implied_prob": None,
        "edge_pct": lean.get("edge_pct"), "odds": lean.get("odds"), "bookmaker": lean.get("book"),
        "stake": PAPER_STAKE, "confidence": lean.get("tier"), "placed_at": placed_at.isoformat(),
        "pipeline_status": "pick:lean",
        "extra": {"bet_type": lean.get("bet_type"), "player": lean.get("player"), "team": lean.get("team"),
                  "source": lean.get("source"), "tier": lean.get("tier"),
                  "side": (ou[0] if ou else None), "line": (ou[1] if ou else None),
                  # the XI basis at journal time, so the paper record can be split
                  # confirmed vs predicted before any market earns real stakes
                  "lineup": lean.get("lineup"), "start_pct": lean.get("start_pct"),
                  "takeable_price": takeable, "price_source": lean.get("price_source"),
                  "priced_at": lean.get("priced_at")},
    }, journal_path=PICKS_JOURNAL_PATH, dedup_by_market=True)


# ---------------------------------------------------------------------------
# Grading
# ---------------------------------------------------------------------------
_PLAYER_COUNT_COLUMN = {"player_shots": "total_shots", "player_shots_on_target": "shots_on_target",
                        "player_goal_scorer_anytime": "goals", "player_assists": "assists"}


def grade(bet: dict, res: dict | None, h1: tuple[int, int] | None,
          player_row: dict | None) -> tuple[str | None, str | None]:
    """(outcome, what it was graded on) of one pick-engine bet: the outcome as
    ``_grade`` gives it, and beside it the score or the player's count that
    decided it ("2-1", "0-0 / 2-1" for half time / full time, "3" shots, "did
    not play"). (None, None) while it cannot be graded."""
    outcome = _grade(bet, res, h1, player_row)
    if outcome is None:
        return None, None
    mk = bet.get("market") or ""
    if mk.startswith("player_"):
        if (player_row or {}).get("_did_not_play"):
            return outcome, "did not play"
        return outcome, str(int((player_row or {})[_PLAYER_COUNT_COLUMN[mk]]))
    ft = None if res is None else f"{int(res['home_score'])}-{int(res['away_score'])}"
    half = None if h1 is None else f"{h1[0]}-{h1[1]}"
    if mk == "halftime_fulltime":
        return outcome, f"{half} / {ft}"
    return outcome, half if mk in _FIRST_HALF_MARKETS else ft


def _grade(bet: dict, res: dict | None, h1: tuple[int, int] | None,
           player_row: dict | None) -> str | None:
    """'won' / 'lost' / 'push' / 'void' / None (not gradable yet). `res` carries
    the full-time score, `h1` the first-half score, `player_row` the player's
    counts for the match. Side/line come from the entry's `extra`."""
    mk = bet.get("market") or ""
    sel = bet.get("selection") or ""
    ex = bet.get("extra") or {}
    ft = None if res is None else (int(res["home_score"]), int(res["away_score"]))

    def _ou(total: float) -> str | None:
        side, line = ex.get("side"), ex.get("line")
        if side not in ("over", "under") or line is None:
            return None
        if total == line:
            return "push"
        return "won" if ((total > line) == (side == "over")) else "lost"

    def _wdl(score: tuple[int, int]) -> str:
        return "H" if score[0] > score[1] else "A" if score[1] > score[0] else "D"

    sym = {"1": "H", "X": "D", "2": "A"}
    if mk == "h2h" and ft:
        return "won" if _wdl(ft) == sym.get(sel) else "lost"
    if mk == "totals" and ft:
        return _ou(ft[0] + ft[1])
    if mk == "double_chance" and ft:
        return "won" if _wdl(ft) in {"1X": "HD", "X2": "DA", "12": "HA"}.get(sel, "") else "lost"
    if mk == "draw_no_bet" and ft:
        res_ = _wdl(ft)
        return "push" if res_ == "D" else ("won" if res_ == sym.get(sel) else "lost")
    if mk == "spreads" and ft:
        ah = _ah_parts(sel)
        if ah is None:
            return None
        side, line = ah
        diff = (ft[0] - ft[1] if side == "home" else ft[1] - ft[0]) + line
        return "push" if diff == 0 else ("won" if diff > 0 else "lost")
    if mk == "btts" and ft:
        return "won" if (ft[0] > 0 and ft[1] > 0) == (sel == "Sì") else "lost"
    if mk == "correct_score" and ft:
        return "won" if sel == f"{ft[0]}-{ft[1]}" else "lost"
    if mk == "h2h_h1" and h1:
        return "won" if _wdl(h1) == sym.get(sel) else "lost"
    if mk == "totals_h1" and h1:
        return _ou(h1[0] + h1[1])
    if mk == "btts_h1" and h1:
        return "won" if (h1[0] > 0 and h1[1] > 0) == (sel == "Sì") else "lost"
    if mk == "double_chance_h1" and h1:
        return "won" if _wdl(h1) in {"1X": "HD", "X2": "DA", "12": "HA"}.get(sel, "") else "lost"
    if mk == "halftime_fulltime" and h1 and ft:
        return "won" if sel == f"{_wdl(h1)}/{_wdl(ft)}" else "lost"
    if mk.startswith("player_") and player_row is not None:
        col = _PLAYER_COUNT_COLUMN.get(mk)
        if col is None:
            return None
        if player_row.get("_did_not_play"):
            # the match's stats are in and the player has no row (or 0 minutes):
            # he never entered — books void a player prop, so does the paper record
            return "void"
        held = player_row.get(col)
        if held is None or held != held:
            # a count the record does not hold is not a 0: nothing to grade on
            # (it was `int(x or 0)`: a blank read as zero shots, a NaN raised
            # and ended the whole settling run)
            return None
        count = int(held)
        if mk == "player_goal_scorer_anytime":
            return "won" if count >= 1 else "lost"
        return _ou(count)
    return None


_FIRST_HALF_MARKETS = ("h2h_h1", "totals_h1", "btts_h1", "double_chance_h1")
_NOT_PLAYED = ("postponed", "cancelled", "suspended", "walkover")


def _needs_first_half(bet: dict) -> bool:
    mk = bet.get("market") or ""
    return mk in _FIRST_HALF_MARKETS or mk == "halftime_fulltime"


def _first_half_from_espn(league: str, date: str, home: str, away: str) -> tuple[int, int] | None:
    """ESPN's post-match key events as the first-half score. Never raises."""
    try:
        from scripts.data.live_espn import first_half_score
        return first_half_score(league, date, home, away)
    except Exception as e:  # noqa: BLE001 - network / parse trouble -> stays pending
        log.debug("ESPN first-half lookup failed for %s vs %s (%s): %s", home, away, date, e)
        return None


def _first_half_scores() -> dict[str, tuple[int, int]]:
    if not GOAL_TIMELINE.exists():
        return {}
    import pandas as pd
    t = pd.read_parquet(GOAL_TIMELINE, columns=["match_id", "side", "half"])
    h1 = t[t["half"] == 1]
    out: dict[str, tuple[int, int]] = {}
    for mid, g in h1.groupby("match_id"):
        out[str(mid)] = (int((g["side"] == "home").sum()), int((g["side"] == "away").sum()))
    return out


def _timeline_match_ids() -> set[str]:
    """Every match the goal timeline covers: the matches of its goals and those
    of the universe file written beside it (every match with ANY incident row).
    A goalless match has no goal row: read from the timeline alone it was "not
    in the timeline" and its first-half picks stayed pending for good (Cagliari
    v Venezia 0-0 on 2026-12-12, the one first-half pick of 46 never graded)."""
    import pandas as pd
    ids: set[str] = set()
    for path in (GOAL_TIMELINE, GOAL_TIMELINE.with_name("goal_timeline_universe.parquet")):
        if path.exists():
            ids |= set(pd.read_parquet(path, columns=["match_id"])["match_id"].astype(str))
    return ids


class SettlingRun:
    """What ONE settling run knows of the played matches, each read once: the
    results it was handed, the first-half scores (the goal timeline, else
    ESPN's key events for a finished match, asked once per fixture) and the
    player rows. ``graded`` is THE grade of a pick-engine bet: the paper
    journal (``settle_picks``) and the priced-row record
    (``priced_rows.grade_pending``) both ask it, so a row and the bet taken on
    it cannot be graded two ways.

    A bet here is {match, date, league, market, selection, extra: {player,
    side, line}}: a journal entry as it is, or a priced row put in that shape.
    """

    def __init__(self, results: dict[str, dict] | None = None):
        self.results = results or {}
        self._h1_scores: dict[str, tuple[int, int]] | None = None
        self._timeline_ids: set[str] = set()
        self._espn_h1: dict[str, tuple[int, int] | None] = {}
        self._pms: Any = None
        self._squads: dict[tuple[str, str, str], tuple[int, dict[str, list[dict]]]] = {}

    def _first_half(self, bet: dict, res: dict | None, canon: str, home: str, away: str) -> tuple[int, int] | None:
        if self._h1_scores is None:
            self._h1_scores = _first_half_scores()
            self._timeline_ids = set(self._h1_scores) | _timeline_match_ids()
        if canon in self._timeline_ids:
            # the timeline holds the match; no row of it in the first half is 0-0
            return self._h1_scores.get(canon, (0, 0))
        if _needs_first_half(bet) and (res or {}).get("status", "").lower() == "finished":
            # the Sofascore incidents feed stopped at 2026-08-24 (API challenge):
            # without this every first-half pick stayed pending forever
            if canon not in self._espn_h1:
                self._espn_h1[canon] = _first_half_from_espn(bet.get("league") or "serie_a",
                                                             str(bet.get("date") or ""), home, away)
            return self._espn_h1[canon]
        return None

    def _squad_rows(self, date: str, home: str, away: str) -> tuple[int, dict[str, list[dict]]]:
        """(rows on disk for the two clubs that day, those rows by folded name)."""
        key = (date, home, away)
        if key not in self._squads:
            if self._pms is None:
                import pandas as pd
                self._pms = pd.read_parquet(PMS_PATH, columns=["date", "team", "player_name", "goals", "assists",
                                                               "total_shots", "shots_on_target", "minutes"])
            pms = self._pms
            sub = pms[(pms["date"].astype(str) == date) & (pms["team"].isin([home, away]))]
            by_name: dict[str, list[dict]] = {}
            for row in sub.to_dict("records"):
                by_name.setdefault(_deaccent(row.get("player_name") or ""), []).append(row)
            self._squads[key] = (len(sub), by_name)
        return self._squads[key]

    def _player_row(self, bet: dict, home: str, away: str) -> dict | None:
        player = (bet.get("extra") or {}).get("player")
        if not player or not PMS_PATH.exists():
            return None
        on_disk, by_name = self._squad_rows(str(bet.get("date")), home, away)
        hit = by_name.get(_deaccent(player), [])
        if len(hit) == 1:
            row = dict(hit[0])
            if not float(row.get("minutes") or 0):
                row["_did_not_play"] = True
            return row
        if not hit and on_disk >= MIN_STAT_ROWS_FOR_DNP:
            # both squads' stats are on disk and he is not among them:
            # benched and never used (Pašalić, 2026-09-05) -> void, not pending
            return {"_did_not_play": True}
        return None

    def graded(self, bet: dict, *, kept: dict | None = None) -> dict | None:
        """{outcome, actual, score, kickoff} of one bet, or None while it cannot
        be graded: full-time markets need the result, first-half markets the
        first-half score, a player prop the player's row (or both squads' rows
        with him in neither: he never entered, void).

        ``kept``: this bet's own result as the caller holds it from an earlier
        run (the priced rows keep the score they read), used when the run was
        handed none for the bet's fixture. It is this ONE bet's: the results
        are keyed by the two clubs, who meet again next season."""
        from scripts.betting.bet_journal import result_is_for_bet
        match = bet.get("match", "")
        home, _, away = match.partition(" vs ")
        res = self.results.get(match)
        if res is not None and not result_is_for_bet(res, bet.get("date")):
            res = None  # the same pairing on another day
        if res is None:
            res = kept
        canon = f"{bet.get('date')}_{home}_{away}"
        h1 = self._first_half(bet, res, canon, home, away)
        player_row = self._player_row(bet, home, away)
        scored = res if res and res.get("home_score") is not None else None
        if res and (res.get("status") or "").lower() in _NOT_PLAYED:
            outcome, actual = "void", (res.get("status") or "").lower()
        else:
            outcome, actual = grade(bet, scored, h1, player_row)
        if outcome is None:
            return None
        return {"outcome": outcome, "actual": actual,
                "score": None if scored is None else f"{int(scored['home_score'])}-{int(scored['away_score'])}",
                "kickoff": (res or {}).get("commence_time") or None}


def settle_picks(results: dict[str, dict] | None = None) -> dict:
    """Grade pending picks. Full-time markets need `results` (auto_settle's
    completed dict); first-half markets need the goal timeline to hold the
    match; player props need the player's row in player_match_stats. Anything
    else stays pending and is counted once."""
    from scripts.betting.bet_journal import get_pending_bets, settle_bet
    pending = get_pending_bets(journal_path=PICKS_JOURNAL_PATH)
    summary = {"settled": 0, "won": 0, "push": 0, "voided": 0, "pending": len(pending),
               "ungradable": 0}
    if not pending:
        return summary
    run = SettlingRun(results)
    for bet in pending:
        verdict = run.graded(bet)
        if verdict is None:
            summary["ungradable"] += 1
            continue
        outcome, score, kickoff = verdict["outcome"], verdict["score"], verdict["kickoff"]
        stake = float(bet.get("stake") or 0)
        odds = float(bet.get("odds") or 0)
        profit = {"won": round(stake * (odds - 1), 2), "lost": -stake}.get(outcome, 0.0)
        closing = closing_price_for(bet)
        if settle_bet(bet.get("bet_id", ""), outcome, result_score=score, profit=profit,
                      match_kickoff_at=kickoff, journal_path=PICKS_JOURNAL_PATH, closing_odds=closing):
            summary["settled"] += 1
            summary["pending"] -= 1
            if outcome in ("won", "push"):
                summary[outcome] += 1
            elif outcome == "void":
                summary["voided"] += 1
            try:
                from scripts.betting.market_promotion import settle_linked
                summary["real_settled"] = summary.get("real_settled", 0) + settle_linked(
                    bet.get("bet_id", ""), outcome, result_score=score, match_kickoff_at=kickoff, closing_odds=closing)
            except Exception as e:  # noqa: BLE001 - the paper record must settle even if the mirror fails
                log.warning("linked real settle failed for %s: %s", bet.get("bet_id"), e)
    if summary["settled"] or summary["ungradable"]:
        log.info("Picks settle: %(settled)d settled (%(won)d W, %(push)d P, %(voided)d V), "
                 "%(pending)d pending, %(ungradable)d not gradable yet", summary)
    if summary["settled"]:
        try:
            from scripts.betting.market_promotion import evaluate_promotions
            evaluate_promotions()
        except Exception as e:  # noqa: BLE001
            log.warning("promotion evaluation failed: %s", e)
    return summary


def closing_price_for(bet: dict) -> float | None:
    """The last price the feed held for a journaled pick: best across books in
    pick_markets_raw.json (refreshed every 45 min per event down to kickoff),
    or the O/U / h2h artifact for the match markets. None when the feed no
    longer holds the event or the key is not priced — then no CLV is claimed."""
    try:
        ex = bet.get("extra") or {}
        mk = bet.get("market") or ""
        sel_row = {"bet_type": ex.get("bet_type"), "selection": (bet.get("selection") or "").replace(f"{ex.get('player')} ", "", 1)
                   if ex.get("player") else bet.get("selection"), "player": ex.get("player")}
        key = price_key_for_row(sel_row)
        if key is None:
            return None
        match_key = bet.get("match") or ""
        ev = _pick_event_for(_read(PICK_MARKETS_RAW, {}), match_key)
        if not _taken_before_kickoff(ev):
            ev = None  # a price sampled while the match was played is not its close
        odds_all = (_read(UPCOMING / "odds_full.json", {}) or {}).get("matches", {})
        extra_all = (_read(UPCOMING / "odds_extra_markets.json", {}) or {}).get("matches", {})
        book = build_price_book(odds_all.get(match_key), extra_all.get(match_key), ev)
        if key[3]:  # player key: the feed's own spelling
            feed = _feed_players(book).get(mk) or []
            name = _match_player(key[3], feed)
            if name is None:
                return None
            key = (key[0], key[1], key[2], name)
        e = book.get(key)
        return float(e["odds"]) if e else None
    except Exception as e:  # noqa: BLE001
        log.debug("closing price lookup failed: %s", e)
        return None


def picks_record(league: str | None = None) -> dict:
    """Per-market paper record: the bar a market must clear to earn stakes."""
    from scripts.betting.bet_journal import get_pending_bets, get_settled_bets
    settled = get_settled_bets(journal_path=PICKS_JOURNAL_PATH)
    pending = get_pending_bets(journal_path=PICKS_JOURNAL_PATH, include_superseded=False)
    if league:
        settled = [b for b in settled if b.get("league") == league]
        pending = [b for b in pending if b.get("league") == league]
    by_market: dict[str, dict] = {}
    for b in settled:
        m = by_market.setdefault(b.get("market") or "?", {"n": 0, "won": 0, "profit": 0.0, "clv": []})
        m["n"] += 1
        m["won"] += b.get("status") == "won"
        m["profit"] += float(b.get("profit") or 0)
        if b.get("clv_pct") is not None:
            m["clv"].append(float(b["clv_pct"]))
    for m in by_market.values():
        stake = 10.0 * m["n"]
        m["roi_pct"] = round(m["profit"] / stake * 100, 1) if stake else None
        m["mean_clv_pct"] = round(mean(m["clv"]), 2) if m["clv"] else None
        m["n_clv"] = len(m.pop("clv"))
        m["profit"] = round(m["profit"], 2)
    return {"n_settled": len(settled), "n_pending": len(pending), "by_market": by_market}


if __name__ == "__main__":  # pragma: no cover
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--journal", action="store_true", help="paper-journal LEAN picks inside the T-30 window")
    ap.add_argument("--settle", action="store_true", help="grade pending picks from the parquets (no results dict)")
    ap.add_argument("--record", action="store_true", help="print the per-market paper record")
    ap.add_argument("--league", default="serie_a")
    a = ap.parse_args()
    if a.settle:
        print(json.dumps(settle_picks(), indent=1))
    elif a.record:
        print(json.dumps(picks_record(a.league), indent=1))
    else:
        out = build_picks(a.league, journal=a.journal)
        for p in out["picks"]:
            pk = p.get("pick") or p.get("most_probable") or {}
            print(f"{p['date']} {p['label']:<7} {p['match']:<26} {pk.get('bet_type') or '-'} "
                  f"{(pk.get('player') + ' ') if pk.get('player') else ''}{pk.get('selection') or ''} "
                  f"@ {pk.get('odds') or '-'} edge {pk.get('edge_pct') if pk.get('edge_pct') is not None else '-'} "
                  f"[{pk.get('tier') or '-'}]  {p['reason']}")
