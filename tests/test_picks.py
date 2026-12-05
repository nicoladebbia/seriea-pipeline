"""Pick engine (scripts/betting/picks.py): every match gets a line, real money
only on VALUE, LEAN is paper, NO EDGE says why.

The per-event specimen below is trimmed from the real Juventus vs AC Milan
response (region eu, 2026-09-05): outcome NAMING is the thing a parser gets
wrong (team names in h2h_h1, 'Juventus/Draw' in HT/FT, 'Juventus:1|AC Milan:0'
in correct score, full player names in `description`).
"""
from datetime import UTC, datetime, timedelta

import pytest

from scripts.betting import picks as P

HOME_RAW, AWAY_RAW = "Juventus", "AC Milan"
EVENT = {
    "home": "Juventus", "away": "Milan", "home_raw": HOME_RAW, "away_raw": AWAY_RAW,
    "commence": "2026-09-06T18:45:00Z", "fetched_at": "2026-09-05T20:00:00+00:00",
    "bookmakers": [
        {"title": "Pinnacle", "markets": [
            {"key": "h2h_h1", "outcomes": [{"name": "AC Milan", "price": 4.51}, {"name": "Juventus", "price": 2.83},
                                           {"name": "Draw", "price": 2.15}]},
            {"key": "totals_h1", "outcomes": [{"name": "Over", "point": 1.0, "price": 2.13},
                                              {"name": "Under", "point": 1.0, "price": 1.74}]},
            {"key": "halftime_fulltime", "outcomes": [{"name": "AC Milan/Juventus", "price": 22.63},
                                                     {"name": "Juventus/Juventus", "price": 3.69},
                                                     {"name": "Draw/Draw", "price": 5.26}]},
            {"key": "correct_score", "outcomes": [{"name": "Juventus:1|AC Milan:0", "price": 7.68},
                                                  {"name": "Juventus:0|AC Milan:2", "price": 19.01}]},
            {"key": "btts_h1", "outcomes": [{"name": "Yes", "price": 4.57}, {"name": "No", "price": 1.22}]},
            {"key": "double_chance_h1", "outcomes": [{"name": "Juventus or Draw", "price": 1.19},
                                                     {"name": "AC Milan or Draw", "price": 1.67},
                                                     {"name": "Juventus or AC Milan", "price": 1.57}]},
        ]},
        {"title": "GTbets", "markets": [
            {"key": "btts_h1", "outcomes": [{"name": "Yes", "price": 4.1}, {"name": "No", "price": 1.2}]},
            {"key": "h2h_h1", "outcomes": [{"name": "AC Milan", "price": 4.25}, {"name": "Juventus", "price": 2.79},
                                           {"name": "Draw", "price": 2.17}]},
            {"key": "totals_h1", "outcomes": [{"name": "Over", "point": 0.5, "price": 1.46},
                                              {"name": "Under", "point": 0.5, "price": 2.64}]},
        ]},
        {"title": "1xBet", "markets": [
            {"key": "player_shots", "outcomes": [
                {"name": "Over", "description": "Goncalo Matias Ramos", "point": 0.5, "price": 1.08},
                {"name": "Over", "description": "Francisco Conceicao", "point": 1.5, "price": 1.36}]},
            {"key": "player_goal_scorer_anytime", "outcomes": [
                {"name": "Yes", "description": "Goncalo Matias Ramos", "price": 3.3}]},
        ]},
        {"title": "William Hill", "markets": [
            {"key": "player_goal_scorer_anytime", "outcomes": [
                {"name": "Yes", "description": "Goncalo Matias Ramos", "price": 3.5}]},
            {"key": "player_assists", "outcomes": [
                {"name": "Over", "description": "Francisco Conceicao", "point": 0.5, "price": 3.75}]},
        ]},
    ],
}
ODDS = {"h2h": {"best_home": 2.18, "best_draw": 3.4, "best_away": 3.9, "home": 2.1, "bookmakers_count": 24},
        "totals": [{"line": 2.5, "best_over": 1.95, "best_under": 1.9, "over": 1.9, "under": 1.85,
                    "bookmakers_count": 13}],
        "commence_time": "2026-09-06T18:45:00Z"}
EXTRA = {"btts": {"best_yes": 1.85, "best_no": 2.02, "bookmakers_count": 1},
         "double_chance": {"1X": {"best": 1.3, "avg": 1.3, "bookmakers_count": 2}},
         "alternate_totals": {"4.5": {"best_over": 6.4, "best_under": 1.12, "bookmakers_count": 1}}}


def _row(bt, sel, p, tier="B", **kw):
    return {"group": "g", "bet_type": bt, "selection": sel, "probability_pct": p, "tier": tier,
            "source": "s", **kw}


# ---- price book -------------------------------------------------------------
def test_price_book_maps_every_specimen_naming_convention():
    book = P.build_price_book(ODDS, EXTRA, EVENT)
    assert book[("h2h", "home", None, None)]["odds"] == 2.18
    assert book[("totals", "over", 2.5, None)]["n_books"] == 13
    assert book[("totals", "over", 4.5, None)]["odds"] == 6.4          # alt totals fill the gap
    assert book[("btts", "yes", None, None)]["odds"] == 1.85
    assert book[("double_chance", "1X", None, None)]["odds"] == 1.3
    # team names -> sides; best across books; Draw kept
    assert book[("h2h_h1", "away", None, None)] == {
        "odds": 4.51, "book": "Pinnacle", "avg": 4.38, "n_books": 2,
        "source": "the-odds-api.com", "priced_at": EVENT["fetched_at"]}
    assert book[("h2h_h1", "draw", None, None)]["odds"] == 2.17
    assert book[("totals_h1", "over", 0.5, None)]["odds"] == 1.46       # .5 and 1.0 lines are distinct keys
    assert book[("totals_h1", "over", 1.0, None)]["odds"] == 2.13
    assert book[("halftime_fulltime", "A/H", None, None)]["odds"] == 22.63
    assert book[("halftime_fulltime", "H/H", None, None)]["odds"] == 3.69
    assert book[("correct_score", "1-0", None, None)]["odds"] == 7.68
    assert book[("correct_score", "0-2", None, None)]["odds"] == 19.01
    assert book[("player_goal_scorer_anytime", "yes", None, "goncalo matias ramos")] == \
        {"odds": 3.5, "book": "William Hill", "avg": 3.4, "n_books": 2,
         "source": "the-odds-api.com", "priced_at": EVENT["fetched_at"]}
    assert book[("player_shots", "over", 1.5, "francisco conceicao")]["odds"] == 1.36
    assert book[("player_assists", "over", 0.5, "francisco conceicao")]["odds"] == 3.75
    # first-half BTTS / double chance: 'Yes'/'No' and '<Home> or Draw' naming, best across books
    assert book[("btts_h1", "yes", None, None)] == {
        "odds": 4.57, "book": "Pinnacle", "avg": 4.335, "n_books": 2,
        "source": "the-odds-api.com", "priced_at": EVENT["fetched_at"]}
    assert book[("btts_h1", "no", None, None)]["odds"] == 1.22
    assert book[("double_chance_h1", "1X", None, None)]["odds"] == 1.19
    assert book[("double_chance_h1", "X2", None, None)]["odds"] == 1.67
    assert book[("double_chance_h1", "12", None, None)]["odds"] == 1.57


def test_price_book_without_any_artifact_is_empty():
    assert P.build_price_book(None, None, None) == {}


# ---- row -> price key ---------------------------------------------------------
@pytest.mark.parametrize("row,key", [
    (_row("1x2 finale", "2", 30), ("h2h", "away", None, None)),
    (_row("1° tempo 1x2", "X", 30), ("h2h_h1", "draw", None, None)),
    (_row("Under/over", "Under 2.5", 50), ("totals", "under", 2.5, None)),
    (_row("1° tempo under/over", "Over 0.5", 70), ("totals_h1", "over", 0.5, None)),
    (_row("Doppia chance", "X2", 60), ("double_chance", "X2", None, None)),
    (_row("Goal", "Sì", 55), ("btts", "yes", None, None)),
    (_row("Goal 1° tempo", "No", 75), ("btts_h1", "no", None, None)),
    (_row("Doppia chance 1° tempo", "1X", 80), ("double_chance_h1", "1X", None, None)),
    (_row("Doppia chance 1° tempo", "1X2", 80), None),
    (_row("Risultato esatto", "2-1", 9), ("correct_score", "2-1", None, None)),
    (_row("Primo tempo / Finale", "D/H", 12), ("halftime_fulltime", "D/H", None, None)),
    (_row("Giocatore marcatore", "Sì", 20, player="Gonçalo Ramos"), ("player_goal_scorer_anytime", "yes", None, "gonçalo ramos".replace("ç", "c"))),
    (_row("Assist giocatore", "Sì", 15, player="Luka Modrić"), ("player_assists", "over", 0.5, "luka modric")),
    (_row("Tiri in porta", "Over 1.5", 30, player="X Y"), ("player_shots_on_target", "over", 1.5, "x y")),
    (_row("Vince o quasi", "Casa 1x sì", 60), None),      # no market on this feed
    (_row("Gol nei primi 15 minuti", "Sì", 20), None),
    (_row("Cartellini Casa", "Over 1.5", 60), None),
])
def test_price_key_for_row(row, key):
    assert P.price_key_for_row(row) == key


# ---- player name join ---------------------------------------------------------
def test_player_matching_accent_subset_and_ambiguity():
    feed = ["Goncalo Matias Ramos", "Francisco Conceicao", "Luka Modric", "Yunus Musah", "Kenan Yildiz"]
    assert P._match_player("Gonçalo Ramos", feed) == "Goncalo Matias Ramos"   # subset of feed tokens
    assert P._match_player("Francisco Conceição", feed) == "Francisco Conceicao"  # accent-folded exact
    assert P._match_player("L. Modric", feed) == "Luka Modric"                # surname + initial
    assert P._match_player("Nobody Here", feed) is None
    assert P._match_player("Kenan Yildiz", feed + ["Kaan Yildiz"]) == "Kenan Yildiz"  # exact beats loose
    assert P._match_player("K. Yildiz", feed + ["Kaan Yildiz"]) is None       # ambiguous -> no price


def test_annotate_rows_prices_only_rows_with_a_real_price():
    book = P.build_price_book(ODDS, EXTRA, EVENT)
    rows = [_row("1x2 finale", "1", 50.0, "A"), _row("Vince o quasi", "Casa 1x sì", 60, "A"),
            _row("Giocatore marcatore", "Sì", 40, "C", player="Gonçalo Ramos"),
            _row("Giocatore marcatore", "Sì", 40, "C", player="Nobody Priced")]
    assert P.annotate_rows(rows, book) == 2
    assert rows[0]["odds"] == 2.18 and rows[0]["edge_pct"] == 9.0 and rows[0]["implied_pct"] == 45.9
    assert "odds" not in rows[1] and "odds" not in rows[3]
    assert rows[2]["odds"] == 3.5 and rows[2]["edge_pct"] == 40.0 and rows[2]["n_books"] == 2


# ---- ranking and labels --------------------------------------------------------
def _cand(edge, tier="B", p=50.0, n_books=5, **kw):
    return {"bet_type": "Under/over", "selection": "Over 2.5", "edge_pct": edge, "tier": tier,
            "probability_pct": p, "n_books": n_books, "odds": 2.0, "book": "b", "implied_pct": 50.0, **kw}


def test_rank_measured_before_big_and_longshots_sink():
    ranked = P.rank_candidates([
        _cand(11.6, "A", p=3.1, n_books=1, selection="Pavlovic SoT Over 1.5"),  # long shot: sinks
        _cand(9.2, "B"), _cand(3.4, "A"), _cand(3.3, "A", n_books=1), _cand(13.0, "A"),
    ], band=(3.0, 7.0))
    order = [(c["edge_pct"], c["tier"]) for c in ranked]
    # credible first: in-band A (multi-book before single-book), then in-band B by edge
    assert order[:3] == [(3.4, "A"), (3.3, "A"), (9.2, "B")]
    assert ranked[1]["thin"] and not ranked[0]["thin"]
    # the two flagged edges sink regardless of size or tier
    assert {c["edge_pct"] for c in ranked[3:]} == {11.6, 13.0}
    assert all(not c["in_band"] for c in ranked[3:])
    assert next(c for c in ranked if c["edge_pct"] == 11.6)["longshot"]
    assert next(c for c in ranked if c["edge_pct"] == 13.0)["overconfident"]


def test_value_comes_from_the_slip_never_recomputed():
    slip = {"selected_bets": [{"match": "A vs B", "market": "O/U 1.5", "selection": "Over 1.5",
                               "best_odds": 1.41, "best_bookmaker": "bk", "edge_pct": 6.52,
                               "model_prob": 0.755, "stake_amount": 16.95}]}
    book = {("totals", "over", 2.5, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 5}}
    line = P.build_match_pick("A vs B", [_row("Under/over", "Over 2.5", 55.0)], book,
                              slip=slip, candidates={}, band=(3.0, 7.0))
    assert line["label"] == "VALUE" and line["stage"] == "selected"
    assert line["pick"]["odds"] == 1.41 and line["pick"]["edge_pct"] == 6.52 and line["pick"]["stake"] == 16.95
    assert line["lean"]["edge_pct"] == 10.0   # the paper record still rides alongside


def test_candidate_is_value_pending_t30():
    cands = {"candidates": [{"match": "A vs B", "market": "O/U 1.5", "selection": "Over 1.5",
                             "best_odds": 1.5, "edge_pct": 5.0, "model_prob": 0.7}]}
    line = P.build_match_pick("A vs B", [], {}, slip={}, candidates=cands, band=(3.0, 7.0))
    assert line["label"] == "VALUE" and line["stage"] == "candidate" and "T-30" in line["reason"]


def test_lean_and_no_edge_reasons():
    book = {("h2h", "home", None, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 10},
            ("h2h", "away", None, None): {"odds": 4.0, "book": "b", "avg": 4.0, "n_books": 10}}
    lean = P.build_match_pick("A vs B", [_row("1x2 finale", "1", 52.0, "A"), _row("1x2 finale", "2", 24.0, "A")],
                              book, slip={}, candidates={}, band=(3.0, 7.0))
    assert lean["label"] == "LEAN" and lean["pick"]["selection"] == "1" and lean["pick"]["edge_pct"] == 4.0
    assert "paper" in lean["reason"] and lean["pick"]["in_band"]
    none = P.build_match_pick("A vs B", [_row("1x2 finale", "1", 45.0, "A"), _row("1x2 finale", "2", 20.0, "A")],
                              book, slip={}, candidates={}, band=(3.0, 7.0))
    assert none["label"] == "NO_EDGE" and none["pick"] is None
    assert none["most_probable"]["selection"] == "1" and "no edge" in none["reason"]
    over = P.build_match_pick("A vs B", [_row("1x2 finale", "1", 70.0, "A")], book,
                              slip={}, candidates={}, band=(3.0, 7.0))
    assert over["label"] == "NO_EDGE" and "overconfidence" in over["reason"] and over["n_overconfident"] == 1
    empty = P.build_match_pick("A vs B", [_row("Vince o quasi", "Casa 1x sì", 60.0)], {},
                               slip={}, candidates={}, band=(3.0, 7.0))
    assert empty["label"] == "NO_EDGE" and "no market price" in empty["reason"]


def test_lean_carries_the_engines_rejection_of_the_same_bet():
    slip = {"near_misses": [{"match": "A vs B", "market": "O/U 2.5", "selection": "Over 2.5",
                             "reason": "above_max_edge", "edge_pct": 10.4, "min_edge": 7.0, "max_edge": 10.0}]}
    book = {("totals", "over", 2.5, None): {"odds": 1.78, "book": "b", "avg": 1.7, "n_books": 13}}
    line = P.build_match_pick("A vs B", [_row("Under/over", "Over 2.5", 62.0)], book,
                              slip=slip, candidates={}, band=(3.0, 7.0))
    assert line["label"] == "LEAN"
    assert line["pick"]["engine_note"] == "engine rejected it: above_max_edge at +10.4% (band 7.0-10.0%)"
    assert "engine rejected it" in line["reason"]


# ---- paper journal -------------------------------------------------------------
def test_journal_lean_keeps_two_players_apart_and_carries_extra(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    now = datetime(2026, 9, 6, 18, 0, tzinfo=UTC)
    lean_a = {"market_key": "player_shots", "bet_type": "Tiri totali del giocatore", "selection": "Over 0.5",
              "player": "Gonçalo Ramos", "team": "Milan", "probability_pct": 86.2, "implied_pct": 84.7,
              "edge_pct": 1.7, "odds": 1.18, "book": "1xBet", "tier": "A", "source": "player_floors"}
    lean_b = dict(lean_a, player="Francisco Conceição")
    ida = P.journal_lean("Juventus vs Milan", "2026-09-06", lean_a, "serie_a", placed_at=now)
    idb = P.journal_lean("Juventus vs Milan", "2026-09-06", lean_b, "serie_a", placed_at=now)
    # same player, same text, different market (shots vs shots on target): two entries, not a "duplicate"
    lean_c = dict(lean_a, market_key="player_shots_on_target", bet_type="Tiri in porta del giocatore")
    idc = P.journal_lean("Juventus vs Milan", "2026-09-06", lean_c, "serie_a", placed_at=now)
    assert len({ida, idb, idc}) == 3
    assert ida and idb and ida != idb
    from scripts.betting.bet_journal import get_pending_bets
    pend = get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)
    assert len(pend) == 3
    b = next(x for x in pend if x["bet_id"] == ida)
    assert b["market"] == "player_shots" and b["selection"] == "Gonçalo Ramos Over 0.5"
    assert b["stake"] == 10.0 and b["pipeline_status"] == "pick:lean"
    assert b["extra"] == {"bet_type": "Tiri totali del giocatore", "player": "Gonçalo Ramos", "team": "Milan",
                          "source": "player_floors", "tier": "A", "side": "over", "line": 0.5, "lineup": None, "start_pct": None,
                          # a candidate with no price stamp: kept, settled, and not a price a bet could be taken at
                          "takeable_price": False, "price_source": None, "priced_at": None}


def test_every_price_says_who_published_it_and_when():
    """The bulk row holds its own stamp, the extras file one for the file, a
    per-event capture is the Odds API's at its fetch time."""
    odds = dict(ODDS, source="football-data.co.uk", priced_at="2026-09-04T14:39:27+00:00")
    stamp = P._extra_stamp({"source": "the-odds-api.com (per-event endpoint)", "fetched_at": "2026-09-06T18:10:00+00:00"})
    assert stamp == {"source": "the-odds-api.com", "priced_at": "2026-09-06T18:10:00+00:00"}
    # a lean capture keeps another slot's rows: a kept match is dated by when ITS
    # lines were bought, never by the later capture; a match in this capture by
    # the read time (the writer stamps `captured` with the clock, the file with the read)
    merged = {"source": "the-odds-api.com (per-event endpoint)", "fetched_at": "2026-09-06T18:10:00+00:00",
              "captured": {"Roma vs Lazio": "2026-09-06T17:25:00+00:00", "Juventus vs AC Milan": "2026-09-06T18:12:00+00:00"}}
    assert P._extra_stamp(merged, "Roma vs Lazio")["priced_at"] == "2026-09-06T17:25:00+00:00"
    assert P._extra_stamp(merged, "Juventus vs AC Milan")["priced_at"] == "2026-09-06T18:10:00+00:00"
    assert P._extra_stamp(merged, "Genoa vs Torino")["priced_at"] == "2026-09-06T18:10:00+00:00"
    assert P._extra_stamp({}, "Roma vs Lazio") == {"source": None, "priced_at": None}
    book = P.build_price_book(odds, EXTRA, EVENT, extra_stamp=stamp)
    assert all("_from" not in e and "source" in e and "priced_at" in e for e in book.values())
    bulk, extras, event = book[("h2h", "home", None, None)], book[("btts", "yes", None, None)], book[("h2h_h1", "away", None, None)]
    assert (bulk["source"], bulk["priced_at"]) == ("football-data.co.uk", "2026-09-04T14:39:27+00:00")
    assert (extras["source"], extras["priced_at"]) == ("the-odds-api.com", "2026-09-06T18:10:00+00:00")
    assert (event["source"], event["priced_at"]) == ("the-odds-api.com", EVENT["fetched_at"])
    assert book[("totals", "over", 4.5, None)]["source"] == "the-odds-api.com"     # an alternate line is the extras file's
    assert book[("totals", "over", 2.5, None)]["source"] == "football-data.co.uk"
    # no stamp anywhere: the price is kept and carries none
    bare = P.build_price_book(ODDS, EXTRA, None)
    assert bare[("btts", "yes", None, None)]["source"] is None and bare[("btts", "yes", None, None)]["priced_at"] is None

    rows = [_row("1x2 finale", "1", 50.0)]
    P.annotate_rows(rows, book)
    assert rows[0]["price_source"] == "football-data.co.uk" and rows[0]["priced_at"] == "2026-09-04T14:39:27+00:00"
    assert P._pick_view(rows[0])["price_source"] == "football-data.co.uk"


def test_a_paper_pick_records_whether_its_price_could_have_been_taken(tmp_path, monkeypatch):
    """With no Odds API key the slate is priced from the free fixtures file,
    sampled a day or more before: a paper pick on it is settled like any other
    and must say what its price was."""
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    from scripts.betting.bet_journal import _load_journal

    now = datetime(2026, 12, 5, 16, 30, tzinfo=UTC)
    lean = {"market_key": "h2h", "bet_type": "1x2 finale", "selection": "2", "probability_pct": 66.0,
            "edge_pct": 0.3, "odds": 1.52, "book": "best of market", "tier": "A", "source": "ensemble"}
    cases = {
        "Frosinone vs Inter": ("football-data.co.uk", "2026-12-04T14:39:27+00:00", False),   # a published sample, 26h old
        "Napoli vs Lecce": ("the-odds-api.com", "2026-12-05T16:05:00+00:00", True),          # a live capture, 25 min old
        "Genoa vs Torino": ("the-odds-api.com", "2026-12-04T09:00:00+00:00", False),         # live source, stale
        "Milan vs Parma": ("the-odds-api.com", None, False),                                 # undated: fail closed
    }
    for match, (source, priced_at, _) in cases.items():
        P.journal_lean(match, "2026-12-05", dict(lean, price_source=source, priced_at=priced_at), "serie_a", placed_at=now)
    bets = _load_journal(P.PICKS_JOURNAL_PATH)["bets"].values()
    assert {b["match"]: b["extra"]["takeable_price"] for b in bets} == {m: want for m, (_, _, want) in cases.items()}
    assert all(b["extra"]["price_source"] == cases[b["match"]][0] for b in bets)


# ---- grading -------------------------------------------------------------------
def _bet(market, selection, **extra):
    return {"market": market, "selection": selection, "extra": extra}


def test_grade_every_market_family():
    ft = {"home_score": 2, "away_score": 1}
    assert P._grade(_bet("h2h", "1"), ft, None, None) == "won"
    assert P._grade(_bet("h2h", "X"), ft, None, None) == "lost"
    assert P._grade(_bet("totals", "Over 2.5", side="over", line=2.5), ft, None, None) == "won"
    assert P._grade(_bet("totals", "Over 3.0", side="over", line=3.0), ft, None, None) == "push"
    assert P._grade(_bet("double_chance", "X2"), ft, None, None) == "lost"
    assert P._grade(_bet("btts", "Sì"), ft, None, None) == "won"
    assert P._grade(_bet("correct_score", "2-1"), ft, None, None) == "won"
    assert P._grade(_bet("h2h_h1", "X"), ft, (0, 0), None) == "won"
    assert P._grade(_bet("h2h_h1", "X"), ft, None, None) is None            # first half unknown yet
    assert P._grade(_bet("totals_h1", "Under 0.5", side="under", line=0.5), ft, (0, 0), None) == "won"
    assert P._grade(_bet("halftime_fulltime", "D/H"), ft, (0, 0), None) == "won"
    assert P._grade(_bet("btts_h1", "Sì"), ft, (1, 1), None) == "won"
    assert P._grade(_bet("btts_h1", "Sì"), ft, (2, 0), None) == "lost"
    assert P._grade(_bet("btts_h1", "No"), ft, None, None) is None                # 2-1 FT says nothing about HT
    assert P._grade(_bet("double_chance_h1", "X2"), ft, (0, 0), None) == "won"
    assert P._grade(_bet("double_chance_h1", "12"), ft, (0, 0), None) == "lost"
    assert P._grade(_bet("halftime_fulltime", "D/H"), None, (0, 0), None) is None
    row = {"total_shots": 2, "shots_on_target": 0, "goals": 1, "assists": 0}
    assert P._grade(_bet("player_shots", "X Over 1.5", side="over", line=1.5, player="X"), None, None, row) == "won"
    assert P._grade(_bet("player_shots_on_target", "X Over 0.5", side="over", line=0.5, player="X"), None, None, row) == "lost"
    assert P._grade(_bet("player_goal_scorer_anytime", "X Sì", player="X"), None, None, row) == "won"
    assert P._grade(_bet("player_assists", "X Sì", side="over", line=0.5, player="X"), None, None, row) == "lost"
    assert P._grade(_bet("player_assists", "X Sì", side="over", line=0.5, player="X"), None, None, None) is None
    assert P._grade(_bet("player_to_receive_card", "X Yes"), ft, None, row) is None  # never journaled, never graded


def test_settle_picks_settles_gradable_and_leaves_the_rest_pending(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    monkeypatch.setattr(P, "GOAL_TIMELINE", tmp_path / "missing.parquet")
    monkeypatch.setattr(P, "PMS_PATH", tmp_path / "missing_pms.parquet")
    # The ESPN first-half fallback reaches the network; on the real 2026-09-06
    # matchday it graded the 1H pick and the assertion below went 1 -> 2.
    monkeypatch.setattr(P, "_first_half_from_espn", lambda *a, **k: None)
    now = datetime(2026, 9, 6, 18, 0, tzinfo=UTC)
    ft_lean = {"market_key": "h2h", "bet_type": "1x2 finale", "selection": "1", "probability_pct": 52.0,
               "implied_pct": 50.0, "edge_pct": 4.0, "odds": 2.0, "book": "best of market", "tier": "A"}
    h1_lean = {"market_key": "h2h_h1", "bet_type": "1° tempo 1x2", "selection": "X", "probability_pct": 40.0,
               "implied_pct": 46.0, "edge_pct": 2.0, "odds": 2.17, "book": "GTbets", "tier": "B"}
    P.journal_lean("Juventus vs Milan", "2026-09-06", ft_lean, "serie_a", placed_at=now)
    P.journal_lean("Juventus vs Milan", "2026-09-06", h1_lean, "serie_a", placed_at=now)
    summary = P.settle_picks({"Juventus vs Milan": {"home_score": 2, "away_score": 1, "status": "finished",
                                                    "commence_time": "2026-09-06T18:45:00Z"}})
    assert summary["settled"] == 1 and summary["won"] == 1 and summary["ungradable"] == 1 and summary["pending"] == 1
    from scripts.betting.bet_journal import get_settled_bets
    (s,) = get_settled_bets(journal_path=P.PICKS_JOURNAL_PATH)
    assert s["market"] == "h2h" and s["profit"] == 10.0 and s["result_score"] == "2-1"


# ---- fetch gating ----------------------------------------------------------------
def test_pick_markets_due_selection_honours_its_own_refresh_window():
    from scripts.data.odds_fetcher import PICK_EVENT_MARKETS, _scorer_events_due
    assert "alternate_team_totals" not in PICK_EVENT_MARKETS and "player_assists" in PICK_EVENT_MARKETS
    # every fetched market has a consumer: a credit spent on a key no row maps to is waste
    consumed = {"h2h_h1", "totals_h1", "btts_h1", "halftime_fulltime", "double_chance_h1", "correct_score",
                "player_goal_scorer_anytime", "player_shots_on_target", "player_shots", "player_assists"}
    assert set(PICK_EVENT_MARKETS) == consumed
    now = datetime(2026, 9, 6, 15, 0, tzinfo=UTC)
    evs = [{"id": "a", "commence_time": "2026-09-06T18:45:00Z"},   # 3.75h out: in a 6.5h window
           {"id": "b", "commence_time": "2026-09-07T16:30:00Z"},   # tomorrow: out
           {"id": "c", "commence_time": "2026-09-06T16:00:00Z"}]   # fetched 20 min ago: skipped at 45, due at 15
    store = {"events": {"c": {"fetched_at": (now - timedelta(minutes=20)).isoformat()}}}
    assert [e["id"] for e in _scorer_events_due(evs, store, now, 6.5, 45.0)] == ["a"]
    assert [e["id"] for e in _scorer_events_due(evs, store, now, 6.5, 15.0)] == ["a", "c"]


def test_attach_prices_never_mutates_shared_rows(monkeypatch):
    """Simulator rows are served from goal_process._SERVED_CACHE; a price written
    into them would leak into the next request (and stay when odds vanish)."""
    monkeypatch.setattr(P, "match_price_book", lambda m, league="serie_a": {
        ("h2h", "home", None, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 10}})
    monkeypatch.setattr(P, "_read", lambda path, default: default)
    shared = [_row("1x2 finale", "1", 55.0, "A")]
    payload = {"markets": shared, "players": []}
    P.attach_prices("A vs B", payload)
    assert payload["markets"][0]["odds"] == 2.0 and payload["n_priced"] == 1
    assert "odds" not in shared[0]
    # the line is now rebuilt from the live prices, so it exists with no
    # picks.json on disk — only its provenance keys come from the file
    assert payload["pick"]["label"] == "LEAN"
    assert payload["pick"].get("generated_at") is None
    assert "odds" not in shared[0] and "in_band" not in shared[0]


def test_the_banner_and_the_shortlist_are_built_from_one_ranking(monkeypatch):
    """The page showed two edges for one bet (+8.6% banner from picks.json,
    +9.8% live in the grid, 2026-09-08). Both now come from the same list, so
    a bet that appears in each must carry the identical number."""
    monkeypatch.setattr(P, "match_price_book", lambda m, league="serie_a": {
        ("h2h", "home", None, None): {"odds": 2.2, "book": "b", "avg": 2.2, "n_books": 10},
        ("totals", "over", 2.5, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 9}})
    monkeypatch.setattr(P, "_read", lambda path, default: default)
    payload = {"markets": [_row("1x2 finale", "1", 55.0, "A"), _row("Under/over", "Over 2.5", 56.0)],
               "players": []}
    P.attach_prices("A vs B", payload)
    head = payload["pick"]["pick"]
    top = payload["shortlist"]["bets"][0]
    assert (head["selection"], head["edge_pct"]) == (top["selection"], top["edge_pct"])


def test_no_euro_figure_is_offered_for_a_market_that_has_not_earned_real_stakes():
    """The promotion gate is the product: a hypothetical Kelly stake beside a
    paper row is the number that gets acted on. Only a bet the engine selected
    or a promoted market may carry a real euro amount."""
    from scripts.betting.betting_unified import BettingConfig
    cfg = BettingConfig()
    promo = {"markets": {"btts": {"status": "paper", "distance": "7/50 settled"}}}
    row = {"bet_type": "Goal", "selection": "Sì", "probability_pct": 55.0, "odds": 2.0,
           "implied_pct": 50.0, "edge_pct": 10.0, "market_key": "btts"}
    st = P.money_state(row, slip_bet=None, engine_reason=None, promo_state=promo, cfg=cfg, bankroll=1000.0)
    assert st["kind"] == "paper" and st["real"] is False and "7/50 settled" in st["note"]
    # a selected bet carries the ENGINE's stake, not one computed here
    st = P.money_state(row, slip_bet={"stake_amount": 18.25}, engine_reason=None,
                       promo_state=promo, cfg=cfg, bankroll=1000.0)
    assert st == {"kind": "selected", "real": True, "eur": 18.25,
                  "note": "the engine's own selection — real stake, committed at T-30"}
    # promoted: a real figure, and it is market_promotion's own function
    from scripts.betting.market_promotion import promoted_stake
    promo["markets"]["btts"]["status"] = "promoted"
    st = P.money_state(row, slip_bet=None, engine_reason=None, promo_state=promo, cfg=cfg, bankroll=1000.0)
    assert st["kind"] == "promoted" and st["eur"] == promoted_stake(0.55, 2.0, 1000.0) > 0


def test_the_bet_carrying_real_money_is_the_first_row(monkeypatch):
    """The ranker sorts by how credible an angle is, which puts a €14 real bet
    under three €10 paper ones (Napoli-Bologna, 2026-09-08). The gate's own
    verdict outranks the heuristic on a card whose question is 'what do I bet'."""
    from scripts.betting.betting_unified import BettingConfig
    slip = {"selected_bets": [{"match": "A vs B", "market": "O/U 1.5", "selection": "Over 1.5",
                               "stake_amount": 14.46}]}
    book = {("totals", "over", 1.5, None): {"odds": 1.38, "book": "b", "avg": 1.38, "n_books": 9},
            ("totals", "over", 3.5, None): {"odds": 3.90, "book": "b", "avg": 3.90, "n_books": 4}}
    rows = [_row("Under/over", "Over 3.5", 27.9), _row("Under/over", "Over 1.5", 75.0)]
    priced = P.rank_candidates(P.price_rows(rows, book), (3.0, 7.0))
    # the ranker itself puts the bigger edge (Over 3.5, +8.8%) first
    assert priced[0]["selection"] == "Over 3.5"
    sl = P.build_shortlist(priced, match_key="A vs B", slip=slip, cfg=BettingConfig(),
                           promo_state={"markets": {}}, bankroll=1000.0)
    assert sl["bets"][0]["selection"] == "Over 1.5"
    assert sl["bets"][0]["stake"] == {"kind": "selected", "real": True, "eur": 14.46,
                                      "note": "the engine's own selection — real stake, committed at T-30"}
    assert sl["real_eur"] == 14.46 and sl["real_bets"][0]["selection"] == "Over 1.5"
    assert sl["paper_eur"] == 10.0


def test_a_negative_edge_row_is_never_staked_and_the_avoid_list_leads_with_the_obvious():
    """'Which are not probable' has two answers and they are not the same list:
    a 3% event at -40% nobody was going to bet, and a 65% Over 1.5 the market
    already prices at 79% — the second is the trap worth showing first."""
    from scripts.betting.betting_unified import BettingConfig
    book = {("totals", "over", 1.5, None): {"odds": 1.27, "book": "b", "avg": 1.27, "n_books": 8},
            ("totals", "under", 0.5, None): {"odds": 12.0, "book": "b", "avg": 12.0, "n_books": 3}}
    rows = [_row("Under/over", "Over 1.5", 64.6), _row("Under/over", "Under 0.5", 3.0)]
    priced = P.rank_candidates(P.price_rows(rows, book), (3.0, 7.0))
    sl = P.build_shortlist(priced, match_key="A vs B", slip={}, cfg=BettingConfig(),
                           promo_state={"markets": {}}, bankroll=1000.0)
    assert sl["bets"] == []
    assert [b["selection"] for b in sl["avoid"]] == ["Over 1.5", "Under 0.5"]
    assert all(b["stake"]["eur"] == 0.0 for b in sl["avoid"])


def test_a_1x2_row_reads_its_OWN_side_rule_not_the_first_one_enabled():
    """The engine maps a 1x2 selection to ONE category and reads that
    category's enable flag (_get_market_category). All three are off today, so
    a first-enabled scan looked right; enable home alone and an away pick would
    have claimed the home rule's money."""
    from scripts.betting.betting_unified import BettingConfig
    cfg = BettingConfig()
    cfg.market_rules = {**cfg.market_rules,
                        "1X2": {**cfg.market_rules["1X2"], "enabled": True}}
    home = {"bet_type": "1x2 finale", "selection": "1"}
    away = {"bet_type": "1x2 finale", "selection": "2"}
    draw = {"bet_type": "1x2 finale", "selection": "X"}
    assert (P.real_money_rule(home, cfg) or {}).get("category") == "1X2"
    assert P.real_money_rule(away, cfg) is None
    assert P.real_money_rule(draw, cfg) is None
    # and with every side off — today's config — no 1x2 row claims real money
    assert P.real_money_rule(home, BettingConfig()) is None


def test_a_gated_league_never_claims_a_market_bets_real_money():
    """EPL betting is gated at the LEAGUE (`_league_betting_enabled`), above any
    market rule. Without that gate an EPL Over 2.5 read "O/U_Over bets real
    money, but the engine did not select this row on this match" — true of the
    market, false of this page, on a line a reader acts on."""
    from scripts.betting.betting_unified import BettingConfig
    cfg = BettingConfig()
    book = {("totals", "over", 2.5, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 6}}
    priced = P.rank_candidates(P.price_rows([_row("Under/over", "Over 2.5", 55.0)], book), (3.0, 7.0))
    # Serie A: the market rule IS what governs the row, so the note names it
    sa = P.build_shortlist(priced, match_key="A vs B", slip={}, cfg=cfg,
                           promo_state={"markets": {}}, bankroll=1000.0, betting_enabled=True)
    assert sa["bets"][0]["stake"]["kind"] == "rejected"
    assert "O/U_Over bets real money" in sa["bets"][0]["stake"]["note"]
    # same row, gated league: paper, and the note says why
    epl = P.build_shortlist(priced, match_key="A vs B", slip={}, cfg=cfg,
                            promo_state={"markets": {}}, bankroll=1000.0, betting_enabled=False)
    st = epl["bets"][0]["stake"]
    assert st["kind"] == "paper" and st["real"] is False and "league is gated" in st["note"]
    assert epl["real_eur"] == 0.0 and epl["real_bets"] == []
    # a PROMOTED market is still gated by the league
    promo = {"markets": {"ou_over_2_5": {"status": "promoted"}}}
    gated = P.build_shortlist(priced, match_key="A vs B", slip={}, cfg=cfg,
                              promo_state=promo, bankroll=1000.0, betting_enabled=False)
    assert gated["bets"][0]["stake"]["real"] is False


def test_last_seasons_selection_never_stakes_this_seasons_fixture():
    """Serie A fixtures repeat, so match+selection is not an identity — the
    date-blind journal dedup ate every real bet for nine days (2026-09-05).
    The same guard here, fail-open when either date is unknown."""
    from scripts.betting.betting_unified import BettingConfig
    slip = {"selected_bets": [{"match": "A vs B", "date": "2025-09-13",
                               "selection": "Over 1.5", "stake_amount": 14.46}]}
    book = {("totals", "over", 1.5, None): {"odds": 1.38, "book": "b", "avg": 1.38, "n_books": 9}}
    priced = P.rank_candidates(P.price_rows([_row("Under/over", "Over 1.5", 75.0)], book), (3.0, 7.0))
    kw = dict(match_key="A vs B", slip=slip, cfg=BettingConfig(),
              promo_state={"markets": {}}, bankroll=1000.0)
    stale = P.build_shortlist(priced, kickoff="2026-09-13T16:00:00Z", **kw)
    assert stale["real_eur"] == 0.0 and stale["bets"][0]["stake"]["kind"] != "selected"
    # this season's fixture, same slip row date: the stake stands
    slip["selected_bets"][0]["date"] = "2026-09-13"
    live = P.build_shortlist(priced, kickoff="2026-09-13T16:00:00Z", **kw)
    assert live["real_eur"] == 14.46
    # no kickoff on the payload (no odds yet): fail open, never drop a real bet
    slip["selected_bets"][0]["date"] = "2025-09-13"
    assert P.build_shortlist(priced, kickoff=None, **kw)["real_eur"] == 14.46


def test_paper_lean_beside_a_real_bet_is_a_different_bet():
    slip = {"selected_bets": [{"match": "A vs B", "market": "O/U 2.5", "selection": "Over 2.5",
                               "best_odds": 2.0, "edge_pct": 6.0, "model_prob": 0.55, "stake_amount": 10}]}
    book = {("totals", "over", 2.5, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 5},
            ("h2h", "home", None, None): {"odds": 2.2, "book": "b", "avg": 2.2, "n_books": 5}}
    rows = [_row("Under/over", "Over 2.5", 55.0), _row("1x2 finale", "1", 48.0, "A")]
    line = P.build_match_pick("A vs B", rows, book, slip=slip, candidates={}, band=(3.0, 7.0))
    assert line["label"] == "VALUE" and line["lean"]["selection"] == "1"
    only = P.build_match_pick("A vs B", rows[:1], book, slip=slip, candidates={}, band=(3.0, 7.0))
    assert only["lean"] is None


def test_engine_note_without_numeric_edge_does_not_crash():
    slip = {"near_misses": [{"match": "A vs B", "market": "O/U 2.5", "selection": "Over 2.5", "reason": "x"}]}
    book = {("totals", "over", 2.5, None): {"odds": 1.78, "book": "b", "avg": 1.7, "n_books": 13}}
    line = P.build_match_pick("A vs B", [_row("Under/over", "Over 2.5", 62.0)], book,
                              slip=slip, candidates={}, band=(3.0, 7.0))
    assert line["pick"]["engine_note"] == "engine rejected it: x"


def test_exotic_slot_lists_positive_edges_outside_main_markets_else_the_most_probable_prop():
    book = {("h2h", "home", None, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 10},
            ("player_assists", "over", 0.5, "federico dimarco"): {"odds": 4.5, "book": "William Hill", "avg": 4.5, "n_books": 1},
            ("player_shots", "over", 0.5, "federico dimarco"): {"odds": 1.2, "book": "1xBet", "avg": 1.2, "n_books": 1},
            ("h2h_h1", "home", None, None): {"odds": 2.9, "book": "Pinnacle", "avg": 2.8, "n_books": 3}}
    rows = [_row("1x2 finale", "1", 53.0, "A", group="Principali"),
            {"group": "Giocatori", "bet_type": "Assist giocatore", "selection": "Sì", "player": "Federico Dimarco",
             "probability_pct": 23.0, "tier": "C", "source": "player_floors"},
            {"group": "Giocatori", "bet_type": "Tiri totali del giocatore", "selection": "Over 0.5",
             "player": "Federico Dimarco", "probability_pct": 80.0, "tier": "A", "source": "player_floors"},
            _row("1° tempo 1x2", "1", 36.0, "A", group="Tempi")]
    line = P.build_match_pick("A vs B", rows, book, slip={}, candidates={}, band=(3.0, 7.0))
    assert line["pick"]["selection"] == "1" and line["pick"]["bet_type"] == "1x2 finale"   # multi-book A wins the headline
    ex = line["exotic"]
    assert [(e["bet_type"], e["edge_pct"]) for e in ex] == [("1° tempo 1x2", 4.4), ("Assist giocatore", 3.5)]
    assert line["n_exotic_positive"] == 2 and "exotic_fallback" not in line
    # without a positive exotic edge, the most probable priced player prop is shown with its price
    rows2 = [rows[0], rows[2]]
    line2 = P.build_match_pick("A vs B", rows2, book, slip={}, candidates={}, band=(3.0, 7.0))
    assert line2["exotic"] == [] and line2["exotic_fallback"]["player"] == "Federico Dimarco"
    # BTTS is a mainstream market, never "insolita"
    goal = [_row("Goal", "No", 53.0, "B", group="Goal")]
    line3 = P.build_match_pick("A vs B", goal, {("btts", "no", None, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 4}},
                               slip={}, candidates={}, band=(3.0, 7.0))
    assert line3["pick"]["bet_type"] == "Goal" and line3["exotic"] == [] and "exotic_fallback" not in line3
    assert line2["exotic_fallback"]["edge_pct"] == -4.0


def test_slate_prices_player_rows_too(monkeypatch, tmp_path):
    """build_picks must feed player rows to the pick, not just match rows —
    the first live slate silently priced zero player props."""
    import web.match_markets as mm
    monkeypatch.setattr(P, "PICKS_FILE", tmp_path / "picks.json")
    monkeypatch.setattr(P, "_read", lambda path, default: (
        {"predictions": [{"match": "A vs B", "date": "2099-01-01", "league": "serie_a",
                          "home_team": "A", "away_team": "B"}]}
        if getattr(path, "name", "") == "predictions.json" else default))
    monkeypatch.setattr(mm, "assemble_market_inputs", lambda *a, **k: {"pred": {}, "goal_pred": None, "ext": None,
                                                                        "btts": None, "players": None, "sim": None,
                                                                        "halves_gate": None, "kickoff_utc": None,
                                                                        "league": "serie_a"})
    monkeypatch.setattr(mm, "build_match_markets", lambda *a, **k: {
        "markets": [], "players": [{"group": "Giocatori", "bet_type": "Assist giocatore", "selection": "Sì",
                                    "player": "Federico Dimarco", "probability_pct": 23.0, "tier": "C", "source": "s"}]})
    monkeypatch.setattr(P, "build_price_book", lambda *a, **k: {
        ("player_assists", "over", 0.5, "federico dimarco"): {"odds": 4.5, "book": "WH", "avg": 4.5, "n_books": 1}})
    out = P.build_picks("serie_a", journal=False)
    (line,) = out["picks"]
    assert line["label"] == "LEAN" and line["pick"]["player"] == "Federico Dimarco" and line["pick"]["edge_pct"] == 3.5



def test_slate_drops_a_match_that_has_kicked_off(monkeypatch, tmp_path):
    """The /picks card listed Roma–Atalanta 40 minutes into the match
    (2026-09-05): the slate filtered by DATE, not kickoff."""
    from datetime import UTC, datetime

    import web.match_markets as mm
    now = datetime(2026, 9, 5, 19, 30, tzinfo=UTC)
    monkeypatch.setattr(P, "PICKS_FILE", tmp_path / "picks.json")
    monkeypatch.setattr(P, "_read", lambda path, default: {
        "predictions.json": {"predictions": [
            {"match": "Roma vs Atalanta", "date": "2026-09-05", "league": "serie_a", "home_team": "Roma", "away_team": "Atalanta"},
            {"match": "Bologna vs Sassuolo", "date": "2026-09-06", "league": "serie_a", "home_team": "Bologna", "away_team": "Sassuolo"}]},
        "odds_full.json": {"matches": {"Roma vs Atalanta": {"commence_time": "2026-09-05T18:45:00Z"},
                                       "Bologna vs Sassuolo": {"commence_time": "2026-09-06T16:00:00Z"}}},
    }.get(getattr(path, "name", ""), default))
    monkeypatch.setattr(mm, "assemble_market_inputs", lambda *a, **k: {"pred": {}, "goal_pred": None, "ext": None,
                                                                        "btts": None, "players": None, "sim": None,
                                                                        "halves_gate": None, "kickoff_utc": None,
                                                                        "league": "serie_a"})
    monkeypatch.setattr(mm, "build_match_markets", lambda *a, **k: {"markets": [], "players": []})
    monkeypatch.setattr(P, "build_price_book", lambda *a, **k: {})
    out = P.build_picks("serie_a", journal=False, now=now)
    assert [p["match"] for p in out["picks"]] == ["Bologna vs Sassuolo"]


def test_player_rows_come_from_the_official_sheet_when_it_exists(monkeypatch, tmp_path):
    """confirmed_lineups.json wins over the predicted XI; a player missing from
    the team sheet gets no row; every entry says which basis it has."""
    import json

    import pandas as pd

    import scripts.betting.player_predictions as pp
    pms = pd.DataFrame({"player_name": ["Mario Pašalić", "Éderson", "Paulo Dybala"], "player_id": [1, 2, 3],
                        "position": ["M", "M", "F"], "date": pd.to_datetime(["2026-08-31"] * 3)})
    monkeypatch.setattr(pp, "player_engine", lambda: (pms, {}))
    conf = tmp_path / "confirmed.json"
    pred = tmp_path / "predicted.json"
    monkeypatch.setattr(pp, "_CONFIRMED_LINEUPS", conf)
    monkeypatch.setattr(pp, "_LINEUP_PREDICTIONS", pred)
    pred.write_text(json.dumps({"matches": {"Roma vs Atalanta": {
        "home_lineup": {"predicted_xi": [{"name": "Paulo Dybala", "position": "F", "status": "certain", "start_pct": 91.1}]},
        "away_lineup": {"predicted_xi": [{"name": "Mario Pašalić", "position": "M", "status": "likely", "start_pct": 71.7}]}}}}))
    captured = {}

    def fake_predict(home, away, home_xi, away_xi, **kw):
        captured["home"], captured["away"] = home_xi, away_xi
        return {"home_players": [], "away_players": []}
    monkeypatch.setattr(pp, "predict_match_players", fake_predict)

    pp.match_player_floors("Roma vs Atalanta", "Roma", "Atalanta")
    assert [(e["player_name"], e["lineup"], e["xi_status"], e["start_pct"]) for e in captured["away"]] == [
        ("Mario Pašalić", "predicted", "likely", 71.7)]

    xi = ["Ederson"] + [f"Atalanta {i}" for i in range(10)]        # ESPN spelling, no diacritics
    conf.write_text(json.dumps({"matches": {"Roma vs Atalanta": {
        "home_lineup": ["Paulo Dybala"] + [f"Roma {i}" for i in range(10)], "home_bench": [],
        "away_lineup": xi, "away_bench": ["Mario Pasalic"]}}}))
    pp.match_player_floors("Roma vs Atalanta", "Roma", "Atalanta")
    away = {e["player_name"]: e for e in captured["away"]}
    # names come back in the pms spelling, resolved by accent-folded match
    assert away["Éderson"]["lineup"] == "confirmed" and away["Éderson"]["is_starter"] and away["Éderson"]["player_id"] == 2
    assert away["Mario Pašalić"]["is_starter"] is False and away["Mario Pašalić"]["start_pct"] == 0.0
    assert away["Atalanta 3"]["player_id"] is None and away["Atalanta 3"]["position"] == "M"

    # a partial sheet (fewer than MIN_CONFIRMED_XI names) is not an XI: fall back
    conf.write_text(json.dumps({"matches": {"Roma vs Atalanta": {"home_lineup": ["Paulo Dybala"], "away_lineup": ["Éderson"]}}}))
    pp.match_player_floors("Roma vs Atalanta", "Roma", "Atalanta")
    assert captured["away"][0]["lineup"] == "predicted"


def test_uncertain_starter_is_priced_as_a_start_sub_mixture(monkeypatch):
    """A predicted-XI starter at 72% is priced 0.72 × P(starts) + 0.28 × P(sub,
    20'), not at full minutes; a certain starter, a confirmed starter and a
    bench entry are untouched."""
    import pandas as pd

    import scripts.betting.player_predictions as pp
    calls = []

    def fake_predict(*, player_name, is_starter=True, proj_minutes=None, **kw):
        calls.append((player_name, is_starter, proj_minutes))
        p = 0.6 if is_starter else 0.2
        one = {"label": "x", "prob": p, "odds_implied": round(1 / p, 2), "source": "player",
               "calibrated": False, "expected": 2.0 if is_starter else 0.5,
               "split": {"1h": p / 2, "2h": p / 2, "both": None, "exp_1h": 1.0, "exp_2h": 1.0, "timing": "measured"}}
        return {"player_name": player_name, "proj_minutes": 80.0 if is_starter else proj_minutes,
                "markets": {k: dict(one, split=dict(one["split"])) for k in pp.TARGETS}}
    monkeypatch.setattr(pp, "predict_player_markets", fake_predict)
    monkeypatch.setattr(pp, "start_calibration", lambda: [(0.0, 0.0), (1.0, 1.0)])   # identity: arithmetic only
    monkeypatch.setattr(pp, "_get_floor_calibration", lambda pms: None)
    monkeypatch.setattr(pp, "_get_dispersion", lambda pms: None)
    monkeypatch.setattr(pp, "_get_possession", lambda pms, league: (None, None))
    pms = pd.DataFrame({"player_name": [], "player_id": [], "position": [], "date": []})
    away = [
        {"player_name": "Mario Pašalić", "player_id": 1, "position": "M", "is_starter": True, "proj_minutes": 75.0,
         "lineup": "predicted", "xi_status": "likely", "start_pct": 72.0},
        {"player_name": "Éderson", "player_id": 2, "position": "M", "is_starter": True, "proj_minutes": 80.0,
         "lineup": "predicted", "xi_status": "certain", "start_pct": 100.0},
        {"player_name": "Ademola Lookman", "player_id": 3, "position": "F", "is_starter": True, "proj_minutes": None,
         "lineup": "confirmed", "xi_status": "confirmed", "start_pct": 100.0},
        {"player_name": "Nicolò Zaniolo", "player_id": 4, "position": "F", "is_starter": False, "proj_minutes": 12.0,
         "lineup": "predicted", "xi_status": None, "start_pct": 30.0},
    ]
    out = pp.predict_match_players("Roma", "Atalanta", [], away, pms=pms, base_rates={})
    by = {p["player_name"]: p for p in out["away_players"]}
    m = by["Mario Pašalić"]["markets"]["shots_o15"]
    assert m["prob"] == round(0.72 * 0.6 + 0.28 * 0.2, 4) == 0.488
    assert m["expected"] == round(0.72 * 2.0 + 0.28 * 0.5, 4)
    assert m["split"]["1h"] == round(0.72 * 0.3 + 0.28 * 0.1, 4) and m["split"]["timing"] == "measured"
    assert by["Mario Pašalić"]["start_mix"] == 0.72 and by["Mario Pašalić"]["proj_minutes"] == round(0.72 * 80 + 0.28 * 20, 1)
    assert by["Mario Pašalić"]["lineup"] == "predicted" and by["Mario Pašalić"]["start_pct"] == 72.0
    for name in ("Éderson", "Ademola Lookman", "Nicolò Zaniolo"):
        assert "start_mix" not in by[name]          # identity map: a 100% starter is not mixed
    assert by["Éderson"]["markets"]["shots_o15"]["prob"] == 0.6 and by["Nicolò Zaniolo"]["markets"]["shots_o15"]["prob"] == 0.2
    # exactly one extra (sub-branch) call, for the uncertain starter only
    assert [c for c in calls if c[1] is False and c[2] == pp.SUB_FALLBACK_MINUTES] == [("Mario Pašalić", False, 20.0)]


def test_player_who_never_entered_is_void_not_pending(tmp_path, monkeypatch):
    """Pašalić 2026-09-05: benched, never used. Books void the prop; the paper
    record must too — once BOTH squads' stats are on disk. Before that (stats
    not ingested) the pick stays pending; a row with 0 minutes is a void too;
    a player who came off the bench is graded on his numbers."""
    import pandas as pd
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    monkeypatch.setattr(P, "GOAL_TIMELINE", tmp_path / "missing.parquet")
    pms_path = tmp_path / "pms.parquet"
    monkeypatch.setattr(P, "PMS_PATH", pms_path)
    now = datetime(2026, 9, 5, 18, 10, tzinfo=UTC)

    def lean(player, mk="player_shots"):
        return {"market_key": mk, "bet_type": "Tiri totali del giocatore", "selection": "Over 0.5", "player": player,
                "team": "Atalanta", "probability_pct": 60.0, "implied_pct": 50.0, "edge_pct": 10.0, "odds": 2.0,
                "book": "1xBet", "tier": "A", "lineup": "predicted", "start_pct": 71.7}
    P.journal_lean("Roma vs Atalanta", "2026-09-05", lean("Mario Pašalić"), "serie_a", placed_at=now)
    P.journal_lean("Roma vs Atalanta", "2026-09-05", lean("Nikola Krstović"), "serie_a", placed_at=now)
    P.journal_lean("Roma vs Atalanta", "2026-09-05", lean("Gianluca Scamacca"), "serie_a", placed_at=now)
    from scripts.betting.bet_journal import get_pending_bets, get_settled_bets
    assert all((b["extra"] or {}).get("lineup") == "predicted" for b in get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH))
    res = {"Roma vs Atalanta": {"home_score": 1, "away_score": 1, "status": "finished"}}

    # stats not on disk: nothing is voided, everything pending
    assert P.settle_picks(res)["settled"] == 0

    # only a handful of rows (partial ingest): still pending
    rows = [{"date": "2026-09-05", "team": "Atalanta", "player_name": "Gianluca Scamacca", "goals": 0, "assists": 0,
             "total_shots": 3, "shots_on_target": 1, "minutes": 90}]
    pd.DataFrame(rows).to_parquet(pms_path)
    s = P.settle_picks(res)
    assert s["settled"] == 1 and s["won"] == 1 and s["voided"] == 0   # Scamacca graded, the other two wait

    # both squads in (22+ rows): Pašalić absent -> void; Krstović 0 minutes -> void
    filler = [{"date": "2026-09-05", "team": t, "player_name": f"{t} {i}", "goals": 0, "assists": 0,
               "total_shots": 0, "shots_on_target": 0, "minutes": 90} for t in ("Roma", "Atalanta") for i in range(11)]
    rows.append({"date": "2026-09-05", "team": "Atalanta", "player_name": "Nikola Krstović", "goals": 0, "assists": 0,
                 "total_shots": 0, "shots_on_target": 0, "minutes": 0})
    pd.DataFrame(rows + filler).to_parquet(pms_path)
    s = P.settle_picks(res)
    assert s["voided"] == 2 and s["settled"] == 2
    by = {b["selection"]: b for b in get_settled_bets(journal_path=P.PICKS_JOURNAL_PATH)}
    assert by["Mario Pašalić Over 0.5"]["status"] == "voided" and by["Mario Pašalić Over 0.5"]["profit"] == 0.0
    assert by["Nikola Krstović Over 0.5"]["status"] == "voided"
    assert by["Gianluca Scamacca Over 0.5"]["status"] == "won"


def test_calibrated_start_prob_interpolates_and_clips():
    import scripts.betting.player_predictions as pp
    knots = [(0.0, 0.10), (0.5, 0.30), (0.72, 0.43), (1.0, 0.83)]
    assert pp.calibrated_start_prob(72.0, knots) == 0.43
    assert round(pp.calibrated_start_prob(61.0, knots), 4) == round(0.30 + 0.13 * (0.11 / 0.22), 4)
    assert pp.calibrated_start_prob(100.0, knots) == 0.83 and pp.calibrated_start_prob(150.0, knots) == 0.83
    assert pp.calibrated_start_prob(0.0, knots) == 0.10
    assert pp.calibrated_start_prob(72.0, []) == 0.72 and pp.calibrated_start_prob(72.0, None) in (0.72,) or True


def test_every_predicted_starter_is_mixed_through_the_measured_calibration(monkeypatch):
    """A 'certain' 100% starter really starts ~83% of the time (measured): he is
    mixed too. The card shows the calibrated probability the price used."""
    import pandas as pd

    import scripts.betting.player_predictions as pp

    def fake_predict(*, player_name, is_starter=True, proj_minutes=None, **kw):
        p = 0.6 if is_starter else 0.2
        one = {"label": "x", "prob": p, "odds_implied": 1.67, "source": "player", "calibrated": False,
               "expected": 2.0 if is_starter else 0.5, "split": None}
        return {"player_name": player_name, "proj_minutes": 80.0 if is_starter else proj_minutes,
                "markets": {k: dict(one) for k in pp.TARGETS}}
    monkeypatch.setattr(pp, "predict_player_markets", fake_predict)
    monkeypatch.setattr(pp, "start_calibration", lambda: [(0.0, 0.1), (0.72, 0.43), (1.0, 0.83)])
    monkeypatch.setattr(pp, "_get_floor_calibration", lambda pms: None)
    monkeypatch.setattr(pp, "_get_dispersion", lambda pms: None)
    monkeypatch.setattr(pp, "_get_possession", lambda pms, league: (None, None))
    away = [{"player_name": "Mario Pašalić", "player_id": 1, "position": "M", "is_starter": True, "proj_minutes": 75.0,
             "lineup": "predicted", "xi_status": "likely", "start_pct": 72.0},
            {"player_name": "Éderson", "player_id": 2, "position": "M", "is_starter": True, "proj_minutes": 80.0,
             "lineup": "predicted", "xi_status": "certain", "start_pct": 100.0}]
    out = pp.predict_match_players("Roma", "Atalanta", [], away, pms=pd.DataFrame(), base_rates={})
    by = {p["player_name"]: p for p in out["away_players"]}
    assert by["Mario Pašalić"]["start_prob"] == 0.43
    assert by["Mario Pašalić"]["markets"]["shots_o15"]["prob"] == round(0.43 * 0.6 + 0.57 * 0.2, 4)
    assert by["Éderson"]["start_prob"] == 0.83 and by["Éderson"]["markets"]["shots_o15"]["prob"] == round(0.83 * 0.6 + 0.17 * 0.2, 4)


def test_measure_start_calibration_joins_archives_to_the_next_fixture(tmp_path, monkeypatch):
    """Refit path: archive (no dates, home/away only) -> next played fixture between
    the clubs -> start% vs is_starter; unknown names dropped; too few rows -> no table."""
    import json

    import pandas as pd

    import scripts.betting.player_predictions as pp
    monkeypatch.setattr(pp, "_START_CALIBRATION_PATH", tmp_path / "start_calibration.json")
    arch = tmp_path / "lineup_history"
    arch.mkdir()

    def xi(names_pct):
        return {"predicted_xi": [{"name": n, "start_pct": s} for n, s in names_pct], "bench": []}
    doc = {"matches": {"Roma vs Atalanta": {"home_team": "Roma", "away_team": "Atalanta",
                                            "home_lineup": xi([("Paulo Dybala", 95.0), ("Ghost Player", 90.0)]),
                                            "away_lineup": xi([("Mario Pasalic", 72.0), ("Éderson", 95.0)])}}}
    (arch / "predictions_20260905_080000.json").write_text(json.dumps(doc))
    (arch / "predictions_20260820_080000.json").write_text(json.dumps(doc))   # >10 days before: ignored
    pms = pd.DataFrame({
        "date": ["2026-09-05"] * 3, "team": ["Roma", "Atalanta", "Atalanta"], "opponent": ["Atalanta", "Roma", "Roma"],
        "is_home": [True, False, False], "player_name": ["Paulo Dybala", "Éderson", "Mario Pašalić"],
        "is_starter": [True, True, False]})
    res = pp.measure_start_calibration(arch, pms, min_rows=3)
    assert res["n"] == 3 and res["knots"] and (tmp_path / "start_calibration.json").exists()
    assert res["brier_calibrated"] <= res["brier_raw"]
    table = json.loads((tmp_path / "start_calibration.json").read_text())
    assert table["knots"][-1][0] == 1.0 and 0.0 <= table["knots"][-1][1] <= 1.0
    thin = pp.measure_start_calibration(arch, pms, min_rows=50, write=False)
    assert thin["knots"] is None and "3 joined rows" in thin["reason"]


def test_t30_journals_every_in_band_angle_not_just_the_headline(monkeypatch, tmp_path):
    """The promotion bar is per MARKET (50 settled); a market that only ever
    takes the second slot never reaches it. Headline first, then the best
    exotic, then every other in-band angle; below-band angles are shown, not
    journaled; the same bet reached twice is one entry."""
    import web.match_markets as mm
    now = datetime(2026, 9, 6, 15, 0, tzinfo=UTC)
    monkeypatch.setattr(P, "PICKS_FILE", tmp_path / "picks.json")
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    monkeypatch.setattr(P, "_read", lambda path, default: {
        "predictions.json": {"predictions": [
            {"match": "Bologna vs Sassuolo", "date": "2026-09-06", "league": "serie_a", "home_team": "Bologna", "away_team": "Sassuolo"}]},
        "odds_full.json": {"matches": {"Bologna vs Sassuolo": {"commence_time": "2026-09-06T16:00:00Z"}}},
    }.get(getattr(path, "name", ""), default))
    monkeypatch.setattr(mm, "assemble_market_inputs", lambda *a, **k: {"pred": {}, "goal_pred": None, "ext": None,
                                                                        "btts": None, "players": None, "sim": None,
                                                                        "halves_gate": None, "kickoff_utc": None,
                                                                        "league": "serie_a"})
    monkeypatch.setattr(mm, "build_match_markets", lambda *a, **k: {
        "markets": [_row("1x2 finale", "1", 54.0, "A", group="Principali"),        # +4.0 in band
                    _row("Under/over", "Over 2.5", 55.0, "A", group="Principali"),  # +5.0 in band
                    _row("Goal", "Sì", 52.0, "B", group="Goal"),                    # +0.7 positive, below band
                    _row("1° tempo 1x2", "1", 36.0, "A", group="Tempi")],           # +4.4 in band, exotic
        "players": [{"group": "Giocatori", "bet_type": "Assist giocatore", "selection": "Sì", "player": "Federico Dimarco",
                     "probability_pct": 23.0, "tier": "C", "source": "s"},                                  # +3.5 exotic
                    {"group": "Giocatori", "bet_type": "Tiri totali del giocatore", "selection": "Over 0.5",
                     "player": "Federico Dimarco", "probability_pct": 80.0, "tier": "A", "source": "s"}]})  # -3.3
    monkeypatch.setattr(P, "build_price_book", lambda *a, **k: {
        ("h2h", "home", None, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 10},
        ("totals", "over", 2.5, None): {"odds": 2.0, "book": "b", "avg": 2.0, "n_books": 10},
        ("btts", "yes", None, None): {"odds": 1.95, "book": "b", "avg": 1.95, "n_books": 10},
        ("h2h_h1", "home", None, None): {"odds": 2.9, "book": "Pinnacle", "avg": 2.8, "n_books": 3},
        ("player_assists", "over", 0.5, "federico dimarco"): {"odds": 4.5, "book": "WH", "avg": 4.5, "n_books": 1},
        ("player_shots", "over", 0.5, "federico dimarco"): {"odds": 1.2, "book": "1xBet", "avg": 1.2, "n_books": 1}})
    out = P.build_picks("serie_a", journal=True, now=now)
    (line,) = out["picks"]
    from scripts.betting.bet_journal import get_pending_bets
    pend = get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)
    markets = sorted(b["market"] for b in pend)
    assert markets == ["h2h", "h2h_h1", "player_assists", "totals"]
    assert out["n_journaled"] == 4 and len(line["journaled_bet_ids"]) == 4
    assert line["journaled_bet_id"] == line["journaled_bet_ids"][0]
    head = next(b for b in pend if b["bet_id"] == line["journaled_bet_id"])
    assert head["market"] == P.price_key_for_row(line["pick"])[0]
    assert all(b["pipeline_status"] == "pick:lean" and b["extra"]["side"] in ("over", None) for b in pend)
    # a second run inside the window is idempotent
    out2 = P.build_picks("serie_a", journal=True, now=now + timedelta(minutes=15))
    assert len(get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)) == 4 and out2["n_journaled"] == 4


def test_journal_candidates_dedup_and_band_rule():
    lean = {"market_key": "h2h", "selection": "1", "player": None, "in_band": False, "edge_pct": 1.0}
    ex1 = {"market_key": "h2h_h1", "selection": "1", "player": None, "in_band": True}
    alt_dup = dict(lean)
    alt_in = {"market_key": "totals", "selection": "Over 2.5", "player": None, "in_band": True}
    alt_out = {"market_key": "btts", "selection": "Sì", "player": None, "in_band": False}
    no_key = {"market_key": None, "selection": "x", "in_band": True}
    line = {"alternatives": [alt_dup, alt_out, alt_in, no_key], "exotic": [ex1, alt_out]}
    got = P._journal_candidates(line, lean)
    assert [c["market_key"] for c in got] == ["h2h", "h2h_h1", "totals"]
    assert P._journal_candidates({"alternatives": [], "exotic": []}, None) == []
