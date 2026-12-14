"""Market promotion gate: a paper market earns real stakes by its settled record.

Every test redirects BOTH journals, the ledger and the state file to tmp_path:
the 2026-07-13 ledger drift was a test writing its fixture into the real
bankroll, and this gate writes into the real journal on purpose.
"""
import json
from datetime import UTC, datetime, timedelta

import pytest

from scripts.betting import bet_journal as BJ
from scripts.betting import market_promotion as MP
from scripts.betting import picks as P



@pytest.fixture(autouse=True)
def _ladder_pinned_at_the_go_live_these_records_were_written_for(monkeypatch):
    """The bets below are dated September 2026, after the Serie A go-live of
    2026-08-27. The go-live moved to 2026-12-05 when every model was retrained
    on the rebuilt record; the ladder arithmetic these tests pin did not."""
    import scripts.betting.market_promotion as _mp
    monkeypatch.setattr(_mp, "INCUMBENT_LIVE_FROM", "2026-08-27T00:00:00+00:00")


@pytest.fixture(autouse=True)
def _isolated_journals(tmp_path, monkeypatch, ledger_in_tmp):
    # ledger_in_tmp: the full-time settler ends in ledger.rebuild_caches(),
    # which reads the ledger's OWN journal path and rewrote the real
    # bankroll.json / history.json from the real journal on every run.
    monkeypatch.setattr(BJ, "JOURNAL_PATH", tmp_path / "bet_journal.json")
    monkeypatch.setattr(BJ, "PAPER_JOURNAL_PATH", tmp_path / "paper_journal.json")
    monkeypatch.setattr(P, "PICKS_JOURNAL_PATH", tmp_path / "picks_journal.json")
    monkeypatch.setattr(MP, "STATE_PATH", tmp_path / "market_promotion.json")
    monkeypatch.setattr(P, "GOAL_TIMELINE", tmp_path / "missing.parquet")
    monkeypatch.setattr(P, "PMS_PATH", tmp_path / "missing_pms.parquet")
    monkeypatch.setattr(P, "closing_price_for", lambda bet: None)


def _settled(market, n_won, n_lost, odds=2.0, stake=10.0, placed="2026-09-06T17:00:00+00:00",
             clv=None, move=None, status_extra=None):
    out = []
    for i in range(n_won + n_lost):
        won = i < n_won
        out.append({"market": market, "status": "won" if won else "lost", "stake": stake, "odds": odds,
                    "profit": round(stake * (odds - 1), 2) if won else -stake, "placed_at": placed,
                    # a LIST cycles per bet: a constant CLV has zero variance and
                    # therefore no t-statistic, which no real book ever has
                    "clv_pct": clv[i % len(clv)] if isinstance(clv, list | tuple) else clv,
                    # beat-the-close and the sharp line's MOVEMENT are different
                    # quantities and the ladder reads the second one, so a
                    # fixture must be able to set them apart
                    "clv_move_pct": move[i % len(move)] if isinstance(move, list | tuple) else move})
    for st in (status_extra or []):
        out.append({"market": market, "status": st, "stake": stake, "odds": odds, "profit": 0.0, "placed_at": placed})
    return out


# ---- records and the bar ------------------------------------------------------
def test_market_record_excludes_voids_and_measures_z():
    bets = _settled("player_shots", 35, 25, odds=2.0, status_extra=["voided", "void"])
    rec = MP.market_record(bets)["player_shots"]
    assert rec["n"] == 60 and rec["won"] == 35
    assert rec["roi_pct"] == pytest.approx((35 * 10 - 25 * 10) / 600 * 100, abs=0.1)   # +16.7%
    assert rec["z"] > 1.0
    assert rec["mean_clv_pct"] is None and rec["n_clv"] == 0
    # a demoted market's fresh record starts at record_from
    assert "player_shots" not in MP.market_record(bets, since="2026-09-07T00:00:00+00:00")


def test_bar_names_the_first_unmet_condition():
    ok, why = MP.passes_bar(MP.market_record(_settled("m", 20, 10))["m"])
    assert not ok and why == "30/50 settled"
    ok, why = MP.passes_bar(MP.market_record(_settled("m", 25, 25))["m"])          # ROI 0 at evens
    assert not ok and why.startswith("ROI +0.0%")
    ok, why = MP.passes_bar(MP.market_record(_settled("m", 26, 24))["m"])          # +4% on 50, z ~0.3
    assert not ok and why.startswith("z ")
    ok, why = MP.passes_bar(MP.market_record(_settled("m", 40, 20))["m"])
    assert ok and why == "bar cleared"
    # CLV is required only once 20 real closing prices exist, and then must be > 0
    rec = MP.market_record(_settled("m", 40, 20, clv=-1.0))["m"]
    ok, why = MP.passes_bar(rec)
    assert not ok and why.startswith("CLV -1.00% on 60")
    rec = MP.market_record(_settled("m", 40, 20, clv=+0.8))["m"]
    assert MP.passes_bar(rec)[0]


def _real_engine(market, selection, n_won, n_lost, odds, placed, clv=None, move=None):
    out = []
    for b in _settled(market, n_won, n_lost, odds=odds, placed=placed, clv=clv, move=move):
        out.append(dict(b, selection=selection, extra=None, pipeline_status="current"))
    return out


def test_incumbents_are_scored_against_the_same_bar_on_their_real_record(tmp_path):
    """O/U Over 1.5 / 2.5 bet real money without ever passing the bar. The
    2026-09-06 real journal: 47 bets at ~1.41, 35 won -> z ~0.6; the gate must
    say it fails, keep a since-go-live record apart, and never treat the
    incumbent as a paper market to promote or demote."""
    legacy = "2026-03-01T17:00:00+00:00"
    live = "2026-09-13T17:00:00+00:00"
    real = (_real_engine("O/U 1.5", "Over 1.5", 35, 12, 1.41, legacy, clv=2.4)
            + _real_engine("O/U 1.5", "Over 1.5", 2, 1, 1.35, live)
            + _real_engine("O/U 2.5", "Over 2.5", 17, 27, 2.47, legacy, clv=4.7)
            + _real_engine("O/U 1.5", "Under 1.5", 0, 3, 3.0, legacy)          # other side: not the incumbent
            + [dict(b, extra={"picks_ref": "x"}, pipeline_status=MP.PIPELINE_STATUS)
               for b in _settled("O/U 1.5", 9, 0, odds=1.41, placed=live)])   # promoted mirror: not the engine
    st = MP.evaluate_promotions([], [], real_all=real, now=datetime(2026, 9, 14, tzinfo=UTC))
    inc = st["incumbents"]
    assert set(inc) == {"ou_over_1_5", "ou_over_2_5"} and st["markets"] == {}
    ou15 = inc["ou_over_1_5"]
    assert ou15["status"] == "incumbent" and ou15["real"]["n"] == 50 and ou15["real"]["won"] == 37
    assert 0 < ou15["real"]["z"] < 1.0 and ou15["real"]["mean_clv_pct"] == 2.4 and ou15["real"]["n_clv"] == 47
    assert not ou15["bar_passed"] and ou15["distance"].startswith("z 0.") and "settled" not in ou15["distance"]
    assert ou15["real_since_live"]["n"] == 3 and ou15["record_span"] == ["2026-03-01", "2026-09-13"]
    assert not ou15["would_demote"]
    ou25 = inc["ou_over_2_5"]
    assert ou25["real"]["n"] == 44 and ou25["real"]["roi_pct"] < 0
    assert ou25["distance"].startswith("44/50 settled; ROI -") and "; z -0." in ou25["distance"]   # every miss, not the first
    assert ou25["real_since_live"]["n"] == 0 and not ou25["would_demote"]
    assert not MP.is_promoted("ou_over_1_5", st)
    # the state file carries it, and a re-run is idempotent
    again = MP.evaluate_promotions([], [], real_all=real, now=datetime(2026, 9, 15, tzinfo=UTC))
    assert again["incumbents"] == inc
    # the default path reads the incumbents from the real journal itself
    for b in real[:3]:
        BJ.add_bet(dict(b, match=f"A{b['odds']} vs B", date="2026-03-01", status="pending", bet_id=None))
    assert MP.evaluate_promotions([], now=datetime(2026, 9, 15, tzinfo=UTC))["incumbents"]["ou_over_1_5"]["real"]["n"] == 0
    card = MP.record_card(st, html=False)
    assert "🏦 Over 1.5 (motore) vera n=50 ROI" in card and "barra NON superata: z " in card
    assert "dal go-live n=3" in card and "🏦 = titolare" in card
    assert "Over 2.5 (motore) vera n=44" in card and "44/50 settled; ROI" in card and "z ≥ 2.5" in card
    assert "nessuna scelta carta" in card


def test_evaluate_promotes_then_demotes_on_the_real_record_and_restarts_the_paper_count(tmp_path):
    now = datetime(2026, 10, 20, 12, 0, tzinfo=UTC)
    paper = _settled("player_shots_on_target", 40, 20) + _settled("btts_h1", 10, 10)
    st = MP.evaluate_promotions(paper, [], now=now)
    assert st["markets"]["player_shots_on_target"]["status"] == "promoted"
    assert st["markets"]["player_shots_on_target"]["snapshot"]["n"] == 60
    assert st["markets"]["btts_h1"]["status"] == "paper"
    assert st["markets"]["btts_h1"]["distance"] == "20/50 settled"
    assert MP.is_promoted("player_shots_on_target") and not MP.is_promoted("btts_h1")
    assert (tmp_path / "market_promotion.json").exists()
    # 30 real bets at -33% -> back to paper, and the paper count restarts from now
    real = [dict(b, pipeline_status=MP.PIPELINE_STATUS) for b in _settled("player_shots_on_target", 10, 20, stake=15.0)]
    later = now + timedelta(days=30)
    st = MP.evaluate_promotions(paper, real, now=later)
    row = st["markets"]["player_shots_on_target"]
    assert row["status"] == "paper" and row["reason"].startswith("demoted: real ROI -33.3%")
    assert row["record_from"] == later.isoformat()
    assert row["paper"]["n"] == 0 and row["distance"] == "0/50 settled"   # the old 60 no longer count
    assert not MP.is_promoted("player_shots_on_target")
    # idempotent: a re-run with nothing new changes nothing
    again = MP.evaluate_promotions(paper, real, now=later + timedelta(hours=1))
    assert again["markets"]["player_shots_on_target"]["status"] == "paper"
    assert again["markets"]["player_shots_on_target"]["record_from"] == later.isoformat()


def test_a_market_is_not_promoted_on_prices_nobody_could_take():
    """With no Odds API key the pick engine journals from the free fixtures
    file: best of market over a sample a day or more old. 40 of 60 on those
    prices is a record to look at, and it promotes nothing."""
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
    placed = "2026-12-06T17:00:00+00:00"

    def picks(takeable):
        extra = {} if takeable is None else {"takeable_price": takeable}
        return [dict(b, extra=dict(extra)) for b in _settled("h2h_h1", 40, 20, placed=placed)]

    row = MP.evaluate_promotions(picks(False), [], now=now)["markets"]["h2h_h1"]
    assert row["status"] == "paper" and row["paper"]["n"] == 0 and row["paper_indicative"]["n"] == 60
    assert row["distance"] == "0/50 settled; 60 more settled on old prices, not counted"
    assert not MP.is_promoted("h2h_h1")
    # an unstamped pick from after the stamp began is not evidence either: fail closed
    row = MP.evaluate_promotions(picks(None), [], now=now)["markets"]["h2h_h1"]
    assert row["status"] == "paper" and row["paper_indicative"]["n"] == 60
    # the same record at prices a bet could be taken at clears the bar
    row = MP.evaluate_promotions(picks(True), [], now=now)["markets"]["h2h_h1"]
    assert row["status"] == "promoted" and row["snapshot"]["n"] == 60 and row["paper_indicative"]["n"] == 0


@pytest.mark.parametrize("entry,counts", [
    ({"placed_at": "2026-12-06T17:00:00+00:00", "extra": {"takeable_price": True}}, True),
    ({"placed_at": "2026-12-06T17:00:00+00:00", "extra": {"takeable_price": False}}, False),
    # the stamp decides even on an old entry
    ({"placed_at": "2026-09-06T17:00:00+00:00", "extra": {"takeable_price": False}}, False),
    # before the stamp existed every pick was priced from a live capture
    ({"placed_at": "2026-09-06T17:00:00+00:00", "extra": {"player": "x"}}, True),
    ({"placed_at": "2026-09-06T17:00:00+00:00", "extra": None}, True),
    # the day the stamp began, and anything undated: no
    ({"placed_at": "2026-12-05T15:36:15+00:00", "extra": {}}, False),
    ({"placed_at": None}, False),
    ({}, False),
])
def test_which_paper_picks_count_toward_a_markets_bar(entry, counts):
    assert MP.pick_counts_as_evidence(entry) is counts


def test_a_promoted_market_mirrors_only_a_price_a_bet_can_be_taken_at(monkeypatch):
    """The mirror is real money at the paper entry's odds, so a promoted
    market's pick on a published sample stays on paper."""
    monkeypatch.setattr("scripts.betting.bankroll_loader.get_effective_bankroll", lambda: 1000.0)
    now = datetime(2026, 12, 6, 17, 0, tzinfo=UTC)
    lean = {"market_key": "h2h_h1", "bet_type": "1° tempo 1x2", "selection": "1", "probability_pct": 60.0,
            "implied_pct": 49.5, "edge_pct": 8.0, "odds": 2.02, "book": "best of market", "tier": "A"}
    state = {"markets": {"h2h_h1": {"status": "promoted"}}}
    sample = P.journal_lean("Juventus vs Milan", "2026-12-06", dict(
        lean, price_source="football-data.co.uk", priced_at="2026-12-04T14:39:27+00:00"), "serie_a", placed_at=now)
    stale = P.journal_lean("Roma vs Lazio", "2026-12-06", dict(
        lean, price_source="the-odds-api.com", priced_at="2026-12-05T09:00:00+00:00"), "serie_a", placed_at=now)
    assert P._mirror_if_promoted(sample, state) is None and P._mirror_if_promoted(stale, state) is None
    assert BJ.get_pending_bets() == []
    live = P.journal_lean("Napoli vs Lecce", "2026-12-06", dict(
        lean, price_source="the-odds-api.com", priced_at="2026-12-06T16:40:00+00:00"), "serie_a", placed_at=now)
    assert P._mirror_if_promoted(live, state)
    assert [b["match"] for b in BJ.get_pending_bets()] == ["Napoli vs Lecce"]


# ---- real stake ---------------------------------------------------------------
def test_promoted_stake_is_half_the_ou_kelly_and_capped():
    # p 0.60 @ 2.02: full Kelly 20.8%; x0.15 x0.5 = 1.56% -> capped at 1.5% of 1000
    assert MP.promoted_stake(0.60, 2.02, 1000.0, kelly_fraction=0.15) == 15.0
    # p 0.55 @ 1.90: full Kelly 5%; x0.075 = 0.375% -> EUR 3.75
    assert MP.promoted_stake(0.55, 1.90, 1000.0, kelly_fraction=0.15) == 3.75
    # below the 0.2% floor -> nothing
    assert MP.promoted_stake(0.51, 1.95, 1000.0, kelly_fraction=0.15) == 0.0
    assert MP.promoted_stake(0.60, 2.02, 0.0, kelly_fraction=0.15) == 0.0


def test_promoted_pick_is_mirrored_into_the_real_journal_and_settled_with_it(monkeypatch):
    monkeypatch.setattr("scripts.betting.bankroll_loader.get_effective_bankroll", lambda: 1000.0)
    now = datetime(2026, 10, 25, 17, 0, tzinfo=UTC)
    lean = {"market_key": "player_shots_on_target", "bet_type": "Tiri in porta", "selection": "Over 1.5",
            "player": "Nico Gonzalez", "team": "Juventus", "probability_pct": 60.0, "implied_pct": 49.5,
            "edge_pct": 8.0, "odds": 2.02, "book": "1xBet", "tier": "A", "source": "player_floors",
            "price_source": "the-odds-api.com", "priced_at": "2026-10-25T16:40:00+00:00"}
    # (the journal refuses edge_pct > 12: a real LEAN above the cap is flagged and sinks anyway)
    pid = P.journal_lean("Juventus vs Milan", "2026-10-25", lean, "serie_a", placed_at=now)
    # not promoted -> no mirror
    assert P._mirror_if_promoted(pid, {"markets": {}}) is None
    assert BJ.get_pending_bets() == []
    state = {"markets": {"player_shots_on_target": {"status": "promoted"}}}
    rid = P._mirror_if_promoted(pid, state)
    (real,) = BJ.get_pending_bets()
    assert real["bet_id"] == rid and real["stake"] == 15.0 and real["pipeline_status"] == MP.PIPELINE_STATUS
    assert real["extra"]["picks_ref"] == pid and real["extra"]["player"] == "Nico Gonzalez"
    assert real["selection"] == "Nico Gonzalez Over 1.5" and real["odds"] == 2.02
    # a second mirror of the same pick is refused by the journal's own dedup
    assert P._mirror_if_promoted(pid, state) in (None, rid)
    assert len(BJ.get_pending_bets()) == 1
    # the pick settles won -> the real entry settles won on ITS stake
    assert MP.settle_linked(pid, "won", result_score="2-1", closing_odds=1.95) == 1
    (settled,) = BJ.get_settled_bets()
    assert settled["status"] == "won" and settled["profit"] == round(15.0 * 1.02, 2)
    # one CLV definition across the codebase since 2026-09-08: the percent
    # return against the close, which clv_capture, clv_tracker and every row
    # already in the real journal use. _compute_clv was the odd one out, writing
    # a probability difference into the same field.
    assert settled["closing_odds"] == 1.95 and settled["clv_pct"] == round((2.02 / 1.95 - 1) * 100, 2)
    # the paper CLV is no longer a fake 0.0: no closing price -> no claim
    from scripts.betting.bet_journal import _load_journal
    paper = _load_journal(P.PICKS_JOURNAL_PATH)["bets"][pid]
    assert paper["sharp_implied_prob"] is None


def test_settle_picks_settles_the_linked_real_bet_and_re_evaluates(monkeypatch):
    monkeypatch.setattr("scripts.betting.bankroll_loader.get_effective_bankroll", lambda: 1000.0)
    now = datetime(2026, 10, 25, 17, 0, tzinfo=UTC)
    lean = {"market_key": "h2h", "bet_type": "1x2 finale", "selection": "1", "probability_pct": 60.0,
            "implied_pct": 50.0, "edge_pct": 9.0, "odds": 2.0, "book": "best of market", "tier": "A",
            "price_source": "the-odds-api.com", "priced_at": "2026-10-25T16:40:00+00:00"}
    pid = P.journal_lean("Juventus vs Milan", "2026-10-25", lean, "serie_a", placed_at=now)
    assert P._mirror_if_promoted(pid, {"markets": {"h2h": {"status": "promoted"}}})
    calls = []
    monkeypatch.setattr(MP, "evaluate_promotions", lambda *a, **k: calls.append(1))
    summary = P.settle_picks({"Juventus vs Milan": {"home_score": 0, "away_score": 1, "status": "finished",
                                                    "commence_time": "2026-10-25T18:45:00Z"}})
    assert summary["settled"] == 1 and summary["real_settled"] == 1 and calls == [1]
    (real,) = BJ.get_settled_bets()
    assert real["status"] == "lost" and real["profit"] == -real["stake"]


def test_full_time_settler_never_grades_a_promoted_pick(monkeypatch):
    """results_fetcher defaults an unknown market to 'lost': a promoted prop
    in the real journal must be invisible to it."""
    from scripts.data import results_fetcher as RF
    prop = {"bet_id": "x", "match": "Juventus vs Milan", "date": "2026-10-25", "market": "player_shots_on_target",
            "selection": "Nico Gonzalez Over 1.5", "odds": 2.02, "stake": 15.0, "status": "pending",
            "extra": {"picks_ref": "p1"}}
    monkeypatch.setattr(BJ, "get_pending_bets", lambda *a, **k: [prop])
    settled = []
    monkeypatch.setattr(BJ, "settle_bet", lambda *a, **k: settled.append(a) or True)
    out = RF._settle_bets_locked({"Juventus vs Milan": {"home_score": 2, "away_score": 1, "status": "finished"}})
    assert settled == [] and out.get("settled", 0) == 0


# ---- card ----------------------------------------------------------------------
def test_record_card_reads_in_italian_promoted_first():
    assert "Nessuna scelta ancora liquidata" in MP.record_card({"markets": {}})
    st = {"markets": {
        "btts_h1": {"status": "paper", "paper": {"n": 12, "roi_pct": 4.0, "mean_clv_pct": None}, "distance": "12/50 settled"},
        "player_shots_on_target": {"status": "promoted", "paper": {"n": 60, "roi_pct": 16.7, "mean_clv_pct": 1.2},
                                   "real": {"n": 4, "roi_pct": 25.0}},
    }}
    card = MP.record_card(st, html=False)
    lines = card.split("\n")
    assert lines[1].startswith("💰 Tiri in porta giocatore carta n=60 ROI +17% · CLV +1.2% · vera n=4 ROI +25%")
    assert lines[2] == "📝 Goal 1° tempo n=12 ROI +4% · 12/50 settled"
    assert "<b>" not in card and "<b>" in MP.record_card(st, html=True)


def test_bot_record_command_renders(monkeypatch):
    import scripts.pipeline.telegram_bot as tb
    assert "Record mercati" in tb._handle_record()


def test_first_half_pick_grades_from_espn_when_the_timeline_lacks_the_match(monkeypatch, tmp_path):
    """goal_timeline.parquet stopped at 2026-08-24 (Sofascore API challenge):
    every first-half pick would stay pending forever. ESPN's post-match key
    events are the fallback, only for finished matches, once per match."""
    monkeypatch.setattr(P, "GOAL_TIMELINE", tmp_path / "no_timeline.parquet")
    now = datetime(2026, 10, 25, 17, 0, tzinfo=UTC)
    lean = {"market_key": "h2h_h1", "bet_type": "1° tempo 1x2", "selection": "1", "probability_pct": 40.0,
            "implied_pct": 34.0, "edge_pct": 6.0, "odds": 2.9, "book": "Pinnacle", "tier": "A"}
    P.journal_lean("Juventus vs Milan", "2026-10-25", lean, "serie_a", placed_at=now)
    P.journal_lean("Roma vs Lazio", "2026-10-25", dict(lean, selection="2"), "serie_a", placed_at=now)
    calls = []
    monkeypatch.setattr(P, "_first_half_from_espn",
                        lambda league, date, home, away: calls.append((league, date, home, away)) or (1, 0))
    res = {"Juventus vs Milan": {"home_score": 1, "away_score": 2, "status": "finished"},
           "Roma vs Lazio": {"home_score": 0, "away_score": 0, "status": "in_progress"}}
    out = P.settle_picks(res)
    assert out["settled"] == 1 and calls == [("serie_a", "2026-10-25", "Juventus", "Milan")]
    from scripts.betting.bet_journal import get_pending_bets, get_settled_bets
    (won,) = get_settled_bets(journal_path=P.PICKS_JOURNAL_PATH)
    assert won["match"] == "Juventus vs Milan" and won["status"] == "won"      # 1-0 at the break, lost at FT
    assert [b["match"] for b in get_pending_bets(journal_path=P.PICKS_JOURNAL_PATH)] == ["Roma vs Lazio"]


def test_null_simulation_measures_the_sequential_look_not_a_single_one():
    """The gate is re-evaluated after every settlement (settle_picks ->
    evaluate_promotions), so a zero-edge market is promoted the FIRST time it
    crosses. The simulation must reproduce that: first-crossing >= single-look,
    a real edge is caught far more often than the null, and a losing market
    on real stakes is demoted more often than a fair one."""
    null = MP.null_simulation(n_markets=14, max_n=200, sims=600, odds=2.0, edge=0.0, seed=1)
    assert null["first_crossing_by_max_n"] >= null["single_look_at_min"]
    assert 0 < null["single_look_at_min"] < 0.5
    assert null["any_of_n_markets_promoted"] == pytest.approx(
        1 - (1 - null["first_crossing_by_max_n"]) ** 14, abs=1e-3)
    edge = MP.null_simulation(n_markets=14, max_n=200, sims=600, odds=2.0, edge=0.15, seed=1)
    assert edge["first_crossing_by_max_n"] > null["first_crossing_by_max_n"] + 0.3
    vig = MP.null_simulation(n_markets=14, max_n=200, sims=600, odds=2.0, edge=-0.05, seed=1)
    assert vig["demoted_within_real_n"] > null["demoted_within_real_n"]
    assert null["bar"] == MP.PROMOTION_BAR


def test_pick_markets_archive_writes_only_this_cycle_gzipped(tmp_path):
    """PICK_MARKETS_FILE is overwritten every refresh; the archive next to the
    bulk snapshots is what lets a prop record be replayed at another timing."""
    import gzip
    import json
    from datetime import UTC, datetime

    from scripts.data import odds_fetcher as OF
    store = {"events": {"a": {"home": "A", "fetched_at": "x", "bookmakers": []},
                        "b": {"home": "B", "fetched_at": "old", "bookmakers": []}}}
    now = datetime(2026, 9, 6, 15, 0, tzinfo=UTC)
    path = OF._archive_pick_markets(store, ["a", "zzz"], now, "serie_a", snapshot_dir=tmp_path)
    assert path == tmp_path / "pick_markets_20260906_150000.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        got = json.load(fh)
    assert list(got["events"]) == ["a"] and got["league"] == "serie_a"
    assert got["markets"] == list(OF.PICK_EVENT_MARKETS) and got["timestamp"].startswith("2026-09-06T15:00")
    assert OF._archive_pick_markets(store, ["b"], now, "serie_a", snapshot_dir=tmp_path) is not None
    assert OF._archive_pick_markets(store, [], now, "serie_a", snapshot_dir=tmp_path) is None


# ---- incumbent stake ladder -----------------------------------------------------
def test_incumbent_stake_follows_the_since_go_live_record_not_a_constant():
    """Kelly 0.15 was set on a record the current model never produced. An
    incumbent is staked like a freshly promoted market (x PROMOTED_KELLY_SCALE
    on Kelly and cap) until its since-go-live record clears
    INCUMBENT_FULL_STAKE_BAR — the promotion bar's quality legs at the ladder's
    own count of 30. No evaluated record at all fails closed to the half."""
    legacy = "2026-03-01T17:00:00+00:00"
    live = "2026-09-13T17:00:00+00:00"
    assert MP.incumbent_stake_scale("1X2", "Home", {"incumbents": {}}) == (1.0, "")
    assert MP.incumbent_stake_scale("O/U 1.5", "Over 1.5", {"incumbents": {}}) == (MP.PROMOTED_KELLY_SCALE, "incumbent record not evaluated yet")
    # legacy-only record: half, however good the legacy numbers are
    st = MP.evaluate_promotions([], [], real_all=_real_engine("O/U 1.5", "Over 1.5", 60, 0, 1.41, legacy), write=False)
    assert st["incumbents"]["ou_over_1_5"]["stake_scale"] == MP.PROMOTED_KELLY_SCALE
    assert MP.incumbent_stake_scale("O/U 1.5", "Over 1.5", st) == (MP.PROMOTED_KELLY_SCALE, "since go-live 0/30 settled")
    # 30 real bets since go-live that clear every leg of the bar -> full stake
    st = MP.evaluate_promotions([], [], real_all=_real_engine("O/U 1.5", "Over 1.5", 26, 4, 1.41, live,
                                                             clv=[1.2, 3.4, 0.8, 2.9], move=[0.9, -0.2, 0.6, 0.8]), write=False)
    scale, why = MP.incumbent_stake_scale("O/U 1.5", "Over 1.5", st)
    assert scale == 1.0 and why.startswith("since go-live n=30 ROI +") and "bar cleared" in why
    # 30 since go-live at the demotion bar -> half, and the card says so
    st = MP.evaluate_promotions([], [], real_all=_real_engine("O/U 1.5", "Over 1.5", 15, 15, 1.41, live), write=False)
    scale, why = MP.incumbent_stake_scale("O/U 1.5", "Over 1.5", st)
    assert scale == MP.PROMOTED_KELLY_SCALE and "demotion bar" in why
    assert ("puntata ×0.5 finché 30 vere dal go-live hanno ROI > 0 e movimento linea z ≥ 2.5"
            in MP.record_card(st, html=False))
    # a promoted mirror since go-live is not the engine's record
    mirror = [dict(b, extra={"picks_ref": "x"}, pipeline_status=MP.PIPELINE_STATUS)
              for b in _settled("O/U 1.5", 30, 0, odds=1.41, placed=live)]
    st = MP.evaluate_promotions([], [], real_all=mirror, write=False)
    assert st["incumbents"]["ou_over_1_5"]["stake_scale"] == MP.PROMOTED_KELLY_SCALE


def test_full_stake_reads_the_line_move_as_the_quality_leg_with_ROI_as_a_floor():
    """The fourth correction to this ladder, each because the leg being read was
    the wrong one:

      - `should_demote` alone (ROI < -10% or z < -1) let ROI -1.3% double the stake;
      - ROI > 0 alone let n=30 ROI +17.5% z +1.82 through — positive, and noise;
      - z >= 2.5 on the RETURN needed a +28.1% ROI run over 30 bets to clear.
        On the live journal that is ~648 settled bets, and simulated on the real
        odds mix it fired 7.4% of the time and got WORSE with volume. A gate that
        only luck opens is broken, not strict;
      - beat-the-close, which looked like the answer for one commit, is ~80% the
        same-moment spread between our best-of-N entry and the one sharp book the
        close is read from. Decomposed on the live journal 2026-09-08: of O/U
        1.5 Over's +2.61%, +2.07 is spread (0 of 48 negative) and -0.04 is the
        line moving. Its variance is therefore near zero and its t-statistic
        near unbounded (+9.98 at n=48, +16.11 at n=39), so it clears for any
        market where we shop books — the engine agreeing with its own entry edge.

    So the quality leg is the t-statistic of the sharp line's MOVEMENT between
    entry and close, and ROI > 0 is a floor. The record below is the shape of
    the real O/U 1.5 book — a return that says nothing yet — and the return rule
    and this one disagree about it, which is the point."""
    live = "2026-09-13T17:00:00+00:00"
    # 22/30 at 1.41 = ROI +3.4%, return z +0.30; line move +0.51% at z +6.34
    real_shape = _real_engine("O/U 1.5", "Over 1.5", 22, 8, 1.41, live, clv=[1.2, 3.4, 0.8, 2.9], move=[0.9, -0.2, 0.6, 0.8])
    rec = MP.market_record(real_shape)["O/U 1.5"]
    assert rec["n"] == 30 and rec["roi_pct"] > 0
    # the two rules genuinely disagree — this is the true positive, computed live
    assert rec["z"] < MP.PROMOTION_BAR["min_z"], "precondition: the return-z rule BLOCKS this"
    assert MP.bar_misses(rec, {**MP.PROMOTION_BAR, "min_settled": 30}) == [f"z {rec['z']:.2f} < 2.5"]
    assert MP.full_stake_misses(rec) == [], "and the line-move rule clears it"

    got = MP.incumbent_records(real_shape)["ou_over_1_5"]
    assert got["stake_scale"] == 1.0 and "bar cleared" in got["stake_reason"]
    assert "line move +0.51%" in got["stake_reason"]
    # the card shows BOTH halves: beat-the-close is mostly our shopping, the
    # line move is the market coming to our side, and only the second gates
    card = MP.record_card(MP.evaluate_promotions([], [], real_all=real_shape, write=False), html=False)
    assert "CLV +2.1%" in card
    assert f"linea {rec['mean_clv_move_pct']:+.2f}% (z {rec['clv_move_z']:+.1f})" in card

    # ROI is a FLOOR: the line moving our way while we lose money is not full stake
    losing = MP.market_record(_real_engine("O/U 1.5", "Over 1.5", 21, 9, 1.41, live,
                                           clv=[1.2, 3.4, 0.8, 2.9], move=[0.9, -0.2, 0.6, 0.8]))["O/U 1.5"]
    assert losing["roi_pct"] < 0 and losing["clv_move_z"] > MP.INCUMBENT_FULL_STAKE_BAR["min_clv_move_z"]
    assert MP.full_stake_misses(losing) == ["ROI -1.3%"]

    # a move that is positive but not significant does not clear
    noisy = MP.market_record(_real_engine("O/U 1.5", "Over 1.5", 22, 8, 1.41, live,
                                          move=[-9.0, 11.0, -8.0, 10.0]))["O/U 1.5"]
    assert noisy["mean_clv_move_pct"] > 0 and noisy["clv_move_z"] < MP.INCUMBENT_FULL_STAKE_BAR["min_clv_move_z"]
    assert any("line-move z" in m for m in MP.full_stake_misses(noisy))

    # a big, significant beat-the-close with a line that never moved is the
    # shape the previous rule cleared and this one must not
    spread_only = MP.market_record(_real_engine("O/U 1.5", "Over 1.5", 22, 8, 1.41, live,
                                                clv=[2.0, 2.1, 2.05, 2.15],
                                                move=[0.05, -0.04, 0.03, -0.05]))["O/U 1.5"]
    assert spread_only["clv_z"] > 20, "precondition: the beat-the-close rule cleared this"
    assert MP.full_stake_misses(spread_only), "the line never moved"

    # a negative move is named as the move, not as its z
    bad = MP.market_record(_real_engine("O/U 1.5", "Over 1.5", 22, 8, 1.41, live,
                                        move=[-1.2, -3.4, -0.8, -2.9]))["O/U 1.5"]
    assert MP.full_stake_misses(bad) == ["line move -2.09%", f"line-move z {bad['clv_move_z']:.2f} < 2.5"]

    # NO same-book closing prices BLOCKS — the opposite of PROMOTION_BAR, which
    # waives CLV below min_clv_n. This gate reads the move, so absence of it is
    # absence of evidence.
    blind = MP.market_record(_real_engine("O/U 1.5", "Over 1.5", 22, 8, 1.41, live))["O/U 1.5"]
    assert blind["n_clv_move"] == 0 and MP.bar_misses(blind, {**MP.PROMOTION_BAR, "min_settled": 30, "min_z": 0.0}) == []
    assert MP.full_stake_misses(blind) == ["0/20 same-book entry+close"]
    assert MP.incumbent_records(_real_engine("O/U 1.5", "Over 1.5", 22, 8, 1.41, live))["ou_over_1_5"]["stake_scale"] \
        == MP.PROMOTED_KELLY_SCALE

    # the count leg still short-circuits ahead of everything
    short = MP.incumbent_records(_real_engine("O/U 1.5", "Over 1.5", 20, 9, 1.41, live,
                                              clv=[1.2, 3.4, 0.8, 2.9], move=[0.9, -0.2, 0.6, 0.8]))["ou_over_1_5"]
    assert short["stake_scale"] == MP.PROMOTED_KELLY_SCALE and short["stake_reason"] == "since go-live 29/30 settled"


def test_engine_halves_an_incumbent_stake_until_the_record_earns_it(tmp_path):
    from scripts.betting.betting_unified import UnifiedBettingEngine

    def make(engine):
        # in-band O/U 2.5 shape from test_edge_band_config: 8.3pp edge, odds 2.45, a Saturday
        return engine._make_bet("Udinese vs Lazio", "2026-09-05", "O/U 2.5", "Over 2.5",
                                0.483, 0.40, 2.45, "Pinnacle", 2.45, 2.40, 5, min_edge_override=7.0)

    half = make(UnifiedBettingEngine())                      # no state file on disk -> fail closed
    assert half is not None and half.stake_scale == MP.PROMOTED_KELLY_SCALE
    assert half.stake_note == "incumbent record not evaluated yet"
    live = "2026-09-13T17:00:00+00:00"
    MP.evaluate_promotions([], [], real_all=_real_engine("O/U 2.5", "Over 2.5", 19, 11, 2.47, live,
                                                        clv=[1.2, 3.4, 0.8, 2.9], move=[0.9, -0.2, 0.6, 0.8]))
    full = make(UnifiedBettingEngine())
    assert full.stake_scale == 1.0 and full.stake_pct == pytest.approx(half.stake_pct * 2, abs=0.02)
    assert full.stake_pct < full.stake_amount / full.stake_amount * 2.5   # under the cap, so the ratio is exact
    # a non-incumbent bet is untouched
    other = UnifiedBettingEngine()._make_bet("Udinese vs Lazio", "2026-09-05", "1X2", "Home",
                                             0.50, 0.44, 2.45, "Pinnacle", 2.45, 2.40, 5, min_edge_override=3.0)
    assert other is None or other.stake_scale == 1.0


def test_a_real_settlement_alone_scores_the_gate_and_pushes_the_stake_card(tmp_path, monkeypatch):
    """Until 2026-09-08 evaluate_promotions() ran from ONE place: inside
    settle_picks(), the PAPER path, and only when a paper pick settled. Real
    O/U bets settle through settle_bets() straight off the results dict while
    paper props wait on player stats that land 14h+ later, so a run that
    settled real money and no paper pick left the incumbent ladder un-scored:
    no stake card, and the next slip staked off a stale stake_scale. The real
    path must score it on its own, with the paper journal empty."""
    import json as _json

    import scripts.data.results_fetcher as rf
    from scripts.pipeline import notify as N

    live = "2026-09-13T17:00:00+00:00"
    # The state on disk says HALF (the record had not earned full stake yet)...
    MP.evaluate_promotions([], [], real_all=_real_engine("O/U 1.5", "Over 1.5", 2, 1, 1.41, live))
    on_disk = _json.loads(MP.STATE_PATH.read_text())
    assert on_disk["incumbents"]["ou_over_1_5"]["stake_scale"] == MP.PROMOTED_KELLY_SCALE

    # ...and the real journal now holds 30 settled bets since go-live that
    # clear INCUMBENT_FULL_STAKE_BAR, which is a stake_up. The fixture tracks the
    # ladder: this test is about what a settled REAL bet TRIGGERS, so it wants
    # a record that unambiguously earns the transition under whatever the
    # current bar is. test_full_stake_needs_the_WHOLE_promotion_bar... owns
    # the threshold itself.
    earned = _real_engine("O/U 1.5", "Over 1.5", 26, 4, 1.41, live, clv=[1.2, 3.4, 0.8, 2.9], move=[0.9, -0.2, 0.6, 0.8])
    BJ.JOURNAL_PATH.write_text(_json.dumps(
        {"metadata": {}, "bets": {f"b{i}": b for i, b in enumerate(earned)}}))
    assert not P.PICKS_JOURNAL_PATH.exists()

    pushed: list = []
    monkeypatch.setattr(N, "notify_market_promotion", lambda tr: pushed.append(tr))
    monkeypatch.setattr(rf, "DATA_DIR", tmp_path)
    # the settlement arithmetic is another test's job; this one is about what
    # a settled REAL bet triggers, so the locked inner call is a stand-in
    monkeypatch.setattr(rf, "_settle_bets_locked", lambda results: {"settled": 1, "pending": 0})

    out = rf.settle_bets({})

    assert out == {"settled": 1, "pending": 0}          # the summary is passed through
    after = _json.loads(MP.STATE_PATH.read_text())
    assert after["incumbents"]["ou_over_1_5"]["stake_scale"] == 1.0
    assert len(pushed) == 1 and pushed[0][0]["kind"] == "stake_up"
    assert pushed[0][0]["market"] == "ou_over_1_5" and pushed[0][0]["n"] == MP.INCUMBENT_FULL_STAKE_MIN_N

    # idempotent: the paper path calling it again in the same run pushes nothing
    MP.evaluate_promotions()
    assert len(pushed) == 1
    # and a run that settled nothing real must not touch the gate at all
    monkeypatch.setattr(rf, "_settle_bets_locked", lambda results: {"settled": 0, "pending": 3})
    monkeypatch.setattr(MP, "evaluate_promotions",
                        lambda *a, **k: pytest.fail("scored the gate on a no-op settlement"))
    rf.settle_bets({})


def test_api_market_record_serves_the_same_state_as_the_bot_card(tmp_path):
    """/money renders the gate from /api/market-record's function; it must read the
    same derived file the Telegram card reads, with names and thresholds."""
    import web.app as appmod
    real = _real_engine("O/U 1.5", "Over 1.5", 35, 12, 1.41, "2026-03-01T17:00:00+00:00", clv=2.4)
    MP.evaluate_promotions(_settled("btts_h1", 10, 10), [], real_all=real, now=datetime(2026, 9, 14, tzinfo=UTC))
    r = appmod.app.test_client().get("/api/market-record")
    assert r.status_code == 200
    d = r.get_json()
    assert d["bar"] == MP.PROMOTION_BAR and d["updated_at"].startswith("2026-09-14")
    # the ladder keeps its own count (30) and the bar's quality legs —
    # asserted against the constant, so the page cannot drift from the gate
    assert d["full_stake_min_n"] == MP.INCUMBENT_FULL_STAKE_MIN_N == 30
    assert d["full_stake_bar"]["min_clv_move_z"] == MP.PROMOTION_BAR["min_z"] == 2.5
    assert "min_z" not in d["full_stake_bar"], "the ladder's quality leg is CLV, not the return"
    assert [i["key"] for i in d["incumbents"]] == ["ou_over_1_5", "ou_over_2_5"]   # both, always
    inc = d["incumbents"][0]
    assert inc["name"] == "Over 1.5 (motore)"
    assert inc["real"]["n"] == 47 and not inc["bar_passed"] and inc["stake_scale"] == MP.PROMOTED_KELLY_SCALE
    assert inc["real_since_live"]["n"] == 0
    (mk,) = d["markets"]
    assert mk["key"] == "btts_h1" and mk["name"] == "Goal 1° tempo" and mk["status"] == "paper" and mk["distance"] == "20/50 settled"


def test_api_open_bets_lists_every_pending_real_bet_with_its_reason_and_flags_early_ones(monkeypatch):
    """The Open Bets card on /money reads this payload: every pending entry in
    the real journal with the arithmetic that put it there, an early flag when
    it was journaled > 24h before kickoff, and the slip's not-yet-journaled
    selections as candidates."""
    import web.app as appmod
    BJ.add_bet({"match": "Lazio vs Milan", "date": "2026-09-12", "league": "serie_a", "market": "O/U 1.5",
                "selection": "Over 1.5", "model_prob": 0.784, "sharp_implied_prob": 0.6993, "edge_pct": 5.08,
                "odds": 1.39, "bookmaker": "Alt totals book", "pinnacle_odds": 1.35, "stake": 21.76,
                "confidence": "STRONG", "status": "pending", "placed_at": "2026-09-06T08:30:40+00:00",
                "match_kickoff_at": "2026-09-12T10:00:00+00:00", "pipeline_status": "current"})
    BJ.add_bet({"match": "Bologna vs Sassuolo", "date": "2026-09-06", "league": "serie_a", "market": "O/U 2.5",
                "selection": "Over 2.5", "model_prob": 0.52, "sharp_implied_prob": 0.44, "edge_pct": 8.0,
                "odds": 2.3, "bookmaker": "bet365", "stake": 10.0, "confidence": "STANDARD", "status": "pending",
                "placed_at": "2026-09-06T09:30:00+00:00", "match_kickoff_at": "2026-09-06T10:00:00+00:00"})
    monkeypatch.setattr(appmod, "_load_json", lambda path, default=None: (
        {"generated_at": "2026-09-06T08:30:41+00:00", "selected_bets": [
            {"match": "Lazio vs Milan", "market": "O/U 1.5", "selection": "Over 1.5", "best_odds": 1.39, "stake_amount": 21.76},
            {"match": "Napoli vs Bologna", "date": "2026-09-13", "market": "O/U 1.5", "selection": "Over 1.5",
             "best_odds": 1.36, "best_bookmaker": "Alt totals book", "stake_amount": 10.0, "edge_pct": 4.2,
             "model_prob": 0.77, "confidence_tier": "STRONG", "stake_scale": 0.5, "stake_note": "since go-live 0/30 settled"}]}
        if str(path).endswith("unified_bet_slip.json")
        else {"matches": {"Lazio vs Milan": {"commence_time": "2026-09-12T10:00:00Z"},
                          "Bologna vs Sassuolo": {"commence_time": "2026-09-06T10:00:00Z"}}}
        if str(path).endswith("odds_full.json") else (default if default is not None else {})))
    monkeypatch.setattr(appmod, "compute_current_bankroll", lambda cfg: {"current_balance": 1000.0, "pending_stakes": 31.76}, raising=False)
    client = appmod.app.test_client()
    d = client.get("/api/open-bets").get_json()
    assert d["count"] == 2 and d["total_stake"] == 31.76 and d["early_count"] == 1
    lazio, bologna = [b for b in d["bets"] if b["match"] == "Lazio vs Milan"][0], [b for b in d["bets"] if b["match"] == "Bologna vs Sassuolo"][0]
    assert lazio["early"] and lazio["hours_before_kickoff"] == pytest.approx(145.5, abs=0.1)
    assert not bologna["early"] and bologna["hours_before_kickoff"] == 0.5
    assert lazio["band"]["shrinkage"] == 0.6 and lazio["band"]["min_edge_pct"] == 5.0 and lazio["to_return"] == pytest.approx(30.25, abs=0.01)
    why = " ".join(lazio["why"])
    assert "78.4%" in why and "69.9%" in why and "+8.5pp" in why and "×0.6 shrinkage" in why and "Best price 1.39" in why
    assert bologna["band"]["min_edge_pct"] == 7.0 and bologna["band"]["max_edge_pct"] == 10.0
    assert [c["match"] for c in d["candidates"]] == ["Napoli vs Bologna"]      # Lazio is already journaled
    assert d["candidates"][0]["stake_scale"] == 0.5
    assert client.get("/open-bets").status_code == 301                         # the old page is a bookmark on Money
    assert client.get("/value-bets").status_code == 404                        # the duplicate page is gone


# ---------------------------------------------------------------------------
# Rung zero: an incumbent is PAPER until it has evidence against the price
# ---------------------------------------------------------------------------

def _ou_meta(models_dir, line_str, verdict):
    models_dir.mkdir(parents=True, exist_ok=True)
    body = {"market_benchmark": {"verdict": verdict}} if verdict else {}
    (models_dir / f"ou_{line_str}_catboost_metadata.json").write_text(json.dumps(body))


_TAKEABLE = {"price_source": "the-odds-api.com", "price_age_h": 0.1, "takeable_price": True}
_FIXTURE_FILE = {"price_source": "football-data.co.uk", "price_age_h": 46.0, "takeable_price": False}


def _engine_paper(n_won, n_lost, market="O/U 1.5", selection="Over 1.5", odds=1.41,
                  placed="2026-12-13T17:00:00+00:00", league="serie_a", extra=_TAKEABLE):
    rows = []
    for i in range(n_won + n_lost):
        won = i < n_won
        rows.append({"market": market, "selection": selection, "status": "won" if won else "lost",
                     "stake": 10.0, "odds": odds, "profit": round(10 * (odds - 1), 2) if won else -10.0,
                     "placed_at": placed, "league": league, "pipeline_status": "paper",
                     "extra": dict(extra) if extra is not None else None})
    return rows


def test_an_incumbent_is_paper_until_the_model_beats_the_price_or_the_paper_record_clears_the_bar(tmp_path):
    models = tmp_path / "over_under"
    # no model on disk at all: paper, and the reason says what is missing
    ok, why = MP.price_evidence("ou_over_1_5", None, models)
    assert not ok and why.startswith("paper: the serving model carries no market benchmark")

    # the measured state of 2026-12-05: 2.5 loses to the market, 1.5 cannot be measured
    _ou_meta(models, "2_5", "no_edge")
    _ou_meta(models, "1_5", "no_prices")
    assert MP.price_evidence("ou_over_2_5", None, models) == (
        False, "paper: the model does not beat the market price out of fold; paper record 0/50 settled")
    ok, why = MP.price_evidence("ou_over_1_5", None, models)
    assert not ok and "no price history" in why

    # (a) the trainer's benchmark flips the line to real
    _ou_meta(models, "2_5", "beats_market")
    assert MP.price_evidence("ou_over_2_5", None, models)[0] is True

    # (b) a paper record that clears PROMOTION_BAR does it without the benchmark...
    cleared = MP.market_record([dict(b, market="k") for b in _engine_paper(58, 2)])["k"]
    assert not MP.bar_misses(cleared)
    ok, why = MP.price_evidence("ou_over_1_5", cleared, models)
    assert ok and "paper record cleared the bar (n=60" in why
    # ...and one that does not (a good-looking 30 bets) leaves it on paper
    thin = MP.market_record([dict(b, market="k") for b in _engine_paper(28, 2)])["k"]
    ok, why = MP.price_evidence("ou_over_1_5", thin, models)
    assert not ok and "paper record 30/50 settled" in why


def test_the_gate_writes_real_stakes_per_incumbent_and_announces_only_the_flip(tmp_path, monkeypatch):
    models, state_path, cards = tmp_path / "over_under", tmp_path / "market_promotion.json", []
    import scripts.pipeline.notify as N
    monkeypatch.setattr(N, "notify_market_promotion", lambda transitions: cards.append(transitions))
    _ou_meta(models, "1_5", "no_prices")
    _ou_meta(models, "2_5", "no_edge")

    def run(paper):
        return MP.evaluate_promotions([], [], real_all=[], path=state_path, engine_paper=paper, models_dir=models)

    st = run([])
    assert st["incumbents"]["ou_over_1_5"]["real_stakes"] is False
    assert st["incumbents"]["ou_over_2_5"]["benchmark_verdict"] == "no_edge"
    assert MP.real_stakes_allowed("O/U 1.5", "Over 1.5", st)[0] is False
    assert cards == [], "the first evaluation is a state, not a transition"

    # an EPL paper bet and a bet from before the go-live are not this market's record
    noise = _engine_paper(58, 2, league="premier_league") + _engine_paper(58, 2, placed="2026-05-13T17:00:00+00:00")
    st = run(noise)
    assert st["incumbents"]["ou_over_1_5"]["paper_since_live"]["n"] == 0 and cards == []

    # a winning record on prices nobody could take (the free fixtures file,
    # sampled days before kickoff), or on prices that were never dated, is a
    # record to look at: it unlocks nothing
    old_prices = _engine_paper(58, 2, extra=_FIXTURE_FILE) + _engine_paper(58, 2, extra=None)
    st = run(noise + old_prices)
    row = st["incumbents"]["ou_over_1_5"]
    assert row["real_stakes"] is False and row["paper_since_live"]["n"] == 0
    assert row["paper_indicative_since_live"]["n"] == 120
    assert row["real_stakes_reason"].endswith("120 more settled on old prices, not counted") and cards == []

    st = run(noise + old_prices + _engine_paper(58, 2))
    row = st["incumbents"]["ou_over_1_5"]
    assert row["real_stakes"] is True and row["paper_since_live"]["n"] == 60
    assert row["paper_indicative_since_live"]["n"] == 120 and "old prices" not in row["real_stakes_reason"]
    assert MP.real_stakes_allowed("O/U 1.5", "Over 1.5", st)[0] is True
    assert MP.real_stakes_allowed("O/U 2.5", "Over 2.5", st)[0] is False, "the other line earned nothing"
    assert [t["kind"] for t in cards[-1]] == ["to_real"] and cards[-1][0]["market"] == "ou_over_1_5"

    n_cards = len(cards)
    run(noise + _engine_paper(58, 2))
    assert len(cards) == n_cards, "a steady state never re-pushes"


def test_no_evaluated_state_is_paper_and_a_non_incumbent_is_not_this_gates_business():
    assert MP.real_stakes_allowed("O/U 1.5", "Over 1.5", {"incumbents": {}}) == (
        False, "paper: incumbent record not evaluated yet")
    assert MP.real_stakes_allowed("O/U 1.5", "Over 1.5", {"incumbents": {"ou_over_1_5": {"stake_scale": 0.5}}})[0] is False
    assert MP.real_stakes_allowed("1X2", "Home", {"incumbents": {}}) == (True, "")


def _ou_bet(engine, market="O/U 2.5", selection="Over 2.5", match="Udinese vs Lazio", min_edge=7.0):
    return engine._make_bet(match, "2026-12-13", market, selection,
                            0.483, 0.40, 2.45, "Pinnacle", 2.45, 2.40, 5, min_edge_override=min_edge)


def _kickoff_in(*, minutes: float) -> str:
    from datetime import UTC, datetime, timedelta

    return (datetime.now(UTC) + timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")


def test_the_engine_selects_an_unearned_incumbent_on_paper_and_no_real_path_sees_it(tmp_path, monkeypatch):
    """The split happens where a selection becomes money (generate_bet_slip):
    a paper bet is in slip.paper_bets, never in slip.bets or the slip totals,
    lands in the PAPER journal at the flat stake, and the real journal stays empty."""
    import scripts.betting.betting_unified as BU

    monkeypatch.setattr(BU, "UPCOMING", tmp_path)
    monkeypatch.setattr(BU, "run_paper_track", lambda: 0)
    monkeypatch.setattr("scripts.betting.picks.build_picks", lambda *a, **k: None)

    models = tmp_path / "over_under"
    _ou_meta(models, "2_5", "no_edge")
    _ou_meta(models, "1_5", "no_prices")
    MP.evaluate_promotions([], [], real_all=[], engine_paper=[], models_dir=models)

    engine = BU.UnifiedBettingEngine()
    paper = _ou_bet(engine)
    assert paper is not None and paper.paper is True
    assert paper.paper_reason.startswith("paper: the model does not beat the market price")
    # anything that is not an incumbent is not this gate's business
    other = engine._make_bet("Udinese vs Lazio", "2026-12-13", "1X2", "Home",
                             0.50, 0.44, 2.45, "Pinnacle", 2.45, 2.40, 5, min_edge_override=3.0)
    assert other is None or other.paper is False

    # the T-30 of this bet's own match: the kickoff is half an hour away
    paper.kickoff = _kickoff_in(minutes=30)
    paper.priced_at, paper.price_source = _kickoff_in(minutes=-5), "the-odds-api.com"
    (tmp_path / "odds_full.json").write_text(json.dumps({"matches": {paper.match: {"commence_time": paper.kickoff}}}))

    slip = engine.generate_bet_slip([paper])
    assert slip.bets == [] and slip.paper_bets == [paper]
    assert slip.total_stake == 0 and slip.exposure_pct == 0 and slip.n_matches == 0

    path = BU.save_bet_slip(slip, [paper])
    saved = json.loads(path.read_text())
    assert saved["selected_bets"] == [] and saved["summary"]["total_stake"] == 0
    assert [b["selection"] for b in saved["paper_bets"]] == ["Over 2.5"]

    real = BJ.get_pending_bets()
    on_paper = BJ.get_pending_bets(journal_path=BJ.PAPER_JOURNAL_PATH)
    assert real == [], "an unearned market reached the real journal"
    assert len(on_paper) == 1 and on_paper[0]["stake"] == BU.PAPER_STAKE
    assert on_paper[0]["pipeline_status"] == "paper" and on_paper[0]["league"] == "serie_a"
    assert on_paper[0]["extra"]["takeable_price"] is True and on_paper[0]["extra"]["price_age_h"] < 0.2
    assert MP.counts_toward_price_evidence(on_paper[0])


def test_once_the_price_is_beaten_the_same_bet_is_real_money_again(tmp_path):
    import scripts.betting.betting_unified as BU

    models = tmp_path / "over_under"
    _ou_meta(models, "2_5", "beats_market")
    MP.evaluate_promotions([], [], real_all=[], engine_paper=[], models_dir=models)
    engine = BU.UnifiedBettingEngine()
    bet = _ou_bet(engine)
    assert bet.paper is False and bet.paper_reason == ""
    # the other line earned nothing: still paper, on the same engine and state
    assert _ou_bet(engine, "O/U 1.5", "Over 1.5") is None or _ou_bet(engine, "O/U 1.5", "Over 1.5").paper is True
    slip = engine.generate_bet_slip([bet])
    assert slip.bets == [bet] and slip.paper_bets == [] and slip.total_stake == bet.stake_amount


def test_no_promotion_state_on_disk_means_paper_not_real(tmp_path):
    import scripts.betting.betting_unified as BU

    bet = _ou_bet(BU.UnifiedBettingEngine())            # MP.STATE_PATH points at an empty tmp_path
    assert bet.paper is True and bet.paper_reason == "paper: incumbent record not evaluated yet"


# ---------------------------------------------------------------------------
# the paper record is the gate to real money: what it may and may not hold
# (independent review of the rung-zero commits, 2026-12-04)
# ---------------------------------------------------------------------------


def _paper_engine(tmp_path, verdicts=(("2_5", "no_edge"), ("1_5", "no_prices"))):
    import scripts.betting.betting_unified as BU

    models = tmp_path / "over_under"
    for line, verdict in verdicts:
        _ou_meta(models, line, verdict)
    MP.evaluate_promotions([], [], real_all=[], engine_paper=[], models_dir=models)
    return BU, BU.UnifiedBettingEngine()


def test_a_paper_selection_is_journaled_at_its_own_matchs_t30_not_days_early(tmp_path):
    """The engine prices the whole slate on every run. Sunday's selection went
    into the paper journal on Friday, at Friday's price, and kept that
    ``placed_at``: the record that unlocks real stakes was built on the timing
    measured at -5% (against +63% inside 24h)."""
    BU, engine = _paper_engine(tmp_path)
    tonight, sunday, unknown = (_ou_bet(engine, match=m) for m in ("Udinese vs Lazio", "Roma vs Milan", "Como vs Pisa"))
    tonight.kickoff = _kickoff_in(minutes=30)
    sunday.kickoff = _kickoff_in(minutes=48 * 60)
    assert unknown.kickoff == ""                       # no kickoff known: fail closed

    assert BU.journal_paper_bets([tonight, sunday, unknown]) == 1
    assert [b["match"] for b in BJ.get_pending_bets(journal_path=BJ.PAPER_JOURNAL_PATH)] == ["Udinese vs Lazio"]

    # a match that has already kicked off is not a bet any more
    tonight.kickoff = _kickoff_in(minutes=-5)
    sunday.kickoff = _kickoff_in(minutes=179)
    assert BU.journal_paper_bets([tonight, sunday]) == 1
    assert BU.JOURNAL_WINDOW_H == __import__("scripts.betting.picks", fromlist=["x"]).PICK_JOURNAL_WINDOW_H


def test_a_paper_selection_the_engine_drops_before_kickoff_does_not_count(tmp_path):
    """Real bets are superseded when a later run no longer selects them; the
    paper journal had no such pass, so a dropped selection settled and counted
    toward the bar."""
    BU, engine = _paper_engine(tmp_path)
    kept, dropped = _ou_bet(engine, match="Udinese vs Lazio"), _ou_bet(engine, match="Roma vs Milan")
    later = _ou_bet(engine, match="Como vs Pisa")
    kickoffs = {kept.match: _kickoff_in(minutes=40), dropped.match: _kickoff_in(minutes=40),
                later.match: _kickoff_in(minutes=20 * 60)}
    for bet in (kept, dropped, later):
        bet.kickoff = kickoffs[bet.match]
    assert BU.journal_paper_bets([kept, dropped], kickoffs=kickoffs) == 2
    # a gated league's paper candidate in the same journal is another track's business
    BJ.add_bet({"match": "Arsenal vs Chelsea", "date": "2026-12-13", "market": "O/U 2.5", "selection": "Over 2.5",
                "odds": 2.0, "stake": 10.0, "league": "premier_league", "pipeline_status": "paper"},
               journal_path=BJ.PAPER_JOURNAL_PATH)
    kickoffs["Arsenal vs Chelsea"] = _kickoff_in(minutes=40)

    # the next cycle (a late team sheet re-fires the T-30): one selection is gone
    assert BU.journal_paper_bets([kept], kickoffs=kickoffs) == 1

    rows = {b["match"]: b for b in BJ._load_journal(BJ.PAPER_JOURNAL_PATH)["bets"].values()}
    assert rows["Udinese vs Lazio"]["status"] == "pending"
    assert rows["Roma vs Milan"]["status"] == "voided"
    assert rows["Roma vs Milan"]["void_reason"] == "dropped by the engine before kickoff"
    assert rows["Arsenal vs Chelsea"]["status"] == "pending"
    # voided is not a result: the market's record does not move
    settled = BJ.get_settled_bets(journal_path=BJ.PAPER_JOURNAL_PATH)
    assert MP.market_record([dict(b, market="ou_over_2_5") for b in settled]) == {}
    # without the run's kickoffs nothing is withdrawn (a caller that priced nothing has no opinion)
    assert BU.journal_paper_bets([]) == 0
    assert rows["Udinese vs Lazio"]["status"] == "pending"


def test_a_paper_selection_takes_no_slot_from_a_real_one(tmp_path):
    """One line has earned real stakes, the other has not, both are in band on
    the same match: one book would keep only the higher-ranked selection."""
    BU, engine = _paper_engine(tmp_path, verdicts=(("2_5", "beats_market"), ("1_5", "no_prices")))
    real = _ou_bet(engine, "O/U 2.5", "Over 2.5")
    # the 1.5 line is shrunk toward the market (line_shrinkage), so the same
    # raw gap is a +5.0 edge there: priced with that line's own floor
    paper = _ou_bet(engine, "O/U 1.5", "Over 1.5", min_edge=3.0)
    assert real.paper is False and paper.paper is True
    assert engine.cfg.max_bets_per_match == 1

    together = engine.optimize_portfolio([real, paper])
    assert len(together) == 1                          # the old run(): one of the two is lost

    selected_real, selected_paper = engine.select_books([real, paper])
    assert selected_real == [real] and selected_paper == [paper]
    slip = engine.generate_bet_slip(selected_real + selected_paper)
    assert slip.bets == [real] and slip.paper_bets == [paper]
    # the AVOID rebuild passes the same list again: no selection is listed twice
    assert engine.generate_bet_slip(selected_real + selected_paper).paper_bets == [paper]


def test_a_promoted_pick_market_never_mirrors_the_engines_own_line(tmp_path):
    """The pick engine files Over 1.5 / Over 2.5 under ``totals``. Promoted,
    that market would have put the incumbents into the REAL journal at half
    Kelly: below rung zero, or twice once the engine stakes them itself."""
    entry = {"match": "Udinese vs Lazio", "date": "2026-12-13", "market": "totals", "selection": "Over 2.5",
             "model_prob": 0.62, "odds": 2.05, "stake": 10.0, "edge_pct": 6.0, "pipeline_status": "pick",
             "extra": {"takeable_price": True}}
    assert MP.incumbent_for_pick(entry) == "ou_over_2_5"
    assert MP.incumbent_for_pick(dict(entry, selection="Over 1.5")) == "ou_over_1_5"
    assert MP.journal_promoted(entry, "pick-1", bankroll=1000.0) is None
    assert BJ.get_pending_bets() == []

    # any other totals pick, and any other market, is mirrored as before
    for other in (dict(entry, selection="Under 2.5"), dict(entry, selection="Over 3.5"),
                  dict(entry, market="totals_h1", selection="Over 1.5")):
        assert MP.incumbent_for_pick(other) is None
    assert MP.journal_promoted(dict(entry, selection="Under 2.5"), "pick-2", bankroll=1000.0)
    assert [b["selection"] for b in BJ.get_pending_bets()] == ["Under 2.5"]


def _odds_row(*, kickoff_min=30, priced_min_ago: float | None = 5, source="the-odds-api.com"):
    row = {"commence_time": _kickoff_in(minutes=kickoff_min), "source": source}
    if priced_min_ago is not None:
        row["priced_at"] = _kickoff_in(minutes=-priced_min_ago)
    return row


def test_a_price_nobody_can_take_any_more_is_never_real_money(tmp_path):
    """With no Odds API capture the engine prices the free fixtures file
    (sampled twice a week) or the last copy on disk. The fetcher warned "do not
    commit bets at these prices" and nothing between it and the real journal
    asked how old the price was."""
    BU, engine = _paper_engine(tmp_path, verdicts=(("2_5", "beats_market"), ("1_5", "no_prices")))
    matches = ("Udinese vs Lazio", "Roma vs Milan", "Como vs Pisa", "Torino vs Genoa")
    fresh, fixture_file, undated, unknown_match = (_ou_bet(engine, match=m) for m in matches)
    assert all(b.paper is False for b in (fresh, fixture_file, undated, unknown_match))
    odds_full = {
        fresh.match: _odds_row(),
        fixture_file.match: _odds_row(priced_min_ago=46 * 60, source="football-data.co.uk"),
        undated.match: _odds_row(priced_min_ago=None),
    }
    bets = [fresh, fixture_file, undated, unknown_match]
    assert engine.stamp_prices(bets, odds_full) == 3

    assert fresh.paper is False and fresh.price_source == "the-odds-api.com" and fresh.kickoff
    assert fixture_file.paper is True
    assert fixture_file.paper_reason == "paper: the price (football-data.co.uk) was sampled 46h ago, nobody can take it now"
    assert undated.paper is True and undated.paper_reason.endswith("carries no timestamp, it cannot be aged")
    assert unknown_match.paper is True, "a bet whose odds row is gone is not money either"

    real, paper = engine.select_books(bets)
    slip = engine.generate_bet_slip(real + paper)
    assert slip.bets == [fresh] and sorted(b.match for b in slip.paper_bets) == sorted(matches[1:])
    assert slip.total_stake == fresh.stake_amount

    # the boundary is the window the bet is taken in
    now, api = BU.now_utc(), "the-odds-api.com"
    assert BU.price_is_takeable(_kickoff_in(minutes=-(BU.PRICE_MAX_AGE_H * 60 - 1)), now, api)[0] is True
    assert BU.price_is_takeable(_kickoff_in(minutes=-(BU.PRICE_MAX_AGE_H * 60 + 1)), now, api)[0] is False
    assert BU.PRICE_MAX_AGE_H == BU.JOURNAL_WINDOW_H
    # a published sample is not a quote, however recent; neither is a row that names no source
    assert BU.price_is_takeable(_kickoff_in(minutes=-5), now, "football-data.co.uk") == (
        False, "paper: the price (football-data.co.uk) is a published sample, not a quote a bet can be taken at")
    assert BU.price_is_takeable(_kickoff_in(minutes=-5), now)[0] is False
    from scripts.data.odds_fetcher import ODDS_API_SOURCE
    assert BU.LIVE_PRICE_SOURCES == {ODDS_API_SOURCE}

    # journaled on paper, the entry says what its price was and the gate does not count it
    assert BU.journal_paper_bets([fixture_file]) == 1
    entry = BJ.get_pending_bets(journal_path=BJ.PAPER_JOURNAL_PATH)[0]
    assert entry["extra"]["price_source"] == "football-data.co.uk" and entry["extra"]["takeable_price"] is False
    assert 45.9 < entry["extra"]["price_age_h"] < 46.1
    assert not MP.counts_toward_price_evidence(entry)


# ---- the z has the fixture as its unit ----------------------------------------
def _on_fixtures(market, outcomes, per_fixture, odds=2.0, stake=10.0):
    """``per_fixture`` paper picks on each of ``outcomes`` matches ("won" /
    "lost"), all of one match settled the same way: one player's afternoon."""
    out = []
    for i, status in enumerate(outcomes):
        day = (datetime(2026, 12, 6, tzinfo=UTC) + timedelta(days=i)).date().isoformat()
        for j in range(per_fixture):
            out.append({"market": market, "status": status, "stake": stake, "odds": odds, "match": "Inter vs Torino",
                        "date": day, "selection": f"Player {j} Over 0.5",
                        "profit": round(stake * (odds - 1), 2) if status == "won" else -stake,
                        "placed_at": f"{day}T17:00:00+00:00", "extra": {"takeable_price": True}})
    return out


def test_a_match_is_one_piece_of_evidence_however_many_bets_were_on_it():
    """Sixty winning-looking paper bets on TEN matches. Per bet (each taken as
    an independent draw) the z is 3.4 and the market would stake real money;
    seven good afternoons of ten are a z of 1.4."""
    ten = ["won"] * 7 + ["lost"] * 3
    bets = _on_fixtures("player_shots", ten, per_fixture=6)
    rec = MP.market_record(bets)["player_shots"]
    assert (rec["n"], rec["won"], rec["n_fixtures"], rec["roi_pct"]) == (60, 42, 10, 40.0)
    assert rec["z_per_bet"] == pytest.approx(0.4 / ((1 - 0.4 ** 2) ** 0.5 / 60 ** 0.5), abs=0.01) == 3.38
    assert rec["z"] == pytest.approx(0.4 / ((1 - 0.4 ** 2) ** 0.5 / 10 ** 0.5), abs=0.01) == 1.38
    assert MP.passes_bar(rec) == (False, "z 1.38 (needs >= 2.5)")
    row = MP.evaluate_promotions(bets, [], now=datetime(2026, 12, 20, 12, 0, tzinfo=UTC))["markets"]["player_shots"]
    assert row["status"] == "paper" and row["distance"].startswith("z 1.38")
    assert not MP.is_promoted("player_shots")

    # the same sixty results on sixty matches are sixty pieces of evidence: both numbers agree
    spread = _on_fixtures("player_shots", ["won"] * 42 + ["lost"] * 18, per_fixture=1)
    rec = MP.market_record(spread)["player_shots"]
    assert rec["n_fixtures"] == 60 and rec["z"] == rec["z_per_bet"] == 3.38
    assert MP.passes_bar(rec) == (True, "bar cleared")

    # the bar itself did not move
    assert MP.PROMOTION_BAR == {"min_settled": 50, "min_roi_pct": 0.0, "min_z": 2.5, "min_clv_pct": 0.0,
                                "min_clv_n": 20}


def test_the_fixture_is_the_clubs_and_the_day_and_a_row_that_names_neither_stands_alone():
    won = {"market": "m", "status": "won", "stake": 10.0, "profit": 10.0}
    lost = {"market": "m", "status": "lost", "stake": 10.0, "profit": -10.0}
    assert MP.fixture_of({"match": "Inter vs Torino", "date": "2026-12-13T19:45:00Z"}) == ("2026-12-13",
                                                                                           "Inter vs Torino")
    assert MP.fixture_of({"match": "Inter vs Torino"}) is None and MP.fixture_of({"date": "2026-12-13"}) is None

    # the same pairing a season apart is two matches
    two = [dict(won, match="Inter vs Torino", date="2026-12-13"), dict(won, match="Inter vs Torino", date="2026-12-13"),
           dict(lost, match="Inter vs Torino", date="2025-12-14"), dict(lost, match="Inter vs Torino", date="2025-12-14")]
    assert MP.market_record(two)["m"]["n_fixtures"] == 2

    # rows written with no match or day (every record pinned above) are one cluster each: the per-bet z exactly
    legacy = _settled("m", 35, 25)
    rec = MP.market_record(legacy)["m"]
    assert rec["n_fixtures"] == rec["n"] == 60 and rec["z"] == rec["z_per_bet"] > 1.0

    # the arithmetic: sum per cluster, then mean / (pstdev / sqrt(clusters))
    z, clusters = MP.clustered_z([1.0, 1.0, -1.0, 1.0, -1.0, -1.0], ["a", "a", "a", "b", "b", None])
    assert clusters == 3 and MP.cluster_sums([1.0, 1.0, -1.0, 1.0, -1.0, -1.0], ["a", "a", "a", "b", "b", None]) == [
        1.0, 0.0, -1.0]
    assert z == 0.0, "a mean of zero"
    assert MP.clustered_z([1.0, 1.0], ["a", "a"]) == (0.0, 1), "one match cannot say how much matches differ"
    assert MP.z_of_clusters([2.0, 2.0, 2.0]) == 0.0, "no spread: no z, as before"
    assert MP.z_of_clusters([3.0, 1.0]) == pytest.approx(2.0 / (1.0 / 2 ** 0.5))


def test_the_record_card_says_both_numbers_where_they_differ():
    ten = MP.market_record(_on_fixtures("player_shots", ["won"] * 7 + ["lost"] * 3, per_fixture=6))["player_shots"]
    one_each = MP.market_record(_on_fixtures("btts_h1", ["won"] * 7 + ["lost"] * 3, per_fixture=1))["btts_h1"]
    card = MP.record_card({"markets": {
        "player_shots": {"status": "paper", "paper": ten, "distance": "z 1.38 (needs >= 2.5)"},
        "btts_h1": {"status": "paper", "paper": one_each, "distance": "10/50 settled"}}}, html=False)
    shots, btts = (next(line for line in card.split("\n") if name in line) for name in ("Tiri totali", "Goal 1"))
    assert "z +1.38 su 10 partite (per scommessa +3.38)" in shots
    assert "per scommessa" not in btts and "partite" not in btts, "one bet a match: one number, not said twice"


def test_a_demotion_reads_the_real_record_by_the_match_too():
    """The same unit on the way down. 240 real bets at -8% on ten matches, six
    of them bad afternoons: per bet the z is -1.10 (under the demotion bar's
    -1), by the match it is -0.22. Six bad afternoons of ten demote nothing;
    a ROI under the floor still does, whatever the z."""
    real = [dict(b, pipeline_status=MP.PIPELINE_STATUS)
            for b in _on_fixtures("player_shots", ["won"] * 4 + ["lost"] * 6, per_fixture=24, odds=2.3)]
    rec = MP.market_record(real)["player_shots"]
    assert (rec["n"], rec["n_fixtures"], rec["roi_pct"]) == (240, 10, -8.0)
    assert rec["z_per_bet"] == pytest.approx(-1.10, abs=0.01) and rec["z"] == pytest.approx(-0.22, abs=0.01)
    assert rec["z_per_bet"] < MP.DEMOTION_BAR["max_z"] < rec["z"]
    assert MP.should_demote(rec) == (False, "")
    worse = MP.market_record([dict(b, pipeline_status=MP.PIPELINE_STATUS) for b in _on_fixtures(
        "player_shots", ["won"] * 2 + ["lost"] * 3, per_fixture=6)])["player_shots"]
    assert MP.should_demote(worse) == (True, "real ROI -20.0% on 30 bets")
