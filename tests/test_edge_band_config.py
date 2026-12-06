"""The edge band of every ENABLED market x line must be non-empty — and O/U 2.5
must accept its journal-proven [7, 10) window.

Found 2026-09-01: O/U_Over carried line_min_edge {2.5: 7.0} while the
market-wide max_edge_pct was 7.0 -> the O/U 2.5 acceptance band was [7.0, 7.0]
and the ONLY enabled market pair could never fire on that line (a +8.3% edge
died as above_max_edge). The [7,7] band shipped silently because nothing
asserted min < max after per-line overrides. Journal evidence for the window:
edge 7-10% = +12.8% ROI / CLV +4.93 (n=16); edge >=10% = -26.9% ROI (n=17).
"""

from scripts.betting.betting_unified import BettingConfig, UnifiedBettingEngine


def _effective_band(rule, line):
    lo = (rule.get("line_min_edge") or {}).get(line, rule.get("min_edge_pct", 5.0))
    hi = (rule.get("line_max_edge") or {}).get(line, rule.get("max_edge_pct", 7.0))
    return lo, hi


def test_every_enabled_market_line_band_is_nonempty():
    """The empty-band regression guard: after per-line overrides, min < max."""
    rules = BettingConfig().market_rules
    for cat, rule in rules.items():
        if not rule.get("enabled", False):
            continue
        lines = rule.get("allowed_lines") or [None]
        for line in lines:
            lo, hi = _effective_band(rule, line)
            assert lo < hi, (
                f"{cat} line={line}: edge band [{lo}, {hi}] is empty — "
                "every candidate on this line is unconditionally rejected"
            )


def _make(engine, model_p, sharp_p, market="O/U 2.5", selection="Over 2.5",
          best_o=2.45, pin_o=2.40, min_edge_override=7.0):
    # odds 2.45 is within [min_odds, max_odds]; pin*1.05 >= best_o keeps the
    # Pinnacle-overprice gate quiet.
    return engine._make_bet(
        "Udinese vs Lazio", "2026-09-05", market, selection,
        model_p, sharp_p, best_o, "Pinnacle", best_o, pin_o, 5,
        min_edge_override=min_edge_override,
    )


def test_ou25_edge_in_seven_ten_window_passes():
    engine = UnifiedBettingEngine()
    # unshrunk line: edge = (0.483 - 0.40) * 100 = 8.3pp — the exact shape
    # that was rejected above_max_edge before the line_max_edge fix.
    bet = _make(engine, model_p=0.483, sharp_p=0.40)
    assert bet is not None, (
        f"8.3pp O/U 2.5 edge must pass the [7, 10] band; near_misses="
        f"{engine.near_misses}"
    )


def test_ou25_edge_above_ten_rejected():
    engine = UnifiedBettingEngine()
    # 10.5pp > line_max_edge 10.0 -> overconfidence guard still bites.
    bet = _make(engine, model_p=0.505, sharp_p=0.40)
    assert bet is None
    assert engine.near_misses, "rejection must be recorded as a near miss"
    miss = engine.near_misses[-1]
    assert miss["reason"] == "above_max_edge"
    assert miss["max_edge"] == 10.0, "per-line max (10.0) must be the recorded cap"


def test_ou15_max_edge_unchanged_at_market_cap():
    engine = UnifiedBettingEngine()
    # Line 1.5 has no line_max_edge -> market cap 7.0 still applies.
    # line_shrinkage 0.6: effective edge = 0.6*(0.825-0.70)*100 = 7.5pp > 7.0.
    bet = _make(engine, model_p=0.825, sharp_p=0.70, market="O/U 1.5",
                selection="Over 1.5", best_o=1.30, pin_o=1.28,
                min_edge_override=None)
    assert bet is None
    miss = engine.near_misses[-1]
    assert miss["reason"] == "above_max_edge"
    assert miss["max_edge"] == 7.0


# ---------------------------------------------------------------------------
# The bar is the band and the price checks, nothing else (2026-12-05).
# Each rule below was typed from a journal bucket of 7 to 49 bets on models
# since replaced; none held on the O/U models' 1,520 walk-forward matches or
# on the 2,788 priced matches since 2019-20.
# ---------------------------------------------------------------------------

SATURDAY, MONDAY, WEDNESDAY, FRIDAY = "2026-09-05", "2026-09-07", "2026-09-02", "2026-09-04"


def _on(engine, date, model_p=0.483, sharp_p=0.40, pred=None, **kw):
    args = dict(market="O/U 2.5", selection="Over 2.5", best_o=2.45, pin_o=2.40, min_edge_override=7.0)
    args.update(kw)
    return engine._make_bet(
        "Inter vs Milan", date, args["market"], args["selection"], model_p, sharp_p,
        args["best_o"], "Pinnacle", args["best_o"], args["pin_o"], 5,
        min_edge_override=args["min_edge_override"], pred=pred,
    )


def _money(bet):
    return (bet.edge_pct, bet.stake_pct, bet.stake_amount, bet.kelly_adj, bet.paper)


def test_the_bar_does_not_move_with_the_occasion():
    """A table moved it: derby +3 and midweek +2 on an Over, -1 each for a
    promoted home side, a side on short rest and the week after an
    international break. In those three, Over landed LESS often than the model
    said on both lines; the derby (24 matches) is the one entry with a hint
    behind it, and `is_derby` is a column the O/U model can select."""
    plain = _on(UnifiedBettingEngine(), SATURDAY)
    derby = {"match": "Inter vs Milan", "home_team": "Inter", "away_team": "Milan", "date": WEDNESDAY,
             "neutral_factors": ["derby"], "home_factors": [], "away_factors": []}
    midweek_derby = _on(UnifiedBettingEngine(), WEDNESDAY, pred=derby)      # was judged against 7 + 5
    assert plain is not None and midweek_derby is not None
    assert _money(midweek_derby) == _money(plain)

    eased = {"match": "Frosinone vs Milan", "home_team": "Frosinone", "away_team": "Milan", "date": SATURDAY,
             "neutral_factors": [], "home_factors": [], "away_factors": [],
             "situational_context": {"rest_advantage": -3.0, "home_post_intl_break": True}}
    engine = UnifiedBettingEngine()
    assert _on(engine, SATURDAY, model_p=0.465, pred=eased) is None           # 6.5 points: was judged against 4.0
    assert engine.near_misses[-1]["reason"] == "below_min_edge"
    assert engine.near_misses[-1]["min_edge"] == 7.0


def test_a_monday_or_a_friday_match_is_a_bet_like_any_other():
    """Both days were refused (21 and 18 journal bets) and with no near-miss,
    so the page said "no signal". Over 2.5 at the best price since 2019-20:
    Monday +8.0% (263 matches), Friday +3.3% (181)."""
    saturday = _on(UnifiedBettingEngine(), SATURDAY)
    for day in (MONDAY, FRIDAY):
        bet = _on(UnifiedBettingEngine(), day)
        assert bet is not None, day
        assert _money(bet) == _money(saturday)


def test_the_bar_does_not_move_with_the_models_own_probability():
    """55% or more took 1.5 points off the bar and under 40% added 2. On the
    1.5 line the model is never under 55%: the "5.0" in the config was 3.5 on
    every Over 1.5 ever priced."""
    engine = UnifiedBettingEngine()
    # line 1.5 is shrunk to 0.6: (0.80 - 0.73) * 0.6 = 4.2 points, under 5.0
    assert _on(engine, SATURDAY, model_p=0.80, sharp_p=0.73, market="O/U 1.5", selection="Over 1.5",
               best_o=1.36, pin_o=1.34, min_edge_override=None) is None
    assert engine.near_misses[-1]["reason"] == "below_min_edge"
    assert engine.near_misses[-1]["min_edge"] == 5.0
    # an Over 2.5 the model puts at 39%, 8 points over the price: was judged against 9.0
    assert _on(UnifiedBettingEngine(), SATURDAY, model_p=0.39, sharp_p=0.31, best_o=2.90, pin_o=2.85) is not None


def test_the_stake_is_the_kelly_fraction_under_the_cap_with_no_bucket_multiplier():
    """x1.2 at an edge of 3-5 points and x0.85 above 5 ("3-5% = +113% ROI")."""
    for model_p, floor in ((0.44, 3.0), (0.483, 7.0)):                      # 4.0 and 8.3 points
        engine = UnifiedBettingEngine()
        bet = _on(engine, SATURDAY, model_p=model_p, min_edge_override=floor)
        assert bet is not None, engine.near_misses
        cap = engine.cfg.max_stake_pct * bet.stake_scale
        assert bet.stake_pct == round(min(bet.kelly_adj * 100, cap), 2)


def test_a_totals_bet_is_not_scaled_by_the_side_the_money_is_on(monkeypatch):
    """Steam and sharp/soft divergence are read off the 1X2 price. A totals
    bet has no side and went through the same branches: any steam move was
    "with" it (x1.15), a sharp lean to either club "disagreed" (x0.70)."""
    monkeypatch.setattr("scripts.betting.clv_tracker.get_market_clv_gate",
                        lambda market, league: {"blocked": False, "reason": ""})
    engine = UnifiedBettingEngine()
    bet = _on(engine, SATURDAY)
    before = (bet.stake_pct, bet.stake_amount)
    steam = {"Inter vs Milan": {"is_steam_move": True, "is_line_move": True, "direction": "home_drifting"}}
    sharp = {"Inter vs Milan": {"has_sharp_data": True, "divergence": 0.05, "sharp_direction": "away",
                                "sharp_consensus": {"prob_H": 0.30, "prob_D": 0.28, "prob_A": 0.42}}}
    (kept,) = engine.apply_intelligence_filters([bet], steam, sharp)
    assert (kept.stake_pct, kept.stake_amount) == before
    assert kept._intel_notes == [] and kept._intel_penalty == 1.0

    # a bet WITH a side still answers to them: steam against the home win refuses it
    engine.cfg.market_rules["1X2"] = dict(engine.cfg.market_rules["1X2"], enabled=True)
    # 1X2 is shrunk to 0.6: (0.56 - 0.44) * 0.6 = 7.2 points, inside its [6, 8]
    home = engine._make_bet("Inter vs Milan", SATURDAY, "1X2", "Home", 0.56, 0.44, 2.20, "Pinnacle", 2.20, 2.15, 5)
    assert home is not None, engine.near_misses
    assert engine.apply_intelligence_filters([home], steam, {}) == []


def test_of_two_lines_on_a_match_the_one_with_more_expected_profit_is_kept(tmp_path, monkeypatch):
    """The order was a 0-100 "confidence score" typed from the same buckets
    (30 points for an edge of 3-5, 25 for odds of 2.00-2.50)."""
    # the portfolio reads the pending bets on file (their exposure, and what
    # is already taken on a match): an empty folder, not the live journal
    monkeypatch.setattr("scripts.betting.betting_unified.DATA_DIR", tmp_path)
    engine = UnifiedBettingEngine()
    low = _on(engine, SATURDAY, model_p=0.80, sharp_p=0.70, market="O/U 1.5", selection="Over 1.5",
              best_o=1.36, pin_o=1.34, min_edge_override=None)                 # shrunk edge 6.0
    high = _on(engine, SATURDAY)
    assert low is not None and high is not None, engine.near_misses
    assert low.expected_profit != high.expected_profit
    best = max((low, high), key=lambda b: b.expected_profit)
    assert engine.cfg.max_bets_per_match == 1
    assert engine.optimize_portfolio([low, high]) == [best]
    assert engine.optimize_portfolio([high, low]) == [best]


# ---------------------------------------------------------------------------
# One reader of the band: the bet builder and the pages (2026-12-05)
# ---------------------------------------------------------------------------

def _scan_overrides(cfg, scan_cat, line):
    """What the scan of this category passes the bet builder for its line."""
    rule = cfg.market_rules[scan_cat]
    return (rule.get("line_min_edge") or {}).get(line), (rule.get("line_max_edge") or {}).get(line)


def test_the_page_table_is_the_band_the_bet_builder_holds_each_line_to():
    """The /betting page printed a table typed in February (Double Chance ON,
    O/U Over from 6.0, "+25% backtest"). Its first rewrite read the config by
    category and gave an alternate 1.5 line no shrinkage, from an "Alt_OU"
    rule whose scan was never run: the alternate lines are merged into the
    O/U scan and held to O/U Over's rule. Every line the table shows is put
    through the builder here."""
    from web.app import _market_rules_view

    view = _market_rules_view(state={"incumbents": {}})
    lined = {k: v for k, v in view.items() if v.get("enabled")}
    assert set(lined) == {"O/U Over 1.5", "O/U Over 2.5"}, "one row per line that can place a bet"

    for label, row in lined.items():
        line = float(label.split()[-1])
        engine = UnifiedBettingEngine()
        lo_ovr, hi_ovr = _scan_overrides(engine.cfg, "O/U_Over", line)
        model_p, sharp_p = 0.60, 0.59                     # one raw point: under any bar
        bet = engine._make_bet(
            "Inter vs Milan", SATURDAY, f"O/U {line}", f"Over {line}", model_p, sharp_p,
            1.70, "Pinnacle", 1.70, 1.68, 5, min_edge_override=lo_ovr, max_edge_override=hi_ovr)
        assert bet is None
        (miss,) = engine.near_misses
        assert (miss["min_edge"], miss["max_edge"]) == (row["min_edge"], row["max_edge"]), label
        shrunk = (miss["effective_model_prob"] - sharp_p) / (model_p - sharp_p)
        assert round(shrunk, 3) == row["shrinkage"], label

    assert (view["O/U Over 1.5"]["shrinkage"], view["O/U Over 2.5"]["shrinkage"]) == (0.6, 1.0)
    assert view["DC"] == {"enabled": False} and view["1X2"] == {"enabled": False}


def test_no_market_is_listed_that_no_scan_runs():
    """"Alt_OU" was enabled in the config and named beside O/U Over on the
    status print, the track record and the market table. Its scanner had not
    been called since the alternate lines were merged into the O/U scan."""
    import inspect

    import scripts.betting.betting_unified as bu

    assert "Alt_OU" not in BettingConfig().market_rules
    assert not hasattr(UnifiedBettingEngine, "scan_alt_totals_market")
    enabled = sorted(k for k, v in BettingConfig().market_rules.items() if v.get("enabled"))
    assert enabled == ["O/U_Over"]
    run = inspect.getsource(bu.UnifiedBettingEngine.run)
    assert "scan_ou_market" in run


def test_the_page_table_says_whose_money_a_line_is():
    """No evaluated record is PAPER (fail closed); a line the gate cleared is REAL."""
    from web.app import _market_rules_view

    nothing = _market_rules_view(state={"incumbents": {}})
    assert nothing["O/U Over 2.5"]["money"] == "paper"
    assert "not evaluated" in nothing["O/U Over 1.5"]["evidence"]

    cleared = _market_rules_view(state={"incumbents": {
        "ou_over_2_5": {"real_stakes": True, "real_stakes_reason": "beats the market out of fold"},
        "ou_over_1_5": {"real_stakes": False, "real_stakes_reason": "paper: no price history"}}})
    assert cleared["O/U Over 2.5"]["money"] == "real"
    assert cleared["O/U Over 1.5"]["money"] == "paper"
    assert cleared["O/U Over 1.5"]["evidence"] == "paper: no price history"


def test_the_open_bets_band_is_the_same_reader():
    from web.app import _ou_line_band

    cfg = BettingConfig()
    for line in (1.5, 2.5):
        lo, hi, shrink = cfg.band_of("O/U_Over", f"O/U {line}", *_scan_overrides(cfg, "O/U_Over", line))
        got = _ou_line_band(f"O/U {line}", f"Over {line}")
        assert (got["min_edge_pct"], got["max_edge_pct"], got["shrinkage"]) == (lo, hi, shrink)
    assert _ou_line_band("O/U 2.5", "Over 2.5")["max_edge_pct"] == 10.0


def test_a_draw_no_bet_has_a_side():
    """It fell through to "neutral" with the totals: harmless while every bet
    went through the steam branches, a skipped check once only a bet with a
    side does. Off today; this is for the day it is not."""
    from scripts.betting.betting_unified import ValueBet

    def side(market, selection):
        bet = UnifiedBettingEngine()._make_bet(
            "Inter vs Milan", SATURDAY, "O/U 2.5", "Over 2.5", 0.483, 0.40, 2.45, "Pinnacle", 2.45, 2.40, 5,
            min_edge_override=7.0)
        assert isinstance(bet, ValueBet)
        bet.market, bet.selection = market, selection
        return UnifiedBettingEngine._bet_to_side(bet)

    assert side("DNB", "DNB Home") == "home" and side("DNB", "DNB Away") == "away"
    assert side("O/U 2.5", "Over 2.5") == "neutral"
