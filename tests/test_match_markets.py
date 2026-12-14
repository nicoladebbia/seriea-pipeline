"""/api/match-markets assembles every priced market for one match with its tier.

Nothing here computes a probability; the tests pin that (a) each row names the
engine and tier it came from, (b) constants are excluded, not served, (c) the
payload names no market that has no engine, and (d) missing artifacts degrade
to empty groups, never a 500.
"""
import re
from pathlib import Path

import web.match_markets as match_markets
from web.match_markets import build_match_markets

PRED = {"match": "Fiorentina vs Torino", "league": "serie_a", "home_team": "Fiorentina",
        "away_team": "Torino", "probabilities": {"home": 0.349, "draw": 0.348, "away": 0.303},
        "home_xg": 1.14, "away_xg": 0.91, "home_factors": ["cold_away"],
        "away_factors": ["cold_home"], "neutral_factors": [],
        "market_implied": {"home": 0.485, "draw": 0.291, "away": 0.223, "source": "sharp_consensus"},
        "confidence_level": "MEDIUM", "methods_used": ["market", "xg"]}
GOAL = {"match": "Fiorentina vs Torino", "expected_total_goals": 2.15, "over_0_5": 0.884,
        "over_1_5": 0.627, "over_2_5": 0.392, "over_3_5": 0.215, "over_4_5": 0.067}
EXT = {"double_chance": {"1X": {"prob": 0.697}, "X2": {"prob": 0.651}, "12": {"prob": 0.652}},
       "exact_score": [{"score": "1-0", "prob": 0.1468}, {"score": "1-1", "prob": 0.1335}],
       "btts": {"yes": {"prob": 0.395, "fair_odds": 2.53}, "no": {"prob": 0.605, "fair_odds": 1.65}},
       "first_half": {"result_1x2": {"home": {"prob": 0.2858}, "draw": {"prob": 0.4975}, "away": {"prob": 0.2167}},
                      "over_under": {"over_0.5": {"prob": 0.5858}}},
       # scalar siblings next to {"prob": …} cells, exactly as the live artifact has them
       "team_totals": {"home": {"expected": 1.27, "over_0.5": {"prob": 0.6802}}}}
PLAYERS = {"home_players": [{"player_name": "Kean", "position": "F", "proj_minutes": 84.0,
                             "markets": {"shots_o15": {"prob": 0.71, "label": "Shots Over 1.5"},
                                         "goalscorer": {"prob": 0.31, "label": "Anytime Goalscorer"}}}],
           "away_players": []}


def _build(**over):
    kw = dict(pred=PRED, goal_pred=GOAL, ext=EXT, engine_bet={"status": "none"}, players=PLAYERS)
    kw.update(over)
    return build_match_markets("Fiorentina vs Torino", **kw)


def _rows(out, bet_type):
    return [r for r in out["markets"] if r["bet_type"] == bet_type]


_GATE = {"mode": "relative", "vs_base_rate": {"skill": 0.0827, "z": 6.36, "min_skill": 0.02, "min_z": 2.5}}


def test_1x2_keeps_italian_names_and_its_tier_is_read_from_the_release_gate():
    """Every 1x2 row was tier A ("skill above base rate on held-out data") by a
    constant: with no model on file, with the xG models' Poisson standing in,
    with a model whose record held no number against the base rate."""
    model = dict(PRED, one_x_two_source="model")
    r = _rows(_build(pred=model, one_x_two_gate=_GATE), "1x2 finale")
    assert [x["selection"] for x in r] == ["1", "X", "2"]
    assert all(x["tier"] == "A" and x["source"] == "1x2_model" and x["skill"] == 0.0827 for x in r)
    assert r[1]["probability_pct"] == 34.8

    # the same numbers with nothing measured behind them
    for kwargs in (
        {"pred": model},                                                       # no release record on file
        {"pred": model, "one_x_two_gate": {"mode": "relative"}},               # a record with no base-rate number
        {"pred": model, "one_x_two_gate": {"mode": "relative", "vs_base_rate": None}},
        {"pred": model, "one_x_two_gate": {"vs_base_rate": {"skill": 0.012, "z": 1.1, "min_skill": 0.02, "min_z": 2.5}}},
        {"pred": model, "one_x_two_gate": {"vs_base_rate": {"skill": 0.05, "z": 2.0, "min_skill": 0.02, "min_z": 2.5}}},
        {"pred": model, "one_x_two_gate": {"vs_base_rate": {"skill": "n/a"}}},
    ):
        r = _rows(_build(**kwargs), "1x2 finale")
        assert [x["probability_pct"] for x in r] == [34.9, 34.8, 30.3]
        assert all(x["tier"] == "B" and x["source"] == "1x2_model" for x in r), kwargs

    # the xG models' Poisson standing in, or a row that does not say whose number it is: never the model's tier
    for pred in (dict(PRED, one_x_two_source="stand_in"), PRED):
        r = _rows(_build(pred=pred, one_x_two_gate=_GATE), "1x2 finale")
        assert all(x["tier"] == "B" and x["source"] == "stand_in" and x["skill"] is None for x in r)


def test_a_release_record_written_in_baseline_mode_before_the_key_existed_is_read():
    """The record on file on 2026-12-06 (the first model of the rebuild, no
    incumbent): the base-rate numbers are the gate's own top-level fields."""
    gate = {"mode": "baseline", "skill_vs_naive": 0.0827, "vs_naive_z": 6.36, "min_skill": 0.02, "min_z": 2.5}
    r = _rows(_build(pred=dict(PRED, one_x_two_source="model"), one_x_two_gate=gate), "1x2 finale")
    assert all(x["tier"] == "A" and x["skill"] == 0.0827 for x in r)
    gate["vs_naive_z"] = 1.9
    r = _rows(_build(pred=dict(PRED, one_x_two_source="model"), one_x_two_gate=gate), "1x2 finale")
    assert all(x["tier"] == "B" for x in r)


def test_no_tier_a_is_written_as_a_constant():
    """A row is tier A only while a file a walk-forward wrote says so: with no
    gate handed in, nothing the builder makes is A."""
    out = _build(pred=dict(PRED, one_x_two_source="model"))
    assert [r for r in out["markets"] + out["players"] if r["tier"] == "A"] == []
    assert out["counts"]["A"] == 0


def test_over_under_uses_the_ou_blend_and_flags_the_bet_lines():
    out = _build()
    r = {x["selection"]: x for x in _rows(out, "Under/over")}
    assert r["Over 2.5"]["probability_pct"] == 39.2 and r["Under 2.5"]["probability_pct"] == 60.8
    assert r["Over 2.5"]["bet_line"] is True and r["Over 0.5"]["bet_line"] is False
    assert all(x["tier"] == "B" for x in r.values())


def test_cards_and_corners_come_from_their_measured_engine_only():
    """Both had typed tables behind them (referee strictness, club discipline, a
    per-match corner constant). An artifact that still carries their keys gives
    no row: the builder reads corners and cards from count_totals alone (the
    lines its walk-forward passed), and says so when that engine gave nothing."""
    stale = {**EXT, "team_corners": {"home_over_4_5": {"prob": 0.5595}},
             "team_cards": {"home_over_1_5": {"prob": 0.6356}},
             "booking_points": {"over_40.5": {"prob": 0.6792}},
             "red_card": {"yes": {"prob": 0.1393}}, "penalty_in_match": {"penalty_yes": {"prob": 0.22}}}
    out = _build(ext=stale)
    served = {r["bet_type"] for r in out["markets"]}
    assert not any(("artellini" in b) or ("Corner" in b) or b in ("Espulsione", "Rigore") for b in served)
    assert "Corner / Cartellini" in {e["bet_type"] for e in out["excluded"]}
    counts = {"rows": [{"group": "Corner", "bet_type": "Corner Casa", "selection": "Over 4.5",
                        "probability_pct": 55.7, "tier": "A", "source": "count_totals", "skill": 0.03}],
              "excluded": [{"bet_type": "Corner totali", "selection": "Over/Under 9.5", "reason": "skill +0.009"}]}
    out = _build(ext=stale, counts=counts)
    assert [r["bet_type"] for r in out["markets"] if "Corner" in r["bet_type"]] == ["Corner Casa"]
    assert {"bet_type": "Corner totali", "selection": "Over/Under 9.5", "reason": "skill +0.009"} in out["excluded"]


def test_both_teams_to_score_is_the_score_matrix_row_not_a_typed_table():
    out = _build()
    r = {x["selection"]: x for x in _rows(out, "Goal")}
    assert r["Sì"]["probability_pct"] == 39.5 and r["No"]["probability_pct"] == 60.5
    assert all(x["tier"] == "B" and x["source"] == "poisson" for x in r.values())
    assert not _rows(_build(ext={k: v for k, v in EXT.items() if k != "btts"}), "Goal")


def test_scalar_siblings_in_artifact_cells_are_skipped_not_500():
    out = _build()
    sel = {(r["bet_type"], r["selection"]) for r in out["markets"]}
    assert ("Gol Casa", "Over 0.5") in sel and ("Gol Casa", "Expected") not in sel


def test_a_red_card_row_is_the_simulators_measured_one_and_no_unbuilt_market_is_listed():
    sim = [{"group": "Speciali match", "bet_type": "Espulsione", "selection": "Sì", "probability_pct": 21.4,
            "tier": "C", "source": "goal_process"}]
    out = _build(sim=sim)
    assert [(x["tier"], x["source"]) for x in _rows(out, "Espulsione")] == [("C", "goal_process")]
    assert "not_built" not in out and not hasattr(match_markets, "NOT_BUILT")
    assert "Estro finale" not in str(out) and "O tutte" not in str(out)
    assert not any("Vince" in r["bet_type"] for r in out["markets"])


def test_no_developer_placeholder_is_served():
    """The match page drew "Not built: O tutte (-): [FILL: undefined in the
    brief]" under every match: the notes of a design file, typed into the
    payload. A bracketed note to a developer is not page text."""
    root = Path(match_markets.__file__).resolve().parents[1]
    files = [p for folder in ("web", "scripts", "features", "ml", "config", "scraper")
             for p in (root / folder).rglob("*") if p.suffix in (".py", ".html", ".js")]
    assert len(files) > 150  # the sweep found the tree (the old pages and their scripts are gone)
    marker = re.compile(r"\[(FILL|PLACEHOLDER|TODO|TBD)\b[^\]]*\]")
    found = [f"{p.relative_to(root)}: {m.group(0)}" for p in files for m in marker.finditer(p.read_text(errors="ignore"))]
    assert found == []
    page = (root / "web/templates/match_night.html").read_text()
    assert "not_built" not in page and "Not built" not in page


def test_a_player_rows_tier_is_read_from_the_engines_backtest():
    """Every floor row was tier A by a constant, on a validation run against a
    player table that no longer exists. The tier is the gate of the market IN
    THE ROLE the row is priced for."""
    gate = {"starter": {"shots_o15": {"passed": True, "skill": 0.083}, "goalscorer": {"passed": False, "skill": 0.004}},
            "sub": {"shots_o15": {"passed": False, "skill": 0.009}}}
    out = _build(floors_gate=gate)
    by = {p["bet_type"]: p for p in out["players"]}
    assert by["Tiri totali del giocatore"]["tier"] == "A" and by["Tiri totali del giocatore"]["skill"] == 0.083
    assert by["Tiri totali del giocatore"]["player"] == "Kean"
    assert by["Giocatore marcatore"]["tier"] == "B"             # measured, short of the gate
    assert by["Tiri totali del giocatore"]["contribution_pct"] is None

    bench = {"home_players": [{**PLAYERS["home_players"][0], "role": "sub"}], "away_players": []}
    on_bench = {p["bet_type"]: p for p in _build(floors_gate=gate, players=bench)["players"]}
    assert on_bench["Tiri totali del giocatore"]["tier"] == "B" and on_bench["Tiri totali del giocatore"]["role"] == "sub"
    assert on_bench["Giocatore marcatore"]["tier"] == "C"       # nobody measured a substitute's goal


def test_no_backtest_file_means_no_tier_above_c():
    out = _build()
    assert {p["tier"] for p in out["players"]} == {"C"}
    assert out["counts"]["C"] >= 2


def test_a_row_priced_at_the_positions_base_rate_is_tier_c_whatever_the_market():
    gate = {"starter": {"shots_o15": {"passed": True, "skill": 0.083}}}
    players = {"home_players": [{"player_name": "New Signing", "position": None, "proj_minutes": 82.0, "role": "starter",
                                 "markets": {"shots_o15": {"prob": 0.25, "label": "Shots Over 1.5", "source": "position_base"}}}],
               "away_players": []}
    row = _build(floors_gate=gate, players=players)["players"][0]
    assert row["tier"] == "C" and row["basis"] == "position_base" and row["skill"] is None


def test_a_thin_history_reads_the_gate_of_thin_histories():
    """A man with a few matches on file is scored apart: the gate a regular's
    row passed says nothing about him."""
    from web.match_markets import _player_tier

    gate = {"starter": {"shots_o15": {"passed": True, "skill": 0.108}},
            "thin": {"starter": {"shots_o15": {"passed": False, "skill": 0.012}}, "sub": {}}}
    regular = {"source": "model", "thin": False}
    newcomer = {"source": "model", "thin": True}
    assert _player_tier("shots_o15", regular, "starter", gate) == ("A", 0.108)
    assert _player_tier("shots_o15", newcomer, "starter", gate) == ("B", 0.012)
    assert _player_tier("shots_o15", newcomer, "sub", gate) == ("C", None)      # nobody measured it
    assert _player_tier("shots_o15", newcomer, "starter", {"starter": gate["starter"]}) == ("C", None)


def test_a_number_of_another_fit_does_not_carry_the_gates_verdict():
    """The gate is of the fit in use. A played match priced by the fit before
    it is B with no skill; one every fit on disk was trained through is not a
    forecast at all."""
    from web.match_markets import _player_tier

    gate = {"starter": {"shots_o15": {"passed": True, "skill": 0.108}}}
    assert _player_tier("shots_o15", {"source": "model_earlier"}, "starter", gate) == ("B", None)
    assert _player_tier("shots_o15", {"source": "model_after"}, "starter", gate) == ("C", None)
    assert _player_tier("shots_o15", {"source": "model_earlier"}, "starter", {}) == ("C", None)


def test_missing_artifacts_degrade_to_empty_groups_and_are_named():
    out = _build(pred=None, goal_pred=None, ext=None, players=None)
    assert out["markets"] == [] and out["players"] == []
    assert "predictions.json row" in out["missing"]
    assert "goal_predictions.json row" in out["missing"]
    assert out["engine_bet"] == {"status": "none"}


def test_reasoning_is_the_models_own_factors_not_prose():
    out = _build()
    assert "xG 1.14 v 0.91" in out["reasoning"]
    assert "away: cold_home" in out["reasoning"]
    assert any(s.startswith("market implied H/D/A 48.5/29.1/22.3%") for s in out["reasoning"])


def test_endpoint_serves_fixtures_and_survives_a_dead_player_engine(monkeypatch):
    import web.app as appmod
    real = appmod._load_json

    def fake(path, default=None):
        name = getattr(path, "name", str(path))
        if name == "predictions.json":
            return [PRED]
        if name == "goal_predictions.json":
            return [GOAL]
        if name == "extended_markets.json":
            return {"matches": {"Fiorentina vs Torino": EXT}}
        if name == "unified_bet_slip.json":
            return {"near_misses": [{"match": "Fiorentina vs Torino", "market": "O/U 2.5",
                                     "selection": "Over 2.5", "edge_pct": 7.5, "min_edge": 7.0,
                                     "max_edge": 10.0, "gap_pp": 0.0, "reason": "no_pinnacle_reference",
                                     "best_odds": 2.14}]}
        if name in ("odds_full.json", "betting_candidates.json", "predictions_premier_league.json",
                    "lineup_predictions.json"):
            return default if default is not None else {}
        return real(path, default=default)

    monkeypatch.setattr(appmod, "_load_json", fake)
    # the floor helpers live in the engine module since 2026-09-05; the route
    # reaches them through it, so a dead engine is patched there
    import scripts.betting.player_predictions as ppmod
    monkeypatch.setattr(ppmod, "player_engine", lambda: (None, None))
    r = appmod.app.test_client().get("/api/match-markets/fiorentina-vs-torino")
    assert r.status_code == 200, r.data
    d = r.get_json()
    assert d["match"] == "Fiorentina vs Torino"
    assert d["engine_bet"]["status"] == "near_miss" and d["engine_bet"]["reason"] == "no_pinnacle_reference"
    assert [x["probability_pct"] for x in d["markets"] if x["bet_type"] == "1x2 finale"] == [34.9, 34.8, 30.3]
    assert d["players"] == [] and "player floors (no lineup or engine)" in d["missing"]
    assert appmod.app.test_client().get("/api/match-markets/nope-vs-nobody").status_code == 404


def test_simulator_rows_replace_their_poisson_twins_and_add_new_markets():
    """A goal-process row for the same (bet_type, selection) supersedes the
    independent-Poisson artifact row; markets only the simulator prices are
    appended; the 5.5/6.5 exclusion disappears."""
    from web.match_markets import build_match_markets
    ext = {"first_half": {"result_1x2": {"home": {"prob": 0.286}, "draw": {"prob": 0.498}, "away": {"prob": 0.217}}}}
    sim = [
        {"group": "Tempi", "bet_type": "1° tempo 1x2", "selection": "1", "probability_pct": 31.1, "tier": "A", "source": "goal_process"},
        {"group": "Principali", "bet_type": "Vince o quasi", "selection": "Casa 1x sì", "probability_pct": 55.6, "tier": "A", "source": "goal_process"},
        {"group": "Under/over", "bet_type": "Under/over", "selection": "Over 5.5", "probability_pct": 2.6, "tier": "B", "source": "goal_process"},
    ]
    out = build_match_markets("A vs B", pred={"probabilities": {"home": .4, "draw": .3, "away": .3}},
                              goal_pred={"over_2_5": 0.5}, ext=ext, engine_bet=None,
                              players=None, league="serie_a", sim=sim)
    ht1 = [r for r in out["markets"] if r["bet_type"] == "1° tempo 1x2" and r["selection"] == "1"]
    assert len(ht1) == 1 and ht1[0]["source"] == "goal_process" and ht1[0]["tier"] == "A"
    # the untouched Poisson X / 2 rows stay
    assert {r["selection"] for r in out["markets"] if r["bet_type"] == "1° tempo 1x2"} == {"1", "X", "2"}
    assert any(r["bet_type"] == "Vince o quasi" for r in out["markets"])
    assert not any(e["bet_type"] == "Under/over" for e in out["excluded"])
    assert not any("simulator" in m for m in out["missing"])


def test_no_simulator_rows_is_named_not_silent():
    from web.match_markets import build_match_markets
    out = build_match_markets("A vs B", pred=None, goal_pred={"over_2_5": 0.5}, ext=None,
                              engine_bet=None, players=None, league="serie_a", sim=None)
    assert any("simulator" in m for m in out["missing"])
    assert any(e["selection"] == "Over/Under 5.5" for e in out["excluded"])


def test_player_rows_carry_split_and_contribution_with_the_halves_gate():
    from web.match_markets import _split_row
    gate = {"shots_o05": {"passed": True, "skill": 0.03}}
    measured = {"1h": 0.4, "2h": 0.45, "both": 0.18, "timing": "measured"}
    r = _split_row(measured, gate, "shots_o05")
    assert r["tier"] == "A" and r["1h_pct"] == 40.0 and r["both_pct"] == 18.0
    assert _split_row(measured, {"shots_o05": {"passed": False, "skill": 0.01}}, "shots_o05")["tier"] == "B"
    assert _split_row(measured, gate, "sot_o05")["tier"] == "C"                 # not in the gate: nobody measured it
    assert _split_row({**measured, "timing": "flat", "both": None}, gate, "shots_o05")["tier"] == "C"
    assert _split_row(None, gate, "shots_o05") is None


def test_the_per_half_tier_is_a_starters():
    """The per-half backtest scores a starter's 45/rest split. A substitute's
    split (the second half alone) and a predicted starter's blend took its
    tier A and its skill."""
    from web.match_markets import _split_row
    gate = {"shots_o05": {"passed": True, "skill": 0.03}}
    measured = {"1h": 0.0, "2h": 0.3, "both": 0.0, "timing": "measured"}
    assert _split_row(measured, gate, "shots_o05", "starter")["tier"] == "A"
    for role in ("sub", "mixed"):
        row = _split_row(measured, gate, "shots_o05", role)
        assert row["tier"] == "C" and row["skill"] is None and row["2h_pct"] == 30.0


def test_a_per_half_split_is_worth_no_more_than_the_row_it_is_cut_from():
    """The split took its tier from the per-half gate and the role alone: a
    match the fit had been trained through showed its 90-minute row at C and
    its first half at A, 'measured, passed'."""
    from web.match_markets import _split_row
    gate = {"shots_o05": {"passed": True, "skill": 0.05}}
    measured = {"1h": 0.4, "2h": 0.45, "both": 0.18, "timing": "measured"}

    def split(**market):
        return _split_row(measured, gate, "shots_o05", "starter", market)

    assert split(source="model")["tier"] == "A" and split(source="model")["skill"] == 0.05
    for source in ("model_after", "position_base"):
        assert split(source=source)["tier"] == "C" and split(source=source)["skill"] is None
    # the fit before the one the gate measured, and a man with a thin history (the per-half
    # backtest scores every starter together): B at best, and no skill of its own
    for market in ({"source": "model_earlier"}, {"source": "model", "thin": True}):
        assert split(**market)["tier"] == "B" and split(**market)["skill"] is None
    # end to end: the row and its split, built from the same market
    seen = {"home_players": [{**PLAYERS["home_players"][0], "role": "starter"}], "away_players": []}
    for pl in seen["home_players"]:
        pl["markets"] = {k: {**m, "source": "model_after", "split": dict(measured)} for k, m in pl["markets"].items()}
    full = {"starter": {k: {"passed": True, "skill": 0.05} for k in seen["home_players"][0]["markets"]}}
    halves = {k: {"passed": True, "skill": 0.05} for k in seen["home_players"][0]["markets"]}
    for row in _build(floors_gate=full, halves_gate=halves, players=seen)["players"]:
        assert row["tier"] == "C" and (row.get("split") is None or row["split"]["tier"] == "C")


def test_a_predicted_starters_blend_does_not_take_the_starters_tier():
    """A predicted starter is priced P(starts) x starter + (1 - P(starts)) x
    substitute. The backtest scores each role at its own minutes and nobody
    scored the blend: it showed tier A with the starter's skill while its
    substitute leg had failed the gate."""
    gate = {"starter": {"shots_o15": {"passed": True, "skill": 0.083}, "goalscorer": {"passed": True, "skill": 0.02}},
            "sub": {"shots_o15": {"passed": False, "skill": 0.009}}}
    blended = {"home_players": [{**PLAYERS["home_players"][0], "role": "mixed", "start_prob": 0.6}], "away_players": []}
    by = {p["bet_type"]: p for p in _build(floors_gate=gate, players=blended)["players"]}
    shots = by["Tiri totali del giocatore"]
    assert shots["tier"] == "B" and shots["skill"] is None and shots["role"] == "mixed"
    assert by["Giocatore marcatore"]["tier"] == "C"            # one leg was never measured
