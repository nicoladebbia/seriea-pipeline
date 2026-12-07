"""The dashboard row's headline is the O/U signal — the market that is actually bet.

`_ou_signal` turns goal_predictions + totals odds + the unified bet slip into one
row-level block: which line, model vs market Over probability, and the slip's
verdict (selected / near-miss / none / gated / no odds / no model).
"""
from pathlib import Path

import pytest

from web.app import _ou_signal


def _totals(line, pin_over, pin_under, n=5):
    return {
        "line": line,
        "over": pin_over + 0.05,
        "under": pin_under + 0.05,
        "bookmakers_count": n,
        "all_bookmakers": [
            {"bookmaker": "Pinnacle", "over": pin_over, "under": pin_under},
            {"bookmaker": "Bet365", "over": pin_over + 0.1, "under": pin_under},
        ],
    }


GP = {"match": "Lazio vs Milan", "over_1_5": 0.80, "over_2_5": 0.56, "expected_total_goals": 3.1}
TOTALS = [_totals(2.5, 2.10, 1.80), _totals(1.5, 1.30, 3.50)]


def test_selected_bet_wins_the_row():
    sel = {"match": "Lazio vs Milan", "market": "O/U 2.5", "selection": "Over 2.5",
           "edge_pct": 8.91, "best_odds": 2.32, "stake_amount": 8.93, "model_prob": 0.504}
    s = _ou_signal("Lazio vs Milan", "serie_a", GP, TOTALS, sel, None, True)
    assert s["line"] == 2.5
    assert s["bet"]["status"] == "selected"
    assert s["bet"]["selection"] == "Over 2.5"
    assert s["bet"]["edge_pct"] == 8.91
    assert s["bet"]["stake_amount"] == 8.93
    # market prob is the de-vigged Pinnacle price for the same line
    assert s["market_over"] == pytest.approx((1 / 2.10) / (1 / 2.10 + 1 / 1.80), abs=1e-3)
    assert s["model_over"] == 0.56


def test_near_miss_carries_the_gate_it_missed():
    nm = {"match": "Udinese vs Lazio", "market": "O/U 1.5", "selection": "Over 1.5",
          "edge_pct": 3.5, "min_edge": 5.0, "max_edge": 7.0, "gap_pp": 1.5,
          "reason": "below_min_edge", "best_odds": 1.44}
    s = _ou_signal("Udinese vs Lazio", "serie_a", GP, TOTALS, None, nm, True)
    assert s["line"] == 1.5
    assert s["bet"]["status"] == "near_miss"
    assert s["bet"]["min_edge"] == 5.0
    assert s["bet"]["reason"] == "below_min_edge"


def test_no_slip_entry_picks_the_line_with_the_largest_raw_edge():
    s = _ou_signal("Lazio vs Milan", "serie_a", GP, TOTALS, None, None, True)
    assert s["bet"]["status"] == "none"
    # 2.5: 0.56 vs ~0.46 (+10pp); 1.5: 0.80 vs ~0.73 (+7pp) → 2.5 wins
    assert s["line"] == 2.5
    assert s["raw_edge_pct"] == pytest.approx(10.0, abs=1.0)


def test_thin_market_line_is_skipped():
    thin = [_totals(2.5, 2.10, 1.80, n=2), _totals(1.5, 1.30, 3.50)]
    s = _ou_signal("Lazio vs Milan", "serie_a", GP, thin, None, None, True)
    assert s["line"] == 1.5


def test_gated_league_says_so_even_with_a_juicy_edge():
    s = _ou_signal("Arsenal vs Chelsea", "premier_league", GP, TOTALS, None, None, False)
    assert s["bet"]["status"] == "gated"
    assert s["line"] == 2.5  # still shows the model/market comparison


def test_missing_inputs_are_named_not_zeroed():
    assert _ou_signal("A vs B", "serie_a", GP, [], None, None, True)["bet"]["status"] == "no_odds"
    assert _ou_signal("A vs B", "serie_a", {}, TOTALS, None, None, True)["bet"]["status"] == "no_model"
    assert _ou_signal("A vs B", "serie_a", None, None, None, None, True)["bet"]["status"] == "no_model"


def test_slip_entry_on_an_unpriced_line_falls_back_to_avg_odds():
    # Slip says 2.5 but only the consensus price exists (no Pinnacle) → use avg over/under
    t = {"line": 2.5, "over": 2.0, "under": 1.9, "bookmakers_count": 4,
         "all_bookmakers": [{"bookmaker": "Bet365", "over": 2.0, "under": 1.9}]}
    sel = {"match": "X vs Y", "market": "O/U 2.5", "selection": "Over 2.5", "edge_pct": 7.5}
    s = _ou_signal("X vs Y", "serie_a", GP, [t], sel, None, True)
    assert s["market_over"] == pytest.approx((1 / 2.0) / (1 / 2.0 + 1 / 1.9), abs=1e-3)


def test_candidate_outranks_near_miss_but_not_a_journaled_bet():
    cand = {"match": "Lazio vs Milan", "market": "O/U 1.5", "selection": "Over 1.5",
            "edge_pct": 6.22, "best_odds": 1.41, "stake_amount": 15.75}
    nm = {"match": "Lazio vs Milan", "market": "O/U 2.5", "selection": "Over 2.5",
          "edge_pct": 3.0, "min_edge": 7.0, "reason": "below_min_edge"}
    s = _ou_signal("Lazio vs Milan", "serie_a", GP, TOTALS, None, nm, True, candidate=cand)
    assert s["bet"]["status"] == "candidate"
    assert s["line"] == 1.5
    sel = {"match": "Lazio vs Milan", "market": "O/U 2.5", "selection": "Over 2.5", "edge_pct": 8.9}
    s = _ou_signal("Lazio vs Milan", "serie_a", GP, TOTALS, sel, nm, True, candidate=cand)
    assert s["bet"]["status"] == "selected"
    assert s["line"] == 2.5


def test_endpoint_survives_null_lists_in_slip_and_candidates(monkeypatch):
    """A slip written with explicit nulls must not 500 the dashboard (review finding)."""
    import web.app as appmod
    real = appmod._load_json

    def fake(path, default=None):
        name = getattr(path, "name", str(path))
        if name == "unified_bet_slip.json":
            return {"generated_at": "2026-09-04T14:26:00", "selected_bets": None, "near_misses": None}
        if name == "betting_candidates.json":
            return {"generated_at": "2026-09-04T20:05:00", "candidates": None}
        return real(path, default=default)

    monkeypatch.setattr(appmod, "_load_json", fake)
    r = appmod.app.test_client().get("/api/dashboard")
    assert r.status_code == 200
    d = r.get_json()
    assert d["slip_generated_at"] == "2026-09-04T14:26:00"
    assert all("ou" in m and m["ou"]["bet"]["status"] in
               ("none", "gated", "no_odds", "no_model") for m in d["matches"])


def test_a_rejection_at_a_negative_edge_is_not_called_near():
    """The slip files every post-edge rejection under near_misses; on 2026-12-05
    all nine rows read "NEAR O2.5" with edges down to -20.9% against a 4.5% bar."""
    nm = {"match": "Frosinone vs Inter", "market": "O/U 2.5", "selection": "Over 2.5",
          "edge_pct": -20.9, "min_edge": 4.5, "max_edge": 12.0, "gap_pp": 25.4,
          "reason": "below_min_edge", "best_odds": 1.3}
    s = _ou_signal("Frosinone vs Inter", "serie_a", GP, TOTALS, None, nm, True)
    assert s["bet"]["status"] == "no_edge"
    assert s["bet"]["edge_pct"] == -20.9 and s["bet"]["min_edge"] == 4.5, "the gate's own numbers stay on the pill"

    level = dict(nm, edge_pct=0.0)
    assert _ou_signal("Frosinone vs Inter", "serie_a", GP, TOTALS, None, level, True)["bet"]["status"] == "no_edge"
    short = dict(nm, edge_pct=0.4, gap_pp=4.1)
    assert _ou_signal("Frosinone vs Inter", "serie_a", GP, TOTALS, None, short, True)["bet"]["status"] == "near_miss"


def test_the_template_knows_every_status_the_endpoint_can_send():
    from pathlib import Path

    import web.app as wa

    page = (Path(wa.__file__).parent / "templates" / "dashboard.html").read_text()
    for status in ("selected", "candidate", "near_miss", "no_edge", "gated", "no_odds", "no_model"):
        assert f"case '{status}':" in page, status
        assert f"{status}:" in page.split("const _BET_TIER = {")[1].split("}")[0], status
    detail = (Path(wa.__file__).parent / "templates" / "prediction_detail.html").read_text()
    assert "no_edge:" in detail and "near_miss:" in detail


def test_a_rejection_inside_the_band_is_a_near_miss_with_the_gates_reason():
    """A positive edge the gate priced and refused is NEAR whatever refused it,
    and carries the gate's own reason. There is no "vetoed" tier: the factor
    veto that had one is gone (2026-12-06) and no page knows the word."""
    import re
    from pathlib import Path

    import web.app as wa

    nm = {"match": "Atalanta vs Cagliari", "market": "O/U 2.5", "selection": "Over 2.5",
          "edge_pct": 7.5, "min_edge": 7.0, "max_edge": 10.0, "gap_pp": 0.0,
          "reason": "no_pinnacle_reference", "best_odds": 2.02}
    s = _ou_signal("Atalanta vs Cagliari", "serie_a", GP, TOTALS, None, nm, True)
    assert s["bet"]["status"] == "near_miss"
    assert s["bet"]["reason"] == "no_pinnacle_reference"
    assert s["bet"]["edge_pct"] == 7.5
    templates = Path(wa.__file__).parent / "templates"
    for page in ("dashboard.html", "prediction_detail.html"):
        # the word, not the letters: a chart's ctx.moveTo( holds them too
        assert not re.search(r"\bveto(ed|_factor)?\b", (templates / page).read_text(), re.IGNORECASE), page


def test_importing_the_web_app_in_a_test_starts_no_background_writer():
    """The market-analysis loop writes the real tree and acts on its first tick
    whenever odds_full.json is on disk."""
    import web.app as appmod

    assert appmod._in_test_process() is True
    assert appmod._market_maint_thread is None


def test_the_web_process_runs_no_settlement_loop():
    """A thread in the dashboard settled the journal every five minutes beside
    the launchd job that does the same, armed for good by twelve superseded rows
    (63 runs in one day's log) and with a shorter list of steps than the job.
    The job settles; POST /api/settle stays as the button for a person."""
    import web.app as appmod

    source = Path(appmod.__file__).read_text()
    for gone in ("_auto_settle_loop", "start_auto_settle", "_has_unsettled_past_bets"):
        assert gone not in source, f"web/app.py carries {gone} again"
    rules = {rule.rule for rule in appmod.app.url_map.iter_rules()}
    assert "/api/settle/scheduler" not in rules and "/api/settle" in rules


def test_the_web_process_runs_no_schedule_of_its_own():
    """A second scheduler lived in the dashboard, one click on /system away:
    the full pipeline at 07:00 and 19:00 inside a process that runs the code it
    was started with, the per-event markets twice a day (the page's own
    estimate: ~504 credits a run, on a plan of 500 a month), an odds snapshot
    every 15 minutes and a settlement every 30 through the Sofascore-era
    matchday updater, beside the launchd jobs that do each once. launchd is the
    one schedule; the page reports it and starts nothing."""
    import web.app as appmod

    source = Path(appmod.__file__).read_text()
    for gone in ("_scheduler_loop", "_scheduler_thread", "_scheduler_config", "scheduler_config.json",
                 "full_pipeline_times", "snapshot_interval_min"):
        assert gone not in source, f"web/app.py carries {gone} again"
    rules = {rule.rule for rule in appmod.app.url_map.iter_rules()}
    assert not {"/api/scheduler/toggle", "/api/scheduler/config"} & rules
    assert "/api/scheduler/status" in rules

    with appmod.app.test_client() as client:
        body = client.get("/api/scheduler/status").get_json()
    assert {"launchd_jobs", "automations", "match_windows", "match_clock_error"} <= set(body)
    assert not {"active", "config", "next_runs", "log"} & set(body)

    page = (Path(appmod.__file__).parent / "templates" / "system.html").read_text()
    for gone in ("toggleScheduler", "applyPreset", "updateSchedulerConfig", "/api/scheduler/toggle",
                 "/api/scheduler/config", "sched-toggle", "cfg-pipeline-times"):
        assert gone not in page, f"the system page carries {gone} again"
    # every element the status renderer writes into is still on the page
    script = page[page.index("async function loadSchedulerStatus()"):]
    script = script[:script.index("// ── LOG VIEWER")]
    import re

    for element in set(re.findall(r"getElementById\('([^']+)'\)", script)):
        assert f'id="{element}"' in page, f"loadSchedulerStatus writes into #{element}, which the page no longer has"
