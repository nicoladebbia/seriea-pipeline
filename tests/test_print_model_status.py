"""print_model_status: the O/U models (the ones that place bets) are the headline."""
from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import scripts.diagnostics.print_model_status as pms


def _ou_meta(line=2.5, with_promotion=True):
    m = {
        "line": line, "n_features": 37, "n_training_rows": 6880, "base_rate": 0.5318,
        "cv_metrics": {"overall_log_loss": 0.6568, "overall_brier": 0.2326,
                       "overall_accuracy": 0.5921, "overall_calibration_gap": 0.0433},
        "eval_metrics": {"log_loss": 0.618, "brier": 0.2143, "calibration_gap": 0.0305},
        "quality_gates": {"log_loss_pass": True, "brier_pass": True, "calibration_pass": False},
        "trained_at": "2026-09-04T20:19:32+00:00",
    }
    if with_promotion:
        m["promotion"] = {
            "promoted": True, "decided_at": "2026-09-05T00:19:32+00:00",
            "reason": "better than incumbent by 0.0081 log-loss",
            "holdout": {"n": 1033, "dates": ["2025-02-27", "2026-09-04"],
                        "naive_log_loss": 0.6975,
                        "incumbent": {"log_loss": 0.6261, "calibration_gap": 0.0515}},
        }
    return m


def test_naive_baselines_match_the_entropy_formula():
    ll, brier = pms.naive_baselines(0.5318)
    b = 0.5318
    assert math.isclose(ll, -(b * math.log(b) + (1 - b) * math.log(1 - b)), abs_tol=1e-4)
    assert math.isclose(brier, b * (1 - b), abs_tol=1e-4)


def test_ou_line_status_reads_promotion_and_marks_bet_lines():
    s = pms.ou_line_status(_ou_meta(2.5))
    assert s["bet"] is True and s["trained_at"] == "2026-09-04"
    assert s["promotion"]["promoted"] is True
    assert s["holdout"]["incumbent"]["log_loss"] == 0.6261
    assert s["cv"]["naive_log_loss"] > s["cv"]["log_loss"]      # the model beats naive
    assert pms.ou_line_status(_ou_meta(3.5))["bet"] is False


def test_pre_gate_metadata_is_flagged_not_hidden():
    s = pms.ou_line_status(_ou_meta(1.5, with_promotion=False))
    assert s["promotion"] is None
    text = "\n".join(pms.render_ou([s], None, ["O/U_Over"]))
    assert "UNCONDITIONALLY" in text


def test_journal_edge_aggregates_settled_ou_bets_only():
    now = datetime(2026, 9, 4, tzinfo=UTC)
    journal = {"bets": {
        "a": {"market": "O/U 1.5", "status": "won", "stake": 10, "profit": 5, "clv_pct": 2.0,
              "placed_at": "2026-08-30T10:00"},
        "b": {"market": "O/U 1.5", "status": "lost", "stake": 10, "profit": -10, "clv_pct": -1.0,
              "placed_at": "2026-05-01T10:00"},
        "c": {"market": "O/U 2.5", "status": "superseded", "stake": 10, "profit": 0,
              "placed_at": "2026-08-31T10:00"},          # unsettled: counted as recent only
        "d": {"market": "1X2", "status": "won", "stake": 10, "profit": 9, "clv_pct": 3.0,
              "placed_at": "2026-08-30T10:00"},          # wrong market prefix
    }}
    e = pms.journal_edge(journal, now=now)
    assert set(e["markets"]) == {"O/U 1.5"}
    r = e["markets"]["O/U 1.5"]
    assert r["n"] == 2 and r["roi"] == -25.0 and r["mean_clv"] == 0.5 and r["clv_pos_share"] == 0.5
    assert r["last_placed"] == "2026-08-30"
    assert e["recent_placed"] == 2                       # a + c within 30 days, b too old


def test_report_puts_ou_before_1x2_and_survives_a_missing_1x2_file(monkeypatch, tmp_path, capsys):
    ou = tmp_path / "over_under"
    ou.mkdir()
    (ou / "ou_2_5_catboost_metadata.json").write_text(json.dumps(_ou_meta(2.5)))
    monkeypatch.setattr(pms, "OU_DIR", ou)
    monkeypatch.setattr(pms, "METADATA", tmp_path / "missing_1x2.json")
    monkeypatch.setattr(pms, "JOURNAL", tmp_path / "missing_journal.json")
    monkeypatch.setattr(pms, "enabled_markets", lambda: ["Alt_OU", "O/U_Over"])
    assert pms.main() == 0
    out = capsys.readouterr().out
    assert out.index("PRIMARY") < out.index("SECONDARY") if "SECONDARY" in out else True
    assert "PRIMARY" in out and "PROMOTED" in out and "1X2 section skipped" in out
    assert "Alt_OU, O/U_Over" in out


def test_report_exits_nonzero_only_when_nothing_is_readable(monkeypatch, tmp_path):
    monkeypatch.setattr(pms, "OU_DIR", tmp_path / "nope")
    monkeypatch.setattr(pms, "METADATA", tmp_path / "nope.json")
    monkeypatch.setattr(pms, "JOURNAL", tmp_path / "nope2.json")
    assert pms.main() == 1


def test_the_market_verdict_is_printed_in_words():
    """The O/U section says whether the model beats the PRICE, not only the base rate."""
    from scripts.diagnostics.print_model_status import market_line

    assert "retrain" in market_line(None)
    assert "no price history" in market_line({"verdict": "no_prices"})
    assert "(120)" in market_line({"verdict": "insufficient", "n": 120})
    lost = market_line({"verdict": "no_edge", "n": 1900, "model_log_loss": 0.6978, "market_log_loss": 0.6832,
                        "model_vs_market": -0.0146, "model_vs_market_z": -4.2, "blend_weight_latest": 0.05,
                        "blend_vs_market": -0.0011, "blend_vs_market_z": -1.3})
    assert lost.startswith("NO EDGE OVER THE MARKET") and "-0.0146" in lost and "z -4.20" in lost
    won = market_line({"verdict": "beats_market", "n": 1900, "model_log_loss": 0.67, "market_log_loss": 0.683,
                       "model_vs_market": 0.013, "model_vs_market_z": 3.1, "blend_weight_latest": 0.6,
                       "blend_vs_market": 0.01, "blend_vs_market_z": 2.9})
    assert won.startswith("BEATS THE MARKET")



def test_the_1x2_section_says_what_the_model_was_released_against_and_what_the_price_says():
    """Beating the base rate reads as exactly that, with the market line under it."""
    from scripts.diagnostics.print_model_status import gate_line, render_1x2

    meta = {
        "variant": "universal/no_odds", "n_features": 38, "saved_at": "2026-12-04T21:40:00+00:00",
        "cv_summary": {"last3_accuracy": 0.5123, "last3_logloss": 1.0001, "last3_brier": 0.1999},
        "release_gate": {"mode": "baseline", "n_matches": 1140, "candidate_log_loss": 1.0001,
                         "naive_log_loss": 1.0891, "skill_vs_naive": 0.0817, "vs_naive_z": 6.5},
        "market_benchmark": {"verdict": "no_edge", "n": 1650, "model_log_loss": 1.0019,
                             "market_log_loss": 0.9622, "model_vs_market": -0.0397,
                             "model_vs_market_z": -5.42},
    }

    text = "\n".join(render_1x2(meta))

    assert "vs the base rate on the same 1140 matches" in text and "1.0891" in text
    assert "not an edge" in text
    assert "NO EDGE OVER THE MARKET" in text and "z -5.42" in text

    relative = gate_line({"mode": "relative", "n_matches": 400, "candidate_log_loss": 0.99,
                          "incumbent_log_loss": 0.995})
    assert "previous model" in relative and "0.995" in relative
    assert "retrain" in gate_line({"mode": "absolute"})
    assert gate_line(None) == "not recorded"
    # metadata written before the benchmark existed says so, it does not go blank
    assert "retrain" in "\n".join(render_1x2({"cv_summary": {}}))


# ---------------------------------------------------------------------------
# the walk-forward line is read against the naive forecast of the same rows
# ---------------------------------------------------------------------------

def _cv_meta(**cv):
    m = _ou_meta(2.5)
    m["base_rate"] = 0.5227
    m["cv_metrics"] = {"overall_log_loss": 0.698, "overall_brier": 0.2522, "overall_accuracy": 0.5329,
                       "overall_calibration_gap": 0.1301, **cv}
    return m


def test_the_cv_naive_is_the_trainers_same_row_figure_not_the_whole_sample_one():
    s = pms.ou_line_status(_cv_meta(overall_naive_log_loss=0.7014, overall_naive_brier=0.2541, vs_naive_z=0.8))
    assert s["cv"]["naive_log_loss"] == 0.7014 and s["cv"]["naive_brier"] == 0.2541
    whole_sample, _ = pms.naive_baselines(0.5227)
    assert whole_sample == 0.6921                       # what used to be printed beside 0.698
    line = pms.naive_line(s["cv"])
    assert line.startswith("NOT TOLD APART FROM THE BASE RATE") and "z +0.80" in line and "-0.0034" in line


def test_the_base_rate_line_says_which_way_only_past_the_bar():
    better = pms.ou_line_status(_cv_meta(overall_naive_log_loss=0.7300, vs_naive_z=3.1))
    worse = pms.ou_line_status(_cv_meta(overall_naive_log_loss=0.6800, vs_naive_z=-2.9))
    assert pms.naive_line(better["cv"]).startswith("BEATS THE BASE RATE")
    assert pms.naive_line(worse["cv"]).startswith("WORSE THAN THE BASE RATE")


def test_an_old_metadata_file_says_what_it_cannot_tell():
    old = pms.ou_line_status(_cv_meta())                                   # no same-row naive at all
    assert "not the same rows" in pms.naive_line(old["cv"])
    unstamped = pms.ou_line_status(_cv_meta(overall_naive_log_loss=0.7014))  # naive, no z yet
    assert "significance not recorded" in pms.naive_line(unstamped["cv"])


def test_an_enabled_line_says_whether_the_money_is_real():
    """[BET] is the market switch. The gate's state file says whether a stake is
    real: both incumbents were on paper (rung zero) under a report that printed
    [BET] and nothing else."""
    s = pms.ou_line_status(_ou_meta(2.5))
    paper = {"incumbents": {"ou_over_2_5": {
        "real_stakes": False,
        "real_stakes_reason": "paper: the model does not beat the market price out of fold; paper record 0/50 settled",
        "stake_scale": 0.5, "stake_reason": "since go-live 0/30 settled"}}}
    text = "\n".join(pms.render_ou([s], None, ["O/U_Over"], paper))
    assert "Money      : PAPER — the model does not beat the market price" in text
    assert "REAL STAKES" not in text

    real = {"incumbents": {"ou_over_2_5": {
        "real_stakes": True, "real_stakes_reason": "the model beats the market price out of fold",
        "stake_scale": 0.5, "stake_reason": "since go-live 4/30 settled"}}}
    text = "\n".join(pms.render_ou([s], None, ["O/U_Over"], real))
    assert "Money      : REAL STAKES at stake x0.5 (since go-live 4/30 settled) — the model beats" in text


def test_no_evaluated_state_reads_as_paper_never_as_real():
    s = pms.ou_line_status(_ou_meta(1.5))
    for state in (None, {}, {"incumbents": {}}, {"incumbents": {"ou_over_1_5": {"stake_scale": 0.5}}},
                  {"incumbents": {"ou_over_2_5": {"real_stakes": True}}}):       # the other line's state
        text = "\n".join(pms.render_ou([s], None, ["O/U_Over"], state))
        assert "Money      : PAPER — the promotion gate has no evaluated state" in text, state


def test_a_line_that_is_not_bet_has_no_money_line():
    s = pms.ou_line_status(_ou_meta(3.5))
    assert "Money" not in "\n".join(pms.render_ou([s], None, ["O/U_Over"], {"incumbents": {}}))


def _refused(decided_at="2026-09-06T10:19:08+00:00"):
    return {"line": 2.5, "promotion": {
        "promoted": False, "decided_at": decided_at,
        "reason": "calibration gap worse than incumbent by +0.0478 (tolerance 0.01)",
        "holdout": {"candidate": {"log_loss": 0.5717, "calibration_gap": 0.0492},
                    "incumbent": {"log_loss": 0.5717, "calibration_gap": 0.0014}}}}


def test_a_retrain_the_gate_turned_away_is_printed_under_the_served_model():
    """The served file keeps saying PROMOTED with an older date; the refusal sits beside it."""
    s = pms.ou_line_status(_ou_meta(2.5), _refused())
    out = "\n".join(pms.render_ou([s], None, ["O/U_Over"]))
    assert "PROMOTED 2026-09-05" in out
    assert "Last retrain: HELD 2026-09-06" in out and "calibration gap worse" in out
    assert "still the one served" in out
    assert "retrain ll 0.5717  cal gap 0.0492   served ll 0.5717  cal gap 0.0014" in out


def test_a_refusal_older_than_the_served_model_is_not_news():
    """A later retrain was promoted over it: the candidate file is a leftover."""
    s = pms.ou_line_status(_ou_meta(2.5), _refused("2026-09-01T10:00:00+00:00"))
    assert s["held_candidate"] is None
    assert "Last retrain" not in "\n".join(pms.render_ou([s], None, ["O/U_Over"]))


def test_no_candidate_file_and_a_promoted_candidate_print_nothing_extra():
    assert pms.ou_line_status(_ou_meta(2.5))["held_candidate"] is None
    promoted = _refused()
    promoted["promotion"]["promoted"] = True
    assert pms.ou_line_status(_ou_meta(2.5), promoted)["held_candidate"] is None


def test_a_dry_run_preview_is_not_printed_as_a_refusal():
    """train_over_under --dry-run leaves promoted: False in the same folder."""
    preview = _refused()
    preview["promotion"].update(dry_run=True, would_promote=True, reason="DRY RUN — would PROMOTE: better")
    assert pms.ou_line_status(_ou_meta(2.5), preview)["held_candidate"] is None


def test_the_report_reads_the_candidate_folder_beside_the_served_model(monkeypatch, tmp_path, capsys):
    ou = tmp_path / "over_under"
    (ou / "candidate").mkdir(parents=True)
    (ou / "ou_2_5_catboost_metadata.json").write_text(json.dumps(_ou_meta(2.5)))
    (ou / "candidate" / "ou_2_5_catboost_candidate_metadata.json").write_text(json.dumps(_refused()))
    monkeypatch.setattr(pms, "OU_DIR", ou)
    monkeypatch.setattr(pms, "METADATA", tmp_path / "missing_1x2.json")
    monkeypatch.setattr(pms, "JOURNAL", tmp_path / "missing_journal.json")
    monkeypatch.setattr(pms, "PROMOTION_STATE", tmp_path / "missing_state.json")
    monkeypatch.setattr(pms, "enabled_markets", lambda: ["O/U_Over"])
    assert pms.main() == 0
    assert "Last retrain: HELD 2026-09-06" in capsys.readouterr().out


def test_the_1x2_section_says_what_the_model_is_served_through():
    """The walk-forward numbers above it are the raw model's; the engine may serve another."""
    from scripts.diagnostics.print_model_status import render_1x2, served_line

    assert served_line(None).startswith("the raw model")
    assert "nothing to measure" in served_line({"ships": False, "reason": "nothing to measure a correction on"})

    wf = {"n": 1274, "log_loss_raw": 1.0009, "log_loss_served": 0.9797, "served_vs_raw_z": -3.36,
          "vs_market": {"n": 1270, "log_loss_served": 0.98, "log_loss_market": 0.95, "served_vs_market_z": 5.1}}
    shipped = served_line({"ships": True, "bias": [0.0, -0.5538, -0.315], "bar_z": 2.5, "walk_forward": wf})
    assert shipped.startswith("class bias [0.0, -0.5538, -0.315]")
    assert "0.9797 vs 1.0009 raw on 1274" in shipped and "0.98 vs 0.95" in shipped

    held = served_line({"ships": False, "bias": [0.0, -0.1, 0.0], "bar_z": 2.5,
                        "walk_forward": {**wf, "served_vs_raw_z": -1.1}})
    assert held.startswith("the raw model") and "short of z 2.5" in held

    lines = render_1x2({"calibration": {"ships": True, "bias": [0.0, -0.5538, -0.315], "walk_forward": wf}})
    assert any(line.strip().startswith("Served through:") and "class bias" in line for line in lines)
