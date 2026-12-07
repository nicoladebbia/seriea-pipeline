"""The risk gates are applied where a stake is made, by one reader.

Until 2026-12-06 the verdict (drawdown, a run without a win, the bankroll
floor) was applied by the morning run alone, which places no bet:

  * "Stakes reduced to 50%": it scaled the ``--bankroll`` it passed down, and
    the engine overwrote that with the live bankroll. The log said 50%, the
    /betting page said 25% of full, the stake was the full one.
  * "Betting paused": it returned before the pipeline ran (no data, no
    predictions that day) and the T-30 run, which never asked the gates, went
    on journaling real bets.

Now ``betting_unified._make_bet`` reads ``risk_controls.money_verdict``: real
stakes off puts the selection on PAPER with the reason, gates that cannot be
read are closed, and a cut multiplies the stake once the slate is chosen
(``apply_risk_cut``), so it changes a size and never which bets there are.
The other writers of real money ask the same verdict: the promoted mirror
(``market_promotion.journal_promoted``) and the chat's placements
(``web.advisor``).
"""

from __future__ import annotations

import ast
import json
import types
from pathlib import Path

import pytest

from scripts.betting import market_promotion as MP
from scripts.betting import risk_controls as rc


def _record(*profits, market="O/U 2.5", stake=10.0):
    return [{"status": "won" if p > 0 else "lost", "profit": p, "market": market, "stake": stake} for p in profits]


OPEN: list = []
# peak 1300, now 1100: 15.4% off the peak (warning at 15, limit at 25); the run ends on wins
CUT = _record(100, 100, 100, -70, -70, -70, 5, 5)
# peak 1300, now 950: 26.9% off the peak
PAUSED = _record(100, 100, 100, -120, -120, -120, 5, 5)
# ten lost O/U bets (ROI -100% on 10), then two wins elsewhere: no drawdown, no losing run
OU_STOPPED = _record(*[-10] * 10) + _record(100, 100, market="DC")


@pytest.fixture
def record(monkeypatch):
    """Hand the gates a settled record (the journal's initial bankroll is 1000)."""
    monkeypatch.setattr("scripts.betting.ledger.get_initial_bankroll", lambda: 1000.0)

    def use(bets):
        if isinstance(bets, Exception):

            def reader():
                raise bets
        else:

            def reader():
                return list(bets)

        monkeypatch.setattr(rc, "_load_settled_bets", reader)

    use(OPEN)
    return use


@pytest.fixture
def real_money(tmp_path):
    """O/U 2.5 has beaten the price: its selections are real money."""
    models = tmp_path / "over_under"
    models.mkdir(parents=True)
    (models / "ou_2_5_catboost_metadata.json").write_text(json.dumps({"market_benchmark": {"verdict": "beats_market"}}))
    MP.evaluate_promotions([], [], real_all=[], engine_paper=[], models_dir=models)


def _bet(best_odds=2.45, match="Udinese vs Lazio", cut=True):
    """A fresh engine's O/U 2.5 bet (the gates are read once per engine), at
    the stake run() leaves it with: built, then cut once the slate is chosen
    (``cut=False``: as _make_bet hands it on)."""
    from scripts.betting.betting_unified import UnifiedBettingEngine

    engine = UnifiedBettingEngine()
    bet = engine._make_bet(
        match,
        "2026-12-13",
        "O/U 2.5",
        "Over 2.5",
        0.483,
        0.40,
        best_odds,
        "Pinnacle",
        best_odds,
        best_odds - 0.05,
        5,
        min_edge_override=7.0,
    )
    if bet is not None and cut:
        engine.apply_risk_cut([bet])
    return engine, bet


# ---------------------------------------------------------------------------
# the verdict
def test_the_gates_levels_on_a_record(record):
    assert rc.check_risk_gates()["stake_multiplier"] == 1.0

    record(CUT)
    gates = rc.check_risk_gates()
    assert (gates["allow_betting"], gates["reduce_stakes"], gates["stake_multiplier"]) == (True, True, 0.5)
    assert gates["checks"]["drawdown"]["current_drawdown_pct"] == 15.4

    record(PAUSED)
    gates = rc.check_risk_gates()
    assert (gates["allow_betting"], gates["stake_multiplier"], gates["stress_multiplier"]) == (False, 0.0, 0.5)
    assert gates["reason"].startswith("Drawdown 26.9% exceeds limit 25.0%")


def test_money_verdict_is_real_or_paper_a_multiplier_and_the_reason(record):
    assert rc.money_verdict(rc.read_gates(), "O/U 2.5") == (True, 1.0, "")

    record(CUT)
    real, multiplier, why = rc.money_verdict(rc.read_gates(), "O/U 2.5")
    assert (real, multiplier) == (True, 0.5) and why.startswith("stake x0.5: Drawdown 15.4% approaching limit 25.0%")

    record(PAUSED)
    real, multiplier, why = rc.money_verdict(rc.read_gates(), "O/U 2.5")
    assert (real, multiplier) == (False, 0.5), "a paper selection is sized at the stress multiplier, not at zero"
    assert why.startswith("risk pause: Drawdown 26.9% exceeds limit 25.0%")


def test_a_stopped_family_is_off_for_its_own_bets_and_cuts_nobody_elses(record):
    record(OU_STOPPED)
    gates = rc.read_gates()
    assert gates["allow_betting"] is True and gates["stake_multiplier"] == 1.0
    assert gates["checks"]["market_health"]["killed"] == {"O/U": "O/U (10 bets, -100.0% ROI)"}
    for market in ("O/U 1.5", "O/U 2.5", "totals"):
        assert rc.money_verdict(gates, market) == (False, 1.0, "risk stop on this market: O/U (10 bets, -100.0% ROI)")
    assert rc.money_verdict(gates, "DC") == (True, 1.0, "")


def test_a_journal_row_and_a_candidate_bet_are_filed_under_the_same_family():
    assert {rc.market_family(m) for m in ("O/U 1.5", "O/U 2.5", "O/U_Over 2.5", "totals")} == {"O/U"}
    assert rc.market_family("h2h") == rc.market_family("1X2") == "1X2"
    assert rc.market_family("AH -0.5") == rc.market_family("spreads") == "AH"
    assert rc.market_family("DC") == "DC" and rc.market_family("BTTS") == "BTTS"


def test_gates_that_cannot_be_read_are_closed_not_open(record, caplog):
    """The old reader answered [] for a journal it could not parse: no bets,
    no drawdown, every gate open."""
    record(ValueError("Expecting value: line 1 column 1 (char 0)"))
    with pytest.raises(ValueError):
        rc.check_risk_gates()
    gates = rc.read_gates()
    assert gates["allow_betting"] is False and gates["unreadable"] is True
    real, multiplier, why = rc.money_verdict(gates, "O/U 2.5")
    assert (real, multiplier) == (False, 0.5)
    assert why.startswith("risk pause: risk gates unreadable (ValueError: Expecting value")
    assert "Risk gates could not be read, real stakes are off" in caplog.text


def test_a_verdict_with_no_answer_in_it_is_closed():
    assert rc.money_verdict({}, "O/U 2.5")[0] is False


def test_the_gates_read_the_ledgers_own_record(ledger_in_tmp):
    """One reader of the journal: the drawdown that cuts a stake is the one
    the pages show (a second reader stood in risk_controls, with its own sort)."""
    from scripts.betting import ledger

    bets = {}
    for i, profit in enumerate([100, 100, 100, -70, -70, -70, 5, 5]):
        bets[f"b{i}"] = {
            "bet_id": f"b{i}",
            "status": "won" if profit > 0 else "lost",
            "profit": profit,
            "stake": 10.0,
            "odds": 2.0,
            "market": "O/U 2.5",
            "selection": "Over 2.5",
            "match": f"A{i} vs B{i}",
            "date": f"2026-11-{i + 1:02d}",
            "settled_at": f"2026-11-{i + 1:02d}T22:00:00+00:00",
        }
    ledger.JOURNAL_PATH.write_text(json.dumps({"metadata": {"initial_bankroll": 1000.0}, "bets": bets}))

    gates = rc.check_risk_gates()
    on_the_page = ledger.get_metrics(include_alerts=False)["bankroll"]["drawdown_pct"]
    assert gates["checks"]["drawdown"]["current_drawdown_pct"] == round(on_the_page, 1) == 15.4
    assert gates["stake_multiplier"] == 0.5 and gates["n_settled"] == 8


def test_a_journal_that_cannot_be_parsed_closes_the_gates_and_the_pages_are_told(ledger_in_tmp):
    """The production reader on a real file (the fixtures used to hand the
    gates a copy of its body): a journal cut off mid-write is closed gates,
    and the verdict file the pages read says so. Without that write /betting
    went on showing the last good verdict."""
    from scripts.betting import ledger

    rc.RISK_STATE_PATH.write_text(json.dumps({"allow_betting": True, "reduce_stakes": False, "stake_multiplier": 1.0}))
    ledger.JOURNAL_PATH.write_text('{"metadata": {"initial_bankroll": 1000.0}, "bets": {"b0": {"status": "wo')

    gates = rc.read_gates()
    assert gates["allow_betting"] is False and gates["unreadable"] is True
    on_file = json.loads(rc.RISK_STATE_PATH.read_text())
    assert on_file["allow_betting"] is False and on_file["reason"].startswith("risk gates unreadable")
    assert on_file["timestamp"]


def test_a_stopped_family_and_a_pause_are_alerts_of_the_ledger(record):
    """`_risk_gate_alerts` alerted on a pause only, and said "unavailable"
    (a WARNING) for gates the engine treats as closed."""
    from scripts.betting import ledger

    assert ledger._risk_gate_alerts({}) == []
    record(CUT)
    assert ledger._risk_gate_alerts({}) == [], "a cut is shown by the stake level, it is not an alert"
    record(OU_STOPPED)
    assert ledger._risk_gate_alerts({}) == [{
        "level": "CRITICAL", "source": "risk",
        "message": "REAL STAKES OFF on O/U (10 bets, -100.0% ROI): its selections go on paper"}]
    record(PAUSED)
    (alert,) = ledger._risk_gate_alerts({})
    assert alert["level"] == "CRITICAL" and alert["message"].startswith("BETTING PAUSED — Drawdown 26.9%")
    record(OSError("bet_journal.json: Input/output error"))
    (alert,) = ledger._risk_gate_alerts({})
    assert alert["level"] == "CRITICAL" and "risk gates unreadable (OSError" in alert["message"]


LIMITS_FILE = Path(__file__).resolve().parent.parent / "config" / "bankroll.yaml"


def _limits_file(tmp_path, monkeypatch, text):
    from scripts.betting import bankroll_loader

    path = tmp_path / "bankroll.yaml"
    path.write_text(text)
    monkeypatch.setattr(bankroll_loader, "_CONFIG_PATH", path)
    return path


def test_every_limit_the_gates_use_is_named_in_the_limits_file(monkeypatch):
    """The family stop's two limits stood in the code alone: the file headed
    "risk limits" did not name them, so nobody could change them there."""
    from scripts.betting import bankroll_loader

    if not LIMITS_FILE.exists():
        pytest.skip("no config/bankroll.yaml in this checkout")
    monkeypatch.setattr(bankroll_loader, "_CONFIG_PATH", LIMITS_FILE)
    on_file = bankroll_loader.load_bankroll_config(strict=True)
    import yaml

    named = yaml.safe_load(LIMITS_FILE.read_text())
    assert set(bankroll_loader._DEFAULTS) <= set(named), "a limit that is the hardcoded copy's alone"
    cfg = rc.RiskConfig()
    assert (cfg.market_kill_min_bets, cfg.market_kill_roi_threshold) == (
        on_file["market_kill_min_bets"], on_file["market_kill_roi_threshold"])
    assert cfg.max_drawdown_pct == on_file["max_drawdown_pct"] > cfg.warning_drawdown_pct


def test_a_limit_changed_in_the_file_reaches_a_process_already_running(record, tmp_path, monkeypatch):
    """The limits were read once, at import. "A pause lifts when a limit in
    config/bankroll.yaml is changed" was true of the T-30 run (a new process
    each time) and not of the dashboard or the Telegram bot: they refused a
    placement on the old limit and rewrote risk_state.json with the old
    verdict under an engine that was staking on the new one."""
    import os

    path = _limits_file(tmp_path, monkeypatch, "max_drawdown_pct: 25.0\nwarning_drawdown_pct: 15.0\n")
    record(PAUSED)   # 26.9% off the peak
    assert rc.read_gates()["allow_betting"] is False
    assert rc.money_verdict(rc.read_gates(), "O/U 2.5")[0] is False

    path.write_text("max_drawdown_pct: 40.0\nwarning_drawdown_pct: 15.0\n")
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))   # same size: the date says it changed
    gates = rc.read_gates()
    assert gates["allow_betting"] is True and gates["stake_multiplier"] == 0.5
    assert rc.money_verdict(gates, "O/U 2.5")[:2] == (True, 0.5)
    assert rc.RiskConfig().max_drawdown_pct == 40.0
    assert rc.RiskConfig(max_drawdown_pct=30.0).max_drawdown_pct == 30.0, "a limit named by the caller is the caller's"


def test_limits_nobody_can_read_close_the_gates(record, tmp_path, monkeypatch, caplog):
    """A limits file that is there and cannot be read was the hardcoded copy,
    in silence: the limits somebody set, replaced by the ones shipped."""
    _limits_file(tmp_path, monkeypatch, "max_drawdown_pct: [25.0\n")
    record(OPEN)
    with caplog.at_level("ERROR"):
        gates = rc.read_gates()
    assert gates["allow_betting"] is False and gates["unreadable"] is True
    assert "bankroll.yaml cannot be read" in gates["reason"]
    assert "Risk gates could not be read, real stakes are off" in caplog.text
    real, multiplier, why = rc.money_verdict(gates, "O/U 2.5")
    assert real is False and multiplier == 0.5 and "bankroll.yaml cannot be read" in why
    assert json.loads(rc.RISK_STATE_PATH.read_text())["allow_betting"] is False

    # a list where the table of limits should be is not a set of limits either
    _limits_file(tmp_path, monkeypatch, "- 25.0\n- 15.0\n")
    assert rc.read_gates()["allow_betting"] is False

    # no file at all is the hardcoded copy: nothing was set
    from scripts.betting import bankroll_loader

    monkeypatch.setattr(bankroll_loader, "_CONFIG_PATH", tmp_path / "absent.yaml")
    assert rc.read_gates()["allow_betting"] is True


# ---------------------------------------------------------------------------
# the stake
def test_a_cut_halves_the_stake_and_changes_nothing_else_about_the_bet(record, real_money):
    _, full = _bet()
    record(CUT)
    _, cut = _bet()

    assert full is not None and cut is not None
    assert (cut.edge_pct, cut.kelly_raw, cut.kelly_adj, cut.best_odds, cut.confidence_tier, cut.paper) == (
        full.edge_pct,
        full.kelly_raw,
        full.kelly_adj,
        full.best_odds,
        full.confidence_tier,
        False,
    )
    assert cut.stake_pct == pytest.approx(full.stake_pct / 2, abs=0.006)
    assert cut.stake_amount == pytest.approx(full.stake_amount / 2, abs=0.06)
    assert cut.stake_scale == pytest.approx(full.stake_scale / 2)
    assert "stake x0.5: Drawdown 15.4%" in cut.stake_note and "Drawdown" not in full.stake_note


def test_a_cut_never_drops_a_bet_the_full_stake_would_take(record, real_money):
    """The stake floor (0.20% of the bankroll) is asked of the bet's own
    Kelly: the cut comes after it, so it changes a size and never the slate."""
    _, full = _bet(best_odds=2.16)
    assert full is not None and 0.20 <= full.stake_pct < 0.40, "the example must sit just above the floor"
    record(CUT)
    _, cut = _bet(best_odds=2.16)
    assert cut is not None and cut.stake_pct == pytest.approx(full.stake_pct / 2, abs=0.006)


def test_the_cut_is_applied_once_after_the_slate_is_chosen(record, real_money):
    """In _make_bet (the first version) the cut stake was what the later rules
    were asked of: a penalised bet is dropped under 0.3% of the bankroll and
    the exposure caps count stake, so half stakes kept a different slate."""
    import inspect

    from scripts.betting.betting_unified import UnifiedBettingEngine

    _, full = _bet()
    record(CUT)
    engine, built = _bet(cut=False)
    assert (built.stake_pct, built.stake_amount) == (full.stake_pct, full.stake_amount), "uncut until the slate is chosen"
    assert built.risk_scale == 0.5 and built.risk_cut_applied is False

    assert engine.apply_risk_cut([built]) == 1
    assert built.stake_amount == pytest.approx(full.stake_amount / 2, abs=0.006)
    assert engine.apply_risk_cut([built]) == 0, "a second pass must not halve it again"
    assert built.stake_amount == pytest.approx(full.stake_amount / 2, abs=0.006)

    run = inspect.getsource(UnifiedBettingEngine.run)
    assert run.index("self.stamp_prices(") < run.index("self.select_books(") \
        < run.index("self.apply_risk_cut(") < run.index("self.generate_bet_slip(")


def test_a_pause_puts_a_real_selection_on_paper_with_the_reason(record, real_money):
    engine, real = _bet()
    assert real.paper is False and engine.generate_bet_slip([real]).bets == [real]

    record(PAUSED)
    engine, paused = _bet()
    assert paused is not None, "a paused market is still priced"
    assert paused.paper is True
    assert paused.paper_reason.startswith("risk pause: Drawdown 26.9% exceeds limit 25.0%")
    assert paused.stake_amount == pytest.approx(real.stake_amount / 2, abs=0.06)
    slip = engine.generate_bet_slip([paused])
    assert slip.bets == [] and slip.paper_bets == [paused] and slip.total_stake == 0


def test_a_pause_is_named_beside_the_markets_own_reason(record):
    """No promotion state on file: the market is on paper anyway. The pause
    is still on the row, or a paused book looks like an ordinary paper one."""
    record(PAUSED)
    _, bet = _bet()
    assert bet.paper is True
    first, second = bet.paper_reason.split("; ", 1)
    assert first == "paper: incumbent record not evaluated yet" and second.startswith("risk pause: Drawdown 26.9%")


def test_a_stopped_family_is_priced_on_paper(record, real_money):
    record(OU_STOPPED)
    engine, bet = _bet()
    assert bet is not None and bet.paper is True
    assert bet.paper_reason == "risk stop on this market: O/U (10 bets, -100.0% ROI)"
    assert engine.cfg.market_rules["O/U_Over"]["enabled"] is True, "its rule is not switched off behind the page's back"


def test_an_unreadable_record_stakes_no_real_money(record, real_money):
    record(OSError("bet_journal.json: Input/output error"))
    _, bet = _bet()
    assert bet is not None and bet.paper is True
    assert bet.paper_reason.startswith("risk pause: risk gates unreadable (OSError")


def test_the_gates_are_read_once_per_engine_run(record, real_money, monkeypatch):
    calls = []
    real_check = rc.check_risk_gates
    monkeypatch.setattr(rc, "check_risk_gates", lambda *a, **k: calls.append(1) or real_check(*a, **k))
    from scripts.betting.betting_unified import UnifiedBettingEngine

    engine = UnifiedBettingEngine()
    for _ in range(3):
        engine._make_bet(
            "Udinese vs Lazio",
            "2026-12-13",
            "O/U 2.5",
            "Over 2.5",
            0.483,
            0.40,
            2.45,
            "Pinnacle",
            2.45,
            2.40,
            5,
            min_edge_override=7.0,
        )
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# one reader
def test_the_morning_run_runs_the_pipeline_whatever_the_gates_say(record, monkeypatch, tmp_path):
    """On a pause it returned before the pipeline ran; on a cut it passed down
    a bankroll the engine overwrote. It asks the gates nothing now."""
    import scripts.pipeline.health_check as health_check
    import scripts.pipeline.scheduler as scheduler

    record(PAUSED)
    asked, cards, commands = [], [], []
    monkeypatch.setattr(rc, "check_risk_gates", lambda *a, **k: asked.append(1) or {})
    monkeypatch.setattr(scheduler, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(scheduler, "refresh_odds_api_fixture_list", lambda: None)
    monkeypatch.setattr(health_check, "run_health_check", lambda: {"overall_status": "HEALTHY", "issues": []})
    monkeypatch.setattr(scheduler, "send_notification", lambda message, title="": cards.append(title))
    monkeypatch.setattr(
        scheduler.subprocess,
        "run",
        lambda cmd, **k: commands.append(cmd) or types.SimpleNamespace(returncode=0, stdout="", stderr=""),
    )

    assert scheduler.run_pipeline(bankroll=1019.19, leagues=["serie_a"]) is True
    assert len(commands) == 1, "the pipeline must run on a paused book too"
    assert commands[0][commands[0].index("--bankroll") + 1] == "1019.19", "no bankroll is scaled on the way down"
    assert asked == [] and cards == []


def _names_used(path) -> set[str]:
    """Every name a module's CODE uses (comments and docstrings are not code)."""
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.ImportFrom | ast.Import):
            names.update(alias.name.split(".")[-1] for alias in node.names)
    return names


def test_every_writer_of_real_money_asks_the_gates_and_nobody_else_sizes_on_them():
    """Three functions put a stake in the real journal: the engine's bet
    builder, the promoted mirror and the chat's placements. The first version
    gated the engine alone and a test pinned exactly that."""
    import inspect

    root = Path(__file__).resolve().parent.parent
    users = set()
    for folder in ("scripts", "web", "config", "ml", "features", "pipeline", "models"):
        for path in sorted((root / folder).rglob("*.py")):
            if "money_verdict" in _names_used(path):
                users.add(str(path.relative_to(root)))
    assert users == {
        "scripts/betting/betting_unified.py",
        "scripts/betting/market_promotion.py",
        "web/advisor.py",
        "web/money_page.py",  # shows the stake level the gates give; it stakes nothing and writes no journal
    }

    from scripts.betting.betting_unified import UnifiedBettingEngine
    from web import advisor

    assert "self._risk_verdict(" in inspect.getsource(UnifiedBettingEngine._make_bet)
    assert "money_verdict(" in inspect.getsource(UnifiedBettingEngine._risk_verdict)
    assert "money_verdict(" in inspect.getsource(MP.journal_promoted)
    assert "money_verdict(" in inspect.getsource(advisor._stake_under_the_gates)
    assert inspect.getsource(advisor._tool_place_bet).count("_stake_under_the_gates(") == 2, "place and place_all"
    assert "money_verdict(" in inspect.getsource(advisor._tool_build_parlay)

    # and every call of the journal's writer in the code folders is one of
    # those, a paper journal's, or a person's own record of a bet they placed
    writers = set()
    for folder in ("scripts", "web"):
        for path in sorted((root / folder).rglob("*.py")):
            names = _names_used(path)
            if {"add_bet", "journal_add_bet"} & names and path.name != "bet_journal.py":
                writers.add(str(path.relative_to(root)))
    assert writers == {
        "scripts/betting/betting_unified.py",   # journal_real_bets (gated in _make_bet), the paper journals
        "scripts/betting/market_promotion.py",  # journal_promoted
        "scripts/betting/picks.py",             # the paper pick journal
        "scripts/betting/inplay.py",            # the in-play paper journal
        "web/advisor.py",                       # _tool_place_bet (the "I placed this" button went with the old Betting page)
    }, "a new writer of the journal: does it stake real money, and does it ask the gates?"

    # the morning run asks the gates nothing, and the engine reads the journal
    # through the gates alone (a second read once switched a rule off in run())
    scheduler = root / "scripts" / "pipeline" / "scheduler.py"
    run_pipeline = next(node for node in ast.parse(scheduler.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "run_pipeline")
    called = {n.id for n in ast.walk(run_pipeline) if isinstance(n, ast.Name)} | {
        alias.name for n in ast.walk(run_pipeline) if isinstance(n, ast.ImportFrom) for alias in n.names}
    assert not {"check_risk_gates", "read_gates", "money_verdict"} & called
    assert not {"check_market_health", "_load_settled_bets"} & _names_used(root / "scripts" / "betting" / "betting_unified.py")


# ---------------------------------------------------------------------------
# the other writers of real money, and a bet already on a ticket
@pytest.fixture
def journals(tmp_path, monkeypatch, ledger_in_tmp):
    """The real and the paper journal in tmp (the ledger's copy with them)."""
    from scripts.betting import bet_journal as BJ

    monkeypatch.setattr(BJ, "JOURNAL_PATH", tmp_path / "bet_journal.json")
    monkeypatch.setattr(BJ, "PAPER_JOURNAL_PATH", tmp_path / "paper_journal.json")
    return BJ


PICK = {
    "match": "Udinese vs Lazio", "date": "2026-12-13", "market": "player_shots", "selection": "Thauvin Over 1.5",
    "model_prob": 0.62, "odds": 2.05, "stake": 10.0, "edge_pct": 6.0, "pipeline_status": "pick",
    "extra": {"takeable_price": True},
}


def test_a_promoted_pick_is_mirrored_at_the_gates_level_or_not_at_all(journals, record):
    """The second writer of real money asked nobody: a paused book would have
    taken every promoted pick at its full stake."""
    record(OPEN)
    assert MP.journal_promoted(dict(PICK), "pick-1", bankroll=1000.0)
    (full,) = journals.get_pending_bets()
    assert full["stake"] > 0 and full["risk_scale"] == 1.0

    record(CUT)
    assert MP.journal_promoted(dict(PICK, match="Roma vs Milan"), "pick-2", bankroll=1000.0)
    cut = next(b for b in journals.get_pending_bets() if b["match"] == "Roma vs Milan")
    assert cut["stake"] == pytest.approx(full["stake"] / 2, abs=0.006) and cut["risk_scale"] == 0.5
    # the mirror taken before the cut is offered again by the next cycle: it keeps its level
    assert MP.journal_promoted(dict(PICK), "pick-1", bankroll=1000.0)
    again = next(b for b in journals.get_pending_bets() if b["match"] == "Udinese vs Lazio")
    assert (again["stake"], again["risk_scale"]) == (full["stake"], 1.0)

    record(PAUSED)
    assert MP.journal_promoted(dict(PICK, match="Como vs Pisa"), "pick-3", bankroll=1000.0) is None
    record(_record(*[-10] * 10, market="player_shots") + _record(100, 100, market="DC"))
    assert MP.journal_promoted(dict(PICK, match="Como vs Pisa"), "pick-3", bankroll=1000.0) is None, "its own family is stopped"
    record(OSError("bet_journal.json: Input/output error"))
    assert MP.journal_promoted(dict(PICK, match="Como vs Pisa"), "pick-3", bankroll=1000.0) is None
    assert sorted(b["match"] for b in journals.get_pending_bets()) == ["Roma vs Milan", "Udinese vs Lazio"]


def _slip_on_disk(tmp_path, monkeypatch, *bets):
    """The slip as save_bet_slip writes its real selections."""
    from dataclasses import asdict

    from web import advisor

    monkeypatch.setattr(advisor, "UPCOMING_DIR", tmp_path)
    (tmp_path / "unified_bet_slip.json").write_text(json.dumps({"selected_bets": [asdict(b) for b in bets]}))
    return advisor


def test_the_chat_places_a_slip_bet_at_the_gates_level_of_now(journals, record, real_money, tmp_path, monkeypatch):
    """The slip on disk is the 12:00 run's. A match settles at 14:25 and the
    drawdown crosses the warning: "place all" journaled the 12:00 stake."""
    record(OPEN)
    _, bet = _bet()
    advisor = _slip_on_disk(tmp_path, monkeypatch, bet)

    record(CUT)
    out = json.loads(advisor._tool_place_bet({"action": "place_all"}))
    assert out["total_placed"] == 1 and out["skipped"] == []
    assert out["placed"][0]["stake"] == pytest.approx(bet.stake_amount / 2, abs=0.006)
    assert out["stake_level_note"].startswith("stakes x0.5: Drawdown 15.4% approaching limit 25.0%")
    (row,) = journals.get_pending_bets()
    assert (row["stake"], row["risk_scale"]) == (out["placed"][0]["stake"], 0.5)

    # the cut ends: the bet already on the journal keeps the level it was ticketed at
    record(OPEN)
    again = json.loads(advisor._tool_place_bet({"match": "Udinese"}))
    assert again["stake"] == row["stake"] and journals.get_pending_bets()[0]["stake"] == row["stake"]

    # a slip sized UNDER the cut, placed after it ended: brought back to full
    record(CUT)
    _, sized_cut = _bet(match="Roma vs Milan")
    advisor = _slip_on_disk(tmp_path, monkeypatch, sized_cut)
    record(OPEN)
    placed = json.loads(advisor._tool_place_bet({"match": "Roma"}))
    assert placed["stake"] == pytest.approx(bet.stake_amount, abs=0.02) and placed["stake_level_note"] == ""


def test_the_chat_places_nothing_while_real_stakes_are_off(journals, record, real_money, tmp_path, monkeypatch):
    record(OPEN)
    _, one = _bet()
    _, two = _bet(match="Roma vs Milan")
    advisor = _slip_on_disk(tmp_path, monkeypatch, one, two)

    record(PAUSED)
    out = json.loads(advisor._tool_place_bet({"action": "place_all"}))
    assert out["total_placed"] == 0 and len(out["skipped"]) == 2
    assert out["skipped"][0]["reason"].startswith("Real stakes are off: risk pause: Drawdown 26.9% exceeds limit 25.0%")
    # at a stake the person typed too: a pause is not a size
    single = json.loads(advisor._tool_place_bet({"match": "Udinese", "stake": 50}))
    assert single["error"].startswith("Real stakes are off: risk pause: Drawdown 26.9%") and "bet_id" not in single
    parlay = json.loads(advisor._tool_build_parlay({"auto_best": 2, "place": True, "stake": 20}))
    assert parlay["placed"] is False and parlay["parlay"]["real_stakes"] is False
    assert parlay["note"].startswith("NOT placed. Real stakes are off: risk pause")
    assert parlay["parlay"]["suggested_stake"] == 0

    record(OU_STOPPED)   # the legs' own family: a multiple of stopped bets is not placed either
    assert json.loads(advisor._tool_place_bet({"action": "place_all"}))["total_placed"] == 0
    parlay = json.loads(advisor._tool_build_parlay({"auto_best": 2, "place": True}))
    assert parlay["placed"] is False and "risk stop on this market: O/U" in parlay["note"]

    record(OSError("bet_journal.json: Input/output error"))
    assert json.loads(advisor._tool_place_bet({"action": "place_all"}))["total_placed"] == 0
    assert journals.get_pending_bets() == []


def test_the_chats_parlay_stake_carries_the_cut(journals, record, real_money, tmp_path, monkeypatch):
    record(OPEN)
    _, one = _bet()
    _, two = _bet(match="Roma vs Milan")
    advisor = _slip_on_disk(tmp_path, monkeypatch, one, two)
    full = json.loads(advisor._tool_build_parlay({"auto_best": 2}))["parlay"]
    assert full["real_stakes"] is True and full["suggested_stake"] > 0

    record(CUT)
    built = json.loads(advisor._tool_build_parlay({"auto_best": 2, "place": True}))
    assert built["parlay"]["suggested_stake"] == pytest.approx(full["suggested_stake"] / 2, abs=0.006)
    assert any("stakes x0.5" in w for w in built["warnings"])
    assert built["placed"] is True
    (row,) = journals.get_pending_bets()
    assert (row["market"], row["stake"], row["risk_scale"]) == ("PARLAY", built["parlay"]["suggested_stake"], 0.5)


def _at_t30(bet, now):
    from datetime import timedelta

    bet.kickoff = (now + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return bet


def test_a_bet_already_on_a_ticket_is_not_restaked_or_withdrawn_by_a_later_verdict(journals, record, real_money):
    """A normal Sunday: the 12:00 run tickets the 15:00 match's Over 2.5 (it
    is inside the three-hour window) and the person places it. The 12:30 match
    settles at 14:25; the 14:30 run reads other gates. A cut rewrote the row's
    stake (the P&L of a placed bet then computed on half of it); a pause
    withdrew the row as "no longer selected", and a superseded bet is never
    settled."""
    from datetime import UTC, datetime, timedelta

    from scripts.betting.betting_unified import journal_real_bets

    now = datetime(2026, 12, 13, 11, 0, tzinfo=UTC)
    record(OPEN)
    _, first = _bet()
    _at_t30(first, now + timedelta(hours=2))        # the 15:00 match, priced by the 12:00 run
    kickoffs = {first.match: first.kickoff}
    out = journal_real_bets([first], placed_at=now.isoformat(), kickoffs=kickoffs, now=now)
    assert out["recorded"] == 1
    (ticket,) = journals.get_pending_bets()
    assert (ticket["stake"], ticket["risk_scale"]) == (first.stake_amount, 1.0)

    # 14:30, a cut has begun: the run sizes the same selection at half
    later = now + timedelta(hours=2)
    record(CUT)
    _, halved = _bet()
    halved.kickoff = first.kickoff
    assert halved.stake_amount == pytest.approx(first.stake_amount / 2, abs=0.006)
    out = journal_real_bets([halved], placed_at=later.isoformat(), kickoffs=kickoffs, now=later)
    (row,) = journals.get_pending_bets()
    assert row["stake"] == pytest.approx(ticket["stake"], abs=0.02), "a placed bet's stake was halved on the record"
    assert row["risk_scale"] == 1.0 and out["withdrawn"] == 0

    # 14:45, a pause: the selection is this run's PAPER candidate, the ticket stands
    record(PAUSED)
    _, paused = _bet()
    paused.kickoff = first.kickoff
    assert paused.paper is True
    out = journal_real_bets([], placed_at=later.isoformat(), kickoffs=kickoffs, now=later, held=[paused])
    assert (out["withdrawn"], out["held"]) == (0, 1)
    (row,) = journals.get_pending_bets()
    assert row["status"] == "pending" and row["stake"] == pytest.approx(ticket["stake"], abs=0.02)

    # a selection the run really dropped (not on paper either) is still withdrawn
    out = journal_real_bets([], placed_at=later.isoformat(), kickoffs=kickoffs, now=later, held=[])
    assert out["withdrawn"] == 1 and journals.get_pending_bets(include_superseded=False) == []


def test_a_bet_ticketed_under_a_cut_stays_cut_when_the_cut_ends(journals, record, real_money):
    from datetime import UTC, datetime, timedelta

    from scripts.betting.betting_unified import journal_real_bets

    now = datetime(2026, 12, 13, 11, 0, tzinfo=UTC)
    record(CUT)
    _, halved = _bet()
    _at_t30(halved, now + timedelta(hours=2))
    kickoffs = {halved.match: halved.kickoff}
    journal_real_bets([halved], placed_at=now.isoformat(), kickoffs=kickoffs, now=now)
    (ticket,) = journals.get_pending_bets()
    assert ticket["risk_scale"] == 0.5

    record(OPEN)
    _, full = _bet()
    full.kickoff = halved.kickoff
    later = now + timedelta(hours=2)
    journal_real_bets([full], placed_at=later.isoformat(), kickoffs=kickoffs, now=later)
    (row,) = journals.get_pending_bets()
    assert row["stake"] == pytest.approx(ticket["stake"], abs=0.02) and row["risk_scale"] == 0.5


def test_the_engine_does_not_write_over_a_bet_a_person_placed(journals, record, real_money, tmp_path, monkeypatch):
    """The chat journals a slip bet at the price and stake the person gives
    ("I got 2.50, put 20 on it"). The engine's next cycle, fifteen minutes
    later, wrote its own price and stake over the row and took it back as its
    own (so the cycle after that could withdraw it)."""
    from datetime import UTC, datetime

    from scripts.betting.betting_unified import journal_real_bets

    now = datetime(2026, 12, 13, 13, 0, tzinfo=UTC)
    record(OPEN)
    _, bet = _bet()
    _at_t30(bet, now)
    advisor = _slip_on_disk(tmp_path, monkeypatch, bet)
    placed = json.loads(advisor._tool_place_bet({"match": "Udinese", "odds": 2.5, "stake": 20}))
    assert (placed["odds"], placed["stake"]) == (2.5, 20)

    kickoffs = {bet.match: bet.kickoff}
    out = journal_real_bets([bet], placed_at=now.isoformat(), kickoffs=kickoffs, now=now)
    # on the record, so not a refused bet; and not "recorded" either: that
    # count is what the journal accepted from this run, which wrote nothing
    assert (out["recorded"], out["theirs"], out["blocked"]) == (0, 1, [])
    (row,) = journals.get_pending_bets()
    assert (row["odds"], row["stake"], row["pipeline_status"], row["risk_scale"]) == (2.5, 20, "advisor_placed", None)

    # and a run that no longer selects it does not withdraw it
    out = journal_real_bets([], placed_at=now.isoformat(), kickoffs=kickoffs, now=now)
    assert out["withdrawn"] == 0 and journals.get_pending_bets(include_superseded=False)[0]["stake"] == 20


def _two_lines(engine, match="Udinese vs Lazio"):
    """The engine's Over 2.5 (real: it has beaten the price) and Over 1.5
    (paper: no evidence) on one match."""
    over_25 = engine._make_bet(match, "2026-12-13", "O/U 2.5", "Over 2.5", 0.483, 0.40, 2.45, "Pinnacle",
                               2.45, 2.40, 5, min_edge_override=7.0)
    over_15 = engine._make_bet(match, "2026-12-13", "O/U 1.5", "Over 1.5", 0.80, 0.70, 1.45, "Pinnacle",
                               1.45, 1.40, 5, min_edge_override=5.0)
    assert over_25 is not None and over_15 is not None
    assert (over_25.paper, over_15.paper) == (False, True)
    return over_25, over_15


def _ticket(journals, market, selection, writer, match="Udinese vs Lazio", date="2026-12-13"):
    return journals.add_bet({"match": match, "date": date, "market": market, "selection": selection,
                             "odds": 1.45, "stake": 12.0, "edge_pct": 6.0, "pipeline_status": writer})


def test_a_ticket_the_run_holds_keeps_its_matchs_one_slot(journals, record, real_money):
    """Over 1.5 is ticketed as real money; its line then goes back to paper
    (each line has its own gate). The row stands (journal_real_bets holds it),
    and the next run took Over 2.5 on the same match as well: two real tickets
    where the rules give a match one."""
    from scripts.betting.betting_unified import UnifiedBettingEngine, standing_tickets

    record(OPEN)
    engine = UnifiedBettingEngine()
    over_25, over_15 = _two_lines(engine)

    # nothing on the journal: the real line is taken
    real, paper = engine.select_books([over_25, over_15])
    assert real == [over_25] and paper == [over_15] and standing_tickets([over_25, over_15]) == []

    # Over 1.5 was ticketed by an earlier run, when its line staked real money
    _ticket(journals, "O/U 1.5", "Over 1.5", "current")
    (standing,) = standing_tickets([over_25, over_15])
    assert (standing["selection"], standing["stake"]) == ("Over 1.5", 12.0)
    over_25.is_selected = over_15.is_selected = False
    real, paper = engine.select_books([over_25, over_15])
    assert real == [], "a second real ticket on a match that has one"
    assert paper == [over_15]


def test_the_engines_own_row_for_a_bet_it_still_makes_or_has_dropped_holds_nothing(journals, record, real_money):
    """The run refreshes its own row of a selection it still makes with real
    money and withdraws one it no longer makes: neither takes a slot, or the
    engine would block its own bet and then withdraw the ticket."""
    from scripts.betting.betting_unified import UnifiedBettingEngine, standing_tickets

    record(OPEN)
    engine = UnifiedBettingEngine()
    over_25, over_15 = _two_lines(engine)
    _ticket(journals, "O/U 2.5", "Over 2.5", "current")          # still a real candidate: refreshed
    _ticket(journals, "O/U 3.5", "Over 3.5", "current")          # not a candidate any more: withdrawn
    _ticket(journals, "O/U 1.5", "Over 1.5", "current", date="2026-05-03")   # the same fixture, another day
    assert standing_tickets([over_25, over_15]) == []
    real, _ = engine.select_books([over_25, over_15])
    assert real == [over_25]


def test_a_bet_a_person_placed_by_hand_has_its_matchs_slot(journals, record, real_money):
    """The engine never withdraws or rewrites a row a person placed. The
    portfolio still skipped it as "will be replaced by the current run": a
    person takes Over 2.5 through the chat, a later run no longer selects it
    and takes Over 1.5, and the match carries two real tickets."""
    from scripts.betting.betting_unified import UnifiedBettingEngine, standing_tickets

    record(OPEN)
    engine = UnifiedBettingEngine()
    over_25, over_15 = _two_lines(engine)
    over_15.paper = False            # the day the 1.5 line stakes real money too
    _ticket(journals, "O/U 2.5", "Over 2.5", "advisor_placed")
    (theirs,) = standing_tickets([over_15])
    assert theirs["pipeline_status"] == "advisor_placed"
    real, _ = engine.select_books([over_15])
    assert real == [], "the engine's bet on a match a person has already bet"

    # another match is nobody's slot but its own
    elsewhere, _ = _two_lines(engine, match="Roma vs Milan")
    real, _ = engine.select_books([over_15, elsewhere])
    assert real == [elsewhere]

    # a promoted pick's mirror and a parlay are other books: they take no slot
    # (one that did would have the engine withdraw its own ticket a cycle later)
    journals.settle_bet(next(b["bet_id"] for b in journals.get_pending_bets()), "void")
    _ticket(journals, "player_shots", "Thauvin Over 1.5", "pick:promoted")
    _ticket(journals, "PARLAY", "2-leg parlay", "advisor_parlay")
    assert standing_tickets([over_15]) == []
    over_15.is_selected = False
    real, _ = engine.select_books([over_15])
    assert real == [over_15]


def test_a_stake_is_not_raised_through_the_chat_while_real_stakes_are_off(journals, record, real_money, tmp_path,
                                                                           monkeypatch):
    """"Update the stake" writes the journal too. Placing small and raising
    it afterwards was a way round a pause and round a market's own stop."""
    record(OPEN)
    _, bet = _bet()
    advisor = _slip_on_disk(tmp_path, monkeypatch, bet)
    placed = json.loads(advisor._tool_place_bet({"match": "Udinese", "stake": 10}))
    assert placed["stake"] == 10

    record(PAUSED)
    out = json.loads(advisor._tool_manage_bets({"action": "update", "match": "Udinese", "stake": 50}))
    assert out["total_updated"] == 0 and len(out["refused"]) == 1
    assert out["refused"][0]["reason"].startswith("Real stakes are off: risk pause: Drawdown 26.9%")
    assert "stake raise(s) refused" in out["message"]
    assert journals.get_pending_bets()[0]["stake"] == 10

    record(OU_STOPPED)
    out = json.loads(advisor._tool_manage_bets({"action": "update", "match": "Udinese", "stake": 50}))
    assert out["total_updated"] == 0 and "risk stop on this market: O/U" in out["refused"][0]["reason"]

    # less money, or another price, is always taken
    out = json.loads(advisor._tool_manage_bets({"action": "update", "match": "Udinese", "stake": 5, "odds": 2.6}))
    assert out["total_updated"] == 1 and out["refused"] == []
    (row,) = journals.get_pending_bets()
    assert (row["stake"], row["odds"]) == (5, 2.6)

    # and with the gates open a person's raise is theirs to make
    record(OPEN)
    out = json.loads(advisor._tool_manage_bets({"action": "update", "match": "Udinese", "stake": 30}))
    assert out["total_updated"] == 1 and journals.get_pending_bets()[0]["stake"] == 30


def test_a_settled_parlay_is_not_written_over_by_the_same_parlay_placed_again(journals, record, real_money, tmp_path,
                                                                             monkeypatch):
    """The parlay's id is its clubs and its day, and the placement wrote
    ``journal[id] = entry``: asked again after the matches, it put a settled
    row back to pending."""
    record(OPEN)
    _, one = _bet()
    _, two = _bet(match="Roma vs Milan")
    advisor = _slip_on_disk(tmp_path, monkeypatch, one, two)
    built = json.loads(advisor._tool_build_parlay({"auto_best": 2, "place": True}))
    assert built["placed"] is True
    assert journals.settle_bet(built["parlay_id"], "lost") is True

    again = json.loads(advisor._tool_build_parlay({"auto_best": 2, "place": True}))
    assert again["placed"] is False and "already on the journal as lost" in again["note"]
    assert journals.get_pending_bets() == []


# ---------------------------------------------------------------------------
# a journal is read, changed and written under its lock
def _callee(node) -> str:
    func = node.func if isinstance(node, ast.Call) else node
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _unlocked_journal_writes(path) -> list[str]:
    """Every write of a journal in a module's code that is neither in a
    function decorated with the journal's lock nor inside ``with journal_lock``."""
    found: list[str] = []

    def walk(node, locked: bool, where: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            where = node.name
            locked = any(_callee(d) == "_with_journal_lock" for d in node.decorator_list)
        elif isinstance(node, ast.With):
            locked = locked or any(
                isinstance(item.context_expr, ast.Call) and _callee(item.context_expr) == "journal_lock"
                for item in node.items)
        elif isinstance(node, ast.Call):
            journal_write = _callee(node) == "_save_journal" or (
                _callee(node) == "_atomic_write" and node.args and _callee(node.args[0]) == "JOURNAL_PATH")
            if journal_write and not locked:
                found.append(f"{path.name}:{node.lineno} in {where}")
        for child in ast.iter_child_nodes(node):
            walk(child, locked, where)

    walk(ast.parse(path.read_text()), False, "<module>")
    return found


def test_every_write_of_a_journal_is_made_under_its_lock(tmp_path):
    """The settlement job writes the journal every five minutes and the T-30
    run, the closing-price capture and the chat write it between. A writer
    that reads before another's write and saves after it puts the other's row
    back as it was: a settled bet pending again, or a new bet gone."""
    root = Path(__file__).resolve().parent.parent
    unlocked: list[str] = []
    for folder in ("scripts", "web"):
        for path in sorted((root / folder).rglob("*.py")):
            unlocked += _unlocked_journal_writes(path)
    assert unlocked == [], "a journal written outside its lock"

    # the walker sees one that is not
    probe = tmp_path / "probe.py"
    probe.write_text("def f():\n    j = _load_journal()\n    _save_journal(j)\n\n"
                     "@_with_journal_lock\ndef g():\n    _save_journal(1)\n\n"
                     "def h():\n    with journal_lock():\n        _save_journal(1)\n")
    assert _unlocked_journal_writes(probe) == ["probe.py:3 in f"]


@pytest.mark.parametrize("write", ["add_bet", "settle_bet", "update_clv"])
def test_a_journal_writer_waits_while_another_holds_the_lock(journals, write):
    """The lock's decorator sat on the line above add_bet; a function put
    between the two took it, and the one writer every real bet goes through
    read and wrote the journal with nothing held. No test noticed."""
    import threading

    row = {"match": "Udinese vs Lazio", "date": "2026-12-13", "market": "O/U 2.5", "selection": "Over 2.5",
           "odds": 2.45, "stake": 10.0, "edge_pct": 8.0}
    bet_id = journals.add_bet(dict(row))
    calls = {
        "add_bet": lambda: journals.add_bet({**row, "match": "Roma vs Milan"}),
        "settle_bet": lambda: journals.settle_bet(bet_id, "won"),
        "update_clv": lambda: journals.update_clv(bet_id, 2.30),
    }
    done = threading.Event()

    def writer():
        calls[write]()
        done.set()

    with journals.journal_lock():
        thread = threading.Thread(target=writer, daemon=True)
        thread.start()
        assert not done.wait(0.4), f"{write} wrote the journal while another writer held its lock"
    assert done.wait(10), f"{write} never ran once the lock was free"
    thread.join(5)
