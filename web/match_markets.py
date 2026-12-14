"""One match, every market the system can price, each with its honesty tier.

Assembly only: nothing here computes a probability. Each row is read from an
artifact an existing engine wrote, and carries the engine that wrote it and
the skill tier that engine earned on held-out data:

  A  skill above base rate demonstrated on held-out data, read from the file
     the engine's own walk-forward wrote (the 1X2 model's release gate, the
     goal-timing simulator's gate, the player floors' backtest)
  B  priceable, expect about base rate (Poisson-derived goal markets, the
     O/U rows, anything whose gate did not pass or is not on file)
  C  base rate only (red card, penalty, anytime scorer)

No tier A is written as a constant: a row is A only while a file says so.

A market with no engine behind it is not in the payload at all. Until
2026-12-07 a typed list of them (`not_built`: "Estro finale", corner minutes,
first scorer and brace, other minute intervals, "O tutte") was drawn under
every match with the notes of a design file that is no longer in the tree,
square brackets and all ("FILL: bookmaker definition", "FILL: undefined in
the brief"). Anything
an artifact serves as a per-match CONSTANT (team corners: 5.0 / 4.8 on every
row of extended_markets.json) is listed under `excluded` with the reason.

Italian bet names are kept exactly as the bookmaker lists them.
"""
from __future__ import annotations

from typing import Any

TIER_A, TIER_B, TIER_C = "A", "B", "C"

# Player floor markets: the Italian name of every market the floor engine prices
# (scripts.betting.player_predictions.TARGETS; a test holds the two key sets
# equal). The tier of a row is measured, not declared: see _player_tier.
_PLAYER_MARKET_IT = {
    "shots_o05": ("Tiri totali del giocatore", "Over 0.5"),
    "shots_o15": ("Tiri totali del giocatore", "Over 1.5"),
    "shots_o25": ("Tiri totali del giocatore", "Over 2.5"),
    "sot_o05": ("Tiri in porta", "Over 0.5"),
    "sot_o15": ("Tiri in porta", "Over 1.5"),
    "fouls_o05": ("Falli commessi giocatore", "Over 0.5"),
    "fouls_o15": ("Falli commessi giocatore", "Over 1.5"),
    "fouled_o05": ("Falli subiti giocatore", "Over 0.5"),
    "goalscorer": ("Giocatore marcatore", "Sì"),
    "assists": ("Assist giocatore", "Sì"),
    "carded": ("Giocatore ammonito o espulso", "Sì"),
}

def _pct(p: Any) -> float | None:
    try:
        v = float(p)
    except (TypeError, ValueError):
        return None
    if v != v:  # NaN
        return None
    return round(v * 100.0, 1)


def _p(v: Any) -> float | None:
    """Probability of an artifact cell. Cells are {"prob": x, "fair_odds": y};
    siblings like booking_points["expected"] are bare floats and must not be
    read as cells (live 500 on 2026-09-05)."""
    return v.get("prob") if isinstance(v, dict) else None


def _row(group: str, bet_type: str, selection: str, prob: Any, tier: str,
         source: str, **extra) -> dict[str, Any] | None:
    pct = _pct(prob)
    if pct is None:
        return None
    r = {"group": group, "bet_type": bet_type, "selection": selection,
         "probability_pct": pct, "tier": tier, "source": source}
    r.update(extra)
    return r


def _reasoning(pred: dict, goal_pred: dict) -> list[str]:
    out: list[str] = []
    hx, ax = pred.get("home_xg"), pred.get("away_xg")
    if hx is not None and ax is not None:
        out.append(f"xG {hx} v {ax}")
    if goal_pred.get("expected_total_goals") is not None:
        out.append(f"expected total goals {goal_pred['expected_total_goals']}")
    for side, key in (("home", "home_factors"), ("away", "away_factors"), ("", "neutral_factors")):
        for f in pred.get(key) or []:
            out.append(f"{side + ': ' if side else ''}{f}")
    mk = pred.get("market_implied") or {}
    if mk.get("home") is not None:
        out.append(f"market implied H/D/A {_pct(mk.get('home'))}/{_pct(mk.get('draw'))}/{_pct(mk.get('away'))}% ({mk.get('source', '')})")
    if pred.get("confidence_level"):
        out.append(f"confidence {pred['confidence_level']}")
    if pred.get("methods_used"):
        out.append("methods " + ", ".join(pred["methods_used"]))
    return out


def _one_x_two_tier(pred: dict, release_gate: dict | None) -> tuple[str, float | None, str]:
    """(tier, measured skill, source) of the 1x2 finale rows.

    Tier A needs both halves of the claim: the number on the row is the gated
    model's (``one_x_two_source`` "model"; the xG models' Poisson standing in
    for a model that is not on file has no gate of its own), and that model's
    release record says it beat the base rate on its gate folds (``vs_base_rate``,
    or the same fields of a record written in baseline mode before that key
    existed). Until 2026-12-06 every 1x2 row was tier A by a constant, a
    stand-in's included.
    """
    source = "1x2_model" if pred.get("one_x_two_source") == "model" else "stand_in"
    gate = release_gate or {}
    base = gate.get("vs_base_rate")
    if not isinstance(base, dict) and gate.get("mode") == "baseline":
        base = {"skill": gate.get("skill_vs_naive"), "z": gate.get("vs_naive_z"),
                "min_skill": gate.get("min_skill"), "min_z": gate.get("min_z")}
    if source != "1x2_model" or not isinstance(base, dict):
        return TIER_B, None, source
    try:
        skill, z = float(base["skill"]), float(base["z"])
        passed = skill >= float(base["min_skill"]) and z >= float(base["min_z"])
    except (KeyError, TypeError, ValueError):
        return TIER_B, None, source
    return (TIER_A if passed else TIER_B), skill, source


def _player_tier(key: str, market: dict, role: str | None, floors_gate: dict | None) -> tuple[str, float | None]:
    """(tier, measured skill) of one player row, from the player model's own
    walk-forward (``floors_gate``: what ``player_predictions.floors_gates``
    hands over, the gate of the fit in use, read at request time):

      A  the market passed its gate in this role (skill against the base rate of
         the man's position, on held-out seasons), among men with a history
         like his: a man with a thin record is read from the gate of thin records
      B  measured in this role and short of the gate; or the number is of the
         fit before the one the gate measured (a match already played)
      C  the row is the position's base rate (no model, or a man with no line on
         file), the model had seen the match it is asked about, or nothing was
         measured: no gate of this fit, or the market is not in it

    Until 2026-12-05 every floor row was tier A by a constant, on a validation
    run in June against a player table that no longer exists."""
    source = market.get("source")
    if source in ("position_base", "model_after"):
        return TIER_C, None
    table = ((floors_gate or {}).get("thin") if market.get("thin") else floors_gate) or {}
    if role == "mixed":
        # A predicted starter's price is a blend of the two roles by his start
        # probability. Each role was scored with its own model; the blend was
        # not, so it is B at best and carries no skill of its own. (It took the
        # starter's tier A and skill, with a substitute leg that had failed.)
        legs = [(table.get(r) or {}).get(key) for r in ("starter", "sub")]
        return (TIER_B if all(isinstance(g, dict) for g in legs) else TIER_C), None
    g = (table.get(role or "starter") or {}).get(key)
    if not isinstance(g, dict):
        return TIER_C, None
    if source == "model_earlier":
        return TIER_B, None
    return (TIER_A if g.get("passed") else TIER_B), g.get("skill")


def _split_row(split: dict | None, halves_gate: dict, key: str, role: str | None = None,
               market: dict | None = None) -> dict | None:
    """Per-half probabilities with their own tier: A only where the per-half
    backtest (data/models/player_floors/halves_backtest.json) passed for this
    market; a flat timing share is tier C by construction (declared, not measured).

    That backtest is of STARTERS (score_halves scores a starter's 45/rest
    split). A substitute's split is the second half alone and a predicted
    starter's is a blend of the two: neither was scored, both are C.

    A split is cut from the row's own number (``market``), so it cannot be
    worth more than the row: C when the row is the position's base rate or the
    model had seen the match, B at best (no skill of its own) when the number
    is of the fit before the one the gate measured, or the man has a thin
    history (the per-half backtest scores all starters together)."""
    if not split:
        return None
    g = (halves_gate or {}).get(key)
    source, thin = (market or {}).get("source"), bool((market or {}).get("thin"))
    measured = (isinstance(g, dict) and split.get("timing") != "flat" and (role or "starter") == "starter"
                and source not in ("position_base", "model_after"))
    lesser = source == "model_earlier" or thin
    tier = ("A" if g.get("passed") and not lesser else "B") if measured else "C"  # type: ignore[union-attr]
    return {"1h_pct": _pct(split["1h"]), "2h_pct": _pct(split["2h"]),
            "both_pct": _pct(split["both"]) if split.get("both") is not None else None,
            "timing": split.get("timing"), "tier": tier,
            "skill": g.get("skill") if measured and not lesser else None}  # type: ignore[union-attr]


def build_match_markets(match_key: str, *, pred: dict | None, goal_pred: dict | None,
                        ext: dict | None, engine_bet: dict | None,
                        players: dict | None, kickoff_utc: str | None = None,
                        league: str | None = None, sim: list[dict[str, Any]] | None = None,
                        halves_gate: dict | None = None, floors_gate: dict | None = None,
                        one_x_two_gate: dict | None = None, counts: dict | None = None) -> dict[str, Any]:
    """Assemble the per-match market list. Every input is an already-loaded dict
    (or None when the artifact has no row for this match). `sim` is the
    goal-process simulator's row list (scripts/models/goal_process.served_rows):
    where it prices a bet the independent-Poisson artifact also prices, the
    simulator row REPLACES the artifact row (its tier comes from a walk-forward
    backtest; the artifact's tier B is a label, not a measurement)."""
    pred = pred or {}
    goal_pred = goal_pred or {}
    ext = ext or {}
    rows: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    missing: list[str] = []

    def add(r):
        if r:
            rows.append(r)

    # ---- Principali: 1x2 finale (the served 1X2; tier from its release gate) ---
    probs = pred.get("probabilities") or {}
    if probs:
        tier, skill, source = _one_x_two_tier(pred, one_x_two_gate)
        for sel, key in (("1", "home"), ("X", "draw"), ("2", "away")):
            add(_row("Principali", "1x2 finale", sel, probs.get(key), tier, source, skill=skill))
        # Draw no bet: the same served 1X2, the draw refunded. `probability_pct`
        # is the bet winning, `push_pct` the stake coming back (the pick engine
        # prices the pair: edge = p x odds + push - 1). Tier B whatever the 1X2's:
        # the release gate scored the three-way forecast, not a side with the
        # draw refunded, and a tier A here would rank it above measured rows.
        for sel, key in (("1", "home"), ("2", "away")):
            add(_row("Principali", "Draw no bet", sel, probs.get(key), "B", source,
                     push_pct=_pct(probs.get("draw"))))
    else:
        missing.append("predictions.json row")

    # ---- Under/over 0.5 … 4.5 (O/U blend: the money model on 1.5 / 2.5) -------
    have_ou = False
    for line in ("0.5", "1.5", "2.5", "3.5", "4.5"):
        p_over = goal_pred.get(f"over_{line.replace('.', '_')}")
        if p_over is None:
            continue
        have_ou = True
        add(_row("Under/over", "Under/over", f"Over {line}", p_over, TIER_B, "ou_blend",
                 bet_line=line in ("1.5", "2.5")))
        add(_row("Under/over", "Under/over", f"Under {line}", 1 - float(p_over), TIER_B, "ou_blend",
                 bet_line=False))
    if not sim:
        for line in ("5.5", "6.5"):
            excluded.append({"bet_type": "Under/over", "selection": f"Over/Under {line}",
                             "reason": "goal-process simulator rows unavailable for this match"})
    if not have_ou:
        missing.append("goal_predictions.json row")

    # ---- Poisson-derived (extended_markets.json, tier B) ----------------------
    dc = ext.get("double_chance") or {}
    for sel in ("1X", "X2", "12"):
        add(_row("Doppia chance", "Doppia chance", sel, (dc.get(sel) or {}).get("prob"), TIER_B, "poisson"))
    for mg in ext.get("multi_goal") or []:
        add(_row("Multi goal", "Multi goal", mg.get("range", "?"), mg.get("prob"), TIER_B, "poisson"))
    wm = ext.get("winning_margin") or {}
    for sel, key in (("0", "draw"), ("1 casa", "home_by_1"), ("2 casa", "home_by_2"), ("3+ casa", "home_by_3_plus"),
                     ("1 ospite", "away_by_1"), ("2 ospite", "away_by_2"), ("3+ ospite", "away_by_3_plus")):
        add(_row("Somma gol", "Margine di vittoria", sel, (wm.get(key) or {}).get("prob"), TIER_B, "poisson"))
    for es in (ext.get("exact_score") or [])[:10]:
        add(_row("Risultati", "Risultato esatto", es.get("score", "?"), es.get("prob"), TIER_B, "poisson"))
    tt = ext.get("team_totals") or {}
    for side, label in (("home", "Casa"), ("away", "Ospite")):
        for sel, v in (tt.get(side) or {}).items():
            add(_row("Casa/ospite", f"Gol {label}", sel.replace("_", " ").capitalize(), _p(v), TIER_B, "poisson"))
    wtn = ext.get("win_to_nil") or {}
    for sel, key in (("Casa vince senza subire", "home_win_to_nil"), ("Ospite vince senza subire", "away_win_to_nil"),
                     ("Casa porta inviolata", "home_clean_sheet"), ("Ospite porta inviolata", "away_clean_sheet")):
        add(_row("Casa/ospite", "Vince a zero / Porta inviolata", sel, (wtn.get(key) or {}).get("prob"), TIER_B, "poisson"))
    # Both teams to score: the same score matrix as the rows around it (it was a
    # typed table of club scoring rates; scored at the base rate, hence tier B).
    bt = ext.get("btts") or {}
    for sel, key in (("Sì", "yes"), ("No", "no")):
        add(_row("Goal", "Goal", sel, (bt.get(key) or {}).get("prob"), TIER_B, "poisson"))
    # Handicaps: the same score matrix (tier B). European: a 3-way result with
    # the goals added to the home side; Asian: two ways, a whole line refunds.
    for hkey, cell in (ext.get("european_handicap") or {}).items():
        h = hkey.replace("home_", "")
        for sel, key in (("1", "home"), ("X", "draw"), ("2", "away")):
            add(_row("Handicap", "Handicap europeo", f"{sel} ({h})", _p(cell.get(key)), TIER_B, "poisson"))
    for line_s, cell in (ext.get("asian_handicap") or {}).items():
        try:
            line = float(line_s)
        except ValueError:
            continue
        for side, label, own in (("home", "Casa", line), ("away", "Ospite", -line)):
            c = cell.get(side) or {}
            add(_row("Handicap", "Handicap asiatico", f"{label} {own:+.1f}", c.get("prob"), TIER_B, "poisson",
                     push_pct=_pct(c.get("push"))))
    gbh = ext.get("goal_both_halves") or {}
    for sel, key in (("Sì", "goal_both_halves_yes"), ("No", "goal_both_halves_no")):
        add(_row("Goal", "Gol in entrambi i tempi", sel, (gbh.get(key) or {}).get("prob"), TIER_B, "poisson"))
    oe = ext.get("odd_even") or {}
    for sel, key in (("Pari", "even"), ("Dispari", "odd")):
        add(_row("Goal", "Pari/Dispari", sel, (oe.get(key) or {}).get("prob"), TIER_B, "poisson"))
    tsf = ext.get("team_to_score_first") or {}
    for sel, key in (("Casa", "home"), ("Ospite", "away"), ("Nessuno", "no_goal")):
        add(_row("Goal", "Prima squadra a segnare", sel, (tsf.get(key) or {}).get("prob"), TIER_B, "poisson"))
    fh = ext.get("first_half") or {}
    for sel, key in (("1", "home"), ("X", "draw"), ("2", "away")):
        add(_row("Tempi", "1° tempo 1x2", sel, ((fh.get("result_1x2") or {}).get(key) or {}).get("prob"), TIER_B, "poisson_1h"))
    for sel, v in (fh.get("over_under") or {}).items():
        add(_row("Tempi", "1° tempo under/over", sel.replace("_", " ").capitalize(), _p(v), TIER_B, "poisson_1h"))
    sh = ext.get("second_half_result") or {}
    for sel, key in (("1", "home"), ("X", "draw"), ("2", "away")):
        add(_row("Tempi", "2° tempo 1x2", sel, (sh.get(key) or {}).get("prob"), TIER_B, "poisson"))
    for c in ext.get("htft") or []:
        add(_row("Tempi", "Primo tempo / Finale", c.get("combo", "?"), c.get("prob"), TIER_B, "poisson"))

    # ---- Corner and cards over/under (scripts/prediction/count_totals.py) -------
    # Only the lines whose walk-forward passed are rows (tier A, from the file);
    # every other line is in `excluded` with the file's own numbers. Red card
    # and penalty are the simulator's rare-event rows (group "Speciali match").
    if counts is None:
        excluded.append({"bet_type": "Corner / Cartellini", "selection": "tutti",
                         "reason": "the corners and cards rows could not be built for this match"})
    else:
        for r in counts.get("rows") or []:
            add(dict(r))
        excluded.extend(counts.get("excluded") or [])

    # ---- Giocatori (floor engine; tier from its backtest, see _player_tier) ------
    player_rows: list[dict[str, Any]] = []
    for side in ("home", "away"):
        for pl in ((players or {}).get(f"{side}_players") or []):
            for key, m in (pl.get("markets") or {}).items():
                it = _PLAYER_MARKET_IT.get(key)
                if not it or m.get("prob") is None:
                    continue
                tier, skill = _player_tier(key, m, pl.get("role"), floors_gate)
                player_rows.append({
                    "group": "Giocatori", "bet_type": it[0], "selection": it[1],
                    "player": pl.get("player_name"), "team": pl.get("team") or (pred.get(f"{side}_team") or side),
                    "position": pl.get("position"), "proj_minutes": pl.get("proj_minutes"),
                    # confirmed | predicted | recent — the basis of the XI this row assumes
                    "lineup": pl.get("lineup"), "xi_status": pl.get("xi_status"), "start_pct": pl.get("start_pct"),
                    "start_prob": pl.get("start_prob"),   # calibrated P(starts) used by the price
                    "role": pl.get("role"),               # starter | sub | mixed: what the price is given
                    "probability_pct": _pct(m["prob"]), "tier": tier, "skill": skill, "source": "player_floors",
                    "basis": m.get("source"),             # model | model_earlier | model_after | position_base
                    "thin_history": bool(m.get("thin")),  # scored among men with a short record
                    "interval": "90'",
                    # E3 (2026-09-05): share of the side's expected count for this stat,
                    # and the per-half split (None on the position-base fallback)
                    "contribution_pct": m.get("contribution_pct"),
                    "split": _split_row(m.get("split"), halves_gate, key, pl.get("role"), m),
                })
    if players is None:
        missing.append("player floors (no lineup or engine)" if (league or pred.get("league", "serie_a")) == "serie_a"
                       else "player floors (engine is Serie A only)")

    # ---- Goal-process simulator: replaces its Poisson twins, adds the rest ----
    if sim:
        twins = {(r["bet_type"], r["selection"]) for r in sim}
        rows = [r for r in rows if (r["bet_type"], r["selection"]) not in twins]
        rows.extend(sim)
    else:
        missing.append("goal-process simulator rows (Vince o quasi, Minuti, 2° tempo under/over)"
                       + ("" if (league or pred.get("league", "serie_a")) == "serie_a" else " (profile and gate are Serie A only)"))

    n_tier = {t: sum(1 for r in rows if r["tier"] == t) for t in (TIER_A, TIER_B, TIER_C)}
    for t in n_tier:
        n_tier[t] += sum(1 for r in player_rows if r["tier"] == t)
    return {
        "match": match_key,
        "league": league or pred.get("league"),
        "kickoff_utc": kickoff_utc,
        "engine_bet": engine_bet or {"status": "none"},
        "reasoning": _reasoning(pred, goal_pred),
        "tiers": {"A": "skill above base rate on held-out data",
                  "B": "priceable; expect about base rate",
                  "C": "base rate only"},
        "counts": n_tier,
        "markets": rows,
        "players": player_rows,
        "excluded": excluded,
        "missing": missing,
    }


def assemble_market_inputs(match_key: str, *, pred: dict, load_json, league: str | None = None) -> dict[str, Any]:
    """Load every artifact build_match_markets needs for ONE match (all but
    `engine_bet`, which only the dashboard route derives). `load_json(path,
    default)` is the caller's reader (the app's cached one, or a plain read),
    so the prediction page and the pick engine assemble the same inputs."""
    from pathlib import Path

    from config.settings import DATA_DIR, UPCOMING_DIR

    def _rows(raw) -> list:
        if isinstance(raw, list):
            return [r for r in raw if isinstance(r, dict)]
        if isinstance(raw, dict):
            return [r for r in (raw.get("predictions") or []) if isinstance(r, dict)]
        return []

    league = league or pred.get("league", "serie_a")
    goal = next((g for g in _rows(load_json(UPCOMING_DIR / "goal_predictions.json", []))
                 if g.get("match") == match_key), None)
    ext_raw = load_json(UPCOMING_DIR / "extended_markets.json", {})
    ext = (ext_raw.get("matches", {}) if isinstance(ext_raw, dict) else {}).get(match_key)
    odds_file = "odds_full.json" if league == "serie_a" else f"odds_full_{league}.json"
    odds_raw = load_json(UPCOMING_DIR / odds_file, {})
    odds = ((odds_raw.get("matches", {}) if isinstance(odds_raw, dict) else {}).get(match_key)) or {}
    try:
        from scripts.betting.player_predictions import match_player_floors
        players = match_player_floors(match_key, pred.get("home_team", ""), pred.get("away_team", ""), league,
                                      date=pred.get("date"))
    except Exception as exc:  # noqa: BLE001 - the floor engine must never take the page down
        import logging
        logging.getLogger(__name__).warning("match-markets: player floors failed for %s: %s", match_key, exc)
        players = None
    sim_rows = None
    if goal:
        try:
            from scripts.models.goal_process import rare_event_rows, served_rows
            sim_rows = (served_rows(goal.get("expected_home_goals"), goal.get("expected_away_goals"),
                                    goal.get("over_2_5"), league=league or "serie_a")
                        + rare_event_rows(league or "serie_a")) or None
        except Exception as e:  # noqa: BLE001 - a simulator failure must not 404 the page
            import logging
            logging.getLogger(__name__).warning("goal_process rows unavailable for %s: %s", match_key, e)
    counts = None
    try:
        from scripts.prediction.count_totals import served_rows as count_rows
        day = pred.get("date") or (odds.get("commence_time") or "")[:10]
        if day and pred.get("home_team") and pred.get("away_team"):
            counts = count_rows(pred["home_team"], pred["away_team"], day[:10])
    except Exception as e:  # noqa: BLE001 - a family of rows must not 404 the page
        import logging
        logging.getLogger(__name__).warning("count_totals rows unavailable for %s: %s", match_key, e)
    # the gates of the player model IN USE (none when the files are of another fit)
    from scripts.betting.player_predictions import floors_gates
    floors_gate, halves_gate = floors_gates()
    # the 1X2 model's release record (retrain_no_odds_catboost.evaluate_gate)
    one_x_two_gate = (load_json(Path(DATA_DIR) / "models" / "universal" / "catboost_no_odds_metadata.json", {})
                      or {}).get("release_gate") or {}
    return {"pred": pred, "goal_pred": goal, "ext": ext, "players": players, "sim": sim_rows,
            "halves_gate": halves_gate, "floors_gate": floors_gate, "one_x_two_gate": one_x_two_gate,
            "counts": counts,
            "kickoff_utc": odds.get("commence_time"), "league": league}
