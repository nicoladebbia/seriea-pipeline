#!/usr/bin/env python3
"""The goal totals served beside the O/U models (``goal_predictions.json``).

One row per upcoming match. What is in it and where each number comes from:

* ``over_1_5`` / ``over_2_5`` are the trained O/U classifiers' probabilities
  (``component_predictions.over_under_ml`` on the prediction row). They are the
  numbers the betting engine prices and the trainer's gate scores.
* ``expected_total_goals`` is the Poisson mean that gives the 2.5 model's
  probability (the 1.5 model's when that is the only one promoted).
* ``over_0_5`` / ``over_3_5`` / ``over_4_5`` have no model of their own: they are
  that Poisson's, so the ladder is one distribution and never contradicts the
  model beside it.
* ``expected_home_goals`` / ``expected_away_goals`` split that total in the
  ratio of the xG models' two numbers.
* With no promoted O/U model there is no ladder and no total (None): nobody has
  modelled the total. The xG models' own two numbers are then served as the
  expected goals of each side, and their sum is not called a total.

Measured 2026-12-05 on the O/U models' own 1,520 walk-forward matches (log-loss
against the rate of the seasons before): the ladder carried from the 2.5 model
0.5599 on Over 3.5 (rate 0.5665, z -2.3), 0.3466 on Over 4.5 (0.3532, z -2.7),
0.2658 on Over 0.5 (0.2671, z -0.8); the total it implies has a lower squared
error than the rate (z -2.4). The module this replaces served a total built from
a team-strength table and stacked typed modifiers ("big stadium" +0.05 goals,
"strong home favourite" +0.30, "derby" -0.20, form x1.15): without the
modifiers that total lost to the rate on every line (z +3.8 / +4.0 / +2.5) and
its squared error was worse at z +6.2; with them Inter v Torino read Over 2.5
55% (the model) beside Over 3.5 45% (the table), a 10% chance of exactly three
goals. It also wrote ``over_under_bets.json``, a second list of "recommended"
bets (Over and Under, any line, raw price, no band) that the betting page
showed beside the engine's own verdict. Both are gone: a bet is the engine's.

The Poisson of the xG models' own total stays on the row as ``ou_poisson`` so
the component ledger keeps grading it against the classifier; it reaches the
served number only through a weight that ledger deploys on a paired z.
"""

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.leagues import infer_league
from config.settings import DATA_DIR, atomic_write_json
from ml.poisson import calculate_over_probability
from scripts.models import load_predictions
from scripts.utils.match_timing import now_utc

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Share of the trained O/U classifier in the served probability (the rest is the
# Poisson of the xG models' total). It is 1.0: the served number IS the model
# the trainer scores against the base rate and the price, so the evidence that
# unlocks real stakes is about the probability that is bet.
# component_ledger.refit_ou_blend can deploy a per-line weight to
# OU_BLEND_WEIGHTS, on a paired z over settled matches, never on a better mean.
DEFAULT_ML_BLEND_WEIGHT = 1.0
OU_BLEND_WEIGHTS = DATA_DIR / "models" / "ou_blend_weights.json"

# The lines of the served ladder, and the modelled lines in the order the total
# is read from them (2.5 first: its implied total is the one that was measured).
LADDER_LINES = (0.5, 1.5, 2.5, 3.5, 4.5)
TOTAL_FROM_LINES = (2.5, 1.5)

# A Poisson mean outside this range is not a football match; a probability that
# would need one is clamped to the range's end.
MEAN_BOUNDS = (0.05, 12.0)


def load_blend_weights(path: Optional[Path] = None) -> Dict[str, float]:
    """{line_str: ml_weight} deployed by the component ledger, else {}.

    Fail-soft: a missing/unreadable file or an out-of-range value never blocks
    prediction — the default weight applies and the reason is logged.
    """
    path = Path(path) if path else OU_BLEND_WEIGHTS
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    out: Dict[str, float] = {}
    for key, val in (data.get("weights") or {}).items():
        try:
            w = float(val)
        except (TypeError, ValueError):
            log.warning("O/U blend weight for line %s not numeric (%r) — ignored", key, val)
            continue
        if 0.0 <= w <= 1.0:
            out[str(key)] = w
        else:
            log.warning("O/U blend weight for line %s out of [0, 1] (%s) — ignored", key, w)
    if out:
        log.info("Loaded ledger-refit O/U blend weights (fitted %s): %s", data.get("fitted_at"), out)
    return out


def _attr(line: float) -> str:
    """0.5 -> 'over_0_5'."""
    return "over_" + str(float(line)).replace(".", "_")


def poisson_mean_for(p_over: float, line: float) -> float:
    """The Poisson mean whose P(total > line) is ``p_over``.

    P(total > line) rises with the mean, so a bisection finds it. A probability
    no mean inside MEAN_BOUNDS gives is answered with the nearer bound.
    """
    lo, hi = MEAN_BOUNDS
    if p_over <= calculate_over_probability(line, lo):
        return lo
    if p_over >= calculate_over_probability(line, hi):
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        if calculate_over_probability(line, mid) < p_over:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@dataclass
class GoalPrediction:
    """One match's row of goal_predictions.json. A number nobody modelled is None."""

    match: str
    home_team: str
    away_team: str
    date: str

    expected_home_goals: Optional[float] = None
    expected_away_goals: Optional[float] = None
    expected_total_goals: Optional[float] = None

    over_0_5: Optional[float] = None
    over_1_5: Optional[float] = None
    over_2_5: Optional[float] = None
    over_3_5: Optional[float] = None
    over_4_5: Optional[float] = None

    # Which modelled line the total and the unmodelled lines were read from
    # ("2.5", "1.5"), or None when no O/U model is promoted.
    total_from_line: Optional[str] = None

    # Audit trail of the served probability per modelled line ("1.5", "2.5"):
    # the classifier's leg, the Poisson of the xG models' total, and the
    # classifier's weight in the served number. Empty with no promoted model.
    # The component ledger grades each leg from these — never re-derive them.
    ou_ml: Dict[str, float] = field(default_factory=dict)
    ou_poisson: Dict[str, float] = field(default_factory=dict)
    ou_blend_weight: Dict[str, float] = field(default_factory=dict)


def _positive(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def predict_goals(
    home_team: str,
    away_team: str,
    date: str,
    home_xg: Optional[float] = None,
    away_xg: Optional[float] = None,
    ml_over: Optional[Dict[float, float]] = None,
    blend_weights: Optional[Dict[str, float]] = None,
) -> GoalPrediction:
    """The goal row of one match.

    ``ml_over`` is {line: P(over)} from the promoted O/U classifiers (empty or
    None when none is promoted); ``home_xg`` / ``away_xg`` are the xG models'
    numbers for the two sides.
    """
    gp = GoalPrediction(match=f"{home_team} vs {away_team}", home_team=home_team, away_team=away_team, date=date)
    hx, ax = _positive(home_xg), _positive(away_xg)
    xg_total = hx + ax if hx is not None and ax is not None else None
    weights = blend_weights or {}

    for line, ml_p in sorted((ml_over or {}).items()):
        if line not in LADDER_LINES or ml_p is None:
            continue
        key = str(float(line))
        w_ml = weights.get(key, DEFAULT_ML_BLEND_WEIGHT)
        served = float(ml_p)
        if xg_total is not None:
            poisson_p = calculate_over_probability(line, xg_total)
            gp.ou_poisson[key] = round(float(poisson_p), 4)
            served = w_ml * float(ml_p) + (1 - w_ml) * float(poisson_p)
        else:
            w_ml = 1.0  # no second leg to weigh the classifier against
        setattr(gp, _attr(line), round(served, 3))
        gp.ou_ml[key] = round(float(ml_p), 4)
        gp.ou_blend_weight[key] = w_ml

    # Two classifiers, one match: Over 1.5 below Over 2.5 is no distribution of
    # goals (1 of 1,520 walk-forward matches). Neither number is changed: say so.
    if gp.over_1_5 is not None and gp.over_2_5 is not None and gp.over_1_5 < gp.over_2_5:
        log.warning(
            "%s: Over 1.5 (%.3f) is below Over 2.5 (%.3f): the two O/U models contradict each other",
            gp.match,
            gp.over_1_5,
            gp.over_2_5,
        )

    # The total, and the lines no classifier covers, from the modelled line.
    mean = None
    for line in TOTAL_FROM_LINES:
        if str(float(line)) in gp.ou_ml:
            mean = poisson_mean_for(getattr(gp, _attr(line)), line)
            gp.total_from_line = str(float(line))
            break

    if mean is None:
        # No promoted O/U model: no total and no ladder. The xG models' own
        # numbers are the two sides' expected goals, nothing more.
        gp.expected_home_goals = round(hx, 2) if hx is not None else None
        gp.expected_away_goals = round(ax, 2) if ax is not None else None
        return gp

    for line in LADDER_LINES:
        if getattr(gp, _attr(line)) is None:
            setattr(gp, _attr(line), round(float(calculate_over_probability(line, mean)), 3))
    # One ladder: a line the Poisson fills never crosses the modelled line next to it.
    for lower, upper in zip(LADDER_LINES, LADDER_LINES[1:]):
        lo_key, up_key = str(float(lower)), str(float(upper))
        if lo_key not in gp.ou_ml and up_key in gp.ou_ml:
            setattr(gp, _attr(lower), max(getattr(gp, _attr(lower)), getattr(gp, _attr(upper))))
        if up_key not in gp.ou_ml and lo_key in gp.ou_ml:
            setattr(gp, _attr(upper), min(getattr(gp, _attr(upper)), getattr(gp, _attr(lower))))

    gp.expected_total_goals = round(mean, 2)
    if xg_total:
        gp.expected_home_goals = round(mean * hx / xg_total, 2)  # type: ignore[operator]
        gp.expected_away_goals = round(mean * ax / xg_total, 2)  # type: ignore[operator]
    return gp


def generate_over_under_predictions(
    ml_ou_probs: Optional[Dict[str, Dict[float, float]]] = None,
) -> List[GoalPrediction]:
    """A goal row for every match in predictions.json.

    ``ml_ou_probs`` is {match: {line: P(over)}} from the O/U classifiers
    (``ml_probs_from_predictions``). A match with no entry gets a row with no
    ladder.
    """
    predictions = load_predictions()
    if not predictions:
        log.error("No match predictions available")
        return []
    blend_weights = load_blend_weights()
    ml_ou_probs = ml_ou_probs or {}

    rows: List[GoalPrediction] = []
    for pred in predictions:
        match_key = pred.get("match") or ""
        if " vs " not in match_key:
            continue
        home_team, away_team = match_key.split(" vs ", 1)
        rows.append(
            predict_goals(
                home_team=home_team,
                away_team=away_team,
                date=pred.get("date", ""),
                home_xg=pred.get("home_xg"),
                away_xg=pred.get("away_xg"),
                ml_over=ml_ou_probs.get(match_key),
                blend_weights=blend_weights,
            )
        )
    modelled = sum(1 for r in rows if r.total_from_line)
    log.info("Goal rows: %d matches, %d with an O/U model behind the ladder", len(rows), modelled)
    if rows and not modelled:
        log.warning("No match has a promoted O/U model: goal_predictions.json carries no ladder")
    return rows


def ml_probs_from_predictions(rows) -> Dict[str, Dict[float, float]]:
    """{match: {line: P(over)}} from prediction rows' ``component_predictions.
    over_under_ml`` — the ML leg the ladder is built on. One implementation shared by
    pipeline Step 19 and the post-retrain refresh, so the two cannot drift."""
    out: Dict[str, Dict[float, float]] = {}
    for p in rows or []:
        ou_ml = (p.get("component_predictions") or {}).get("over_under_ml") or {}
        if ou_ml and p.get("match"):
            out[p["match"]] = {float(k): float(v) for k, v in ou_ml.items()}
    return out


def refresh_from_predictions(predictions_path: Optional[Path] = None) -> int:
    """Regenerate goal_predictions.json from the current predictions.json.

    Pipeline Step 19 without the pipeline: the engine's prediction refresh
    rewrites predictions.json (which carries the O/U classifier's probabilities)
    but NOT goal_predictions.json — the file scan_ou_market prices — so a newly
    promoted O/U model would otherwise serve only after the next pipeline run.
    Returns the number of goal predictions written.
    """
    path = predictions_path or DATA_DIR / "upcoming" / "predictions.json"
    payload = json.loads(Path(path).read_text())
    rows = payload.get("predictions", []) if isinstance(payload, dict) else payload
    ml_ou_probs = ml_probs_from_predictions(rows)
    preds = generate_over_under_predictions(ml_ou_probs=ml_ou_probs)
    if preds:
        save_over_under_predictions(preds)
    log.info("goal_predictions refreshed: %d matches, %d with an ML O/U leg", len(preds), len(ml_ou_probs))
    return len(preds)


def save_over_under_predictions(predictions: List[GoalPrediction]) -> Path:
    """Write goal_predictions.json."""
    payload = {
        "generated_at": now_utc().isoformat(),
        "model": "ou_models_poisson_ladder",
        "predictions": [
            {
                "match": p.match,
                "date": p.date,
                # Row-level league: the betting gate drops a row whose league is
                # not the run's, whatever file it came from (per-file gating
                # let EPL rows ride as Serie A twice, 2026-08-27 / 08-31).
                "league": infer_league(p.home_team, p.away_team),
                "expected_home_goals": p.expected_home_goals,
                "expected_away_goals": p.expected_away_goals,
                "expected_total_goals": p.expected_total_goals,
                "over_0_5": p.over_0_5,
                "over_1_5": p.over_1_5,
                "over_2_5": p.over_2_5,
                "over_3_5": p.over_3_5,
                "over_4_5": p.over_4_5,
                "total_from_line": p.total_from_line,
                "ou_ml": p.ou_ml,
                "ou_poisson": p.ou_poisson,
                "ou_blend_weight": p.ou_blend_weight,
            }
            for p in predictions
        ],
    }
    pred_path = DATA_DIR / "upcoming" / "goal_predictions.json"
    if not predictions:
        log.warning("%s written with 0 rows: every consumer is gated off until the next run", pred_path.name)
    atomic_write_json(pred_path, payload)
    log.info("Saved goal predictions to %s", pred_path)
    return pred_path


def main() -> None:
    """Rebuild goal_predictions.json from predictions.json and print the ladder."""
    n = refresh_from_predictions()
    if not n:
        return
    rows = json.loads((DATA_DIR / "upcoming" / "goal_predictions.json").read_text())["predictions"]
    fmt = lambda v, spec: "   -" if v is None else format(v, spec)  # noqa: E731
    print(
        f"\n  {'Match':<30} {'home':>5} {'away':>5} {'total':>6} {'O0.5':>6} {'O1.5':>6} {'O2.5':>6} {'O3.5':>6} {'O4.5':>6}  from"
    )
    print("  " + "-" * 92)
    for r in sorted(rows, key=lambda r: (r["date"], r["match"])):
        print(
            f"  {r['match']:<30} {fmt(r['expected_home_goals'], '5.2f')} {fmt(r['expected_away_goals'], '5.2f')} "
            f"{fmt(r['expected_total_goals'], '6.2f')} "
            + " ".join(fmt(r[_attr(line)], "6.1%") for line in LADDER_LINES)
            + f"  {r['total_from_line'] or 'no model'}"
        )


if __name__ == "__main__":
    main()
