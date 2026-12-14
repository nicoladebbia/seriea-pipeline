"""Weekly data refresh (launchd ``weekly-data-refresh``, Monday 05:00).

A second, independent pass over every table the feature frame is built from,
plus the one table nothing else writes:

  1. espn_record     fetch what ESPN published and parse it: the call the daily
                     ingest makes (``build_espn_record.refresh``)
  2. football_data   the season's results-and-prices file from
                     football-data.co.uk, asked for whatever its age
  3. weather         measured weather for every played match that has none.
                     This job is its only writer: the daily pipeline fetches
                     forecasts for fixtures, the archive is ~5 days behind
  4. id_mapping      every match of the record is in match_id_mapping.parquet
                     (a check; step 1 wrote the file)
  5. player_floors   the player model scored walk-forward and fitted again on
                     the record as it now stands (``player_predictions.train``):
                     the fit the player props are priced with, and the two gate
                     files a player row's tier is read from. Nothing else
                     writes them
  6. lineup_gate     the line-up predictor scored again, walk-forward
                     (``lineup_predictor.validate``): the gate file that decides
                     whether a start probability is written. Nothing else
                     writes it
  7. who_makes_more  "who makes more corners / fouls / shots on target" scored
                     again, walk-forward (``comparative_markets.validate``): the
                     gate file the projections page reads before it shows one
                     of those rows. Nothing else writes it
  8. goal_timing     the goal-timing simulator's files taken again
                     (``goal_process.retake``): the profile and the red-card
                     multipliers on every season of the record, the rare-event
                     table, and the gate on the row a page is served. The
                     matchweek retrain takes the gate after a release; nothing
                     else writes the other three
  9. count_totals    corners and cards over / under scored again, walk-forward
                     (``count_totals.validate``): the gate file the match page
                     reads before it shows one of those lines. Nothing else
                     writes it

No Odds API call. Each step is independent: one failing does not stop the
others, and the exit code is 1 when any of them failed.

**Every step here can succeed from this machine**, and that is the rule for
adding one. Until 2026-12-05 this job ran the pre-rebuild schedule: FBref
downloads and five FBref parsers, a Sofascore scrape, a shot-level rebuild
from the Sofascore cache, Understat, the worldfootball referee scrape and a
Sofascore-to-FBref fill. All five sources refuse this machine, so the job
could only exit 1; and the day Sofascore answered, its scrape would have
written Sofascore-shaped rows into tables that are ESPN's since the rebuild
(``data/external/sofascore/*.parquet`` keep the old paths, every row is
``source="espn"``). A step that cannot succeed decides nothing about the
exit code except that it is always 1.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT))

from config.settings import DATA_DIR  # noqa: E402  (needs sys.path above)
from scripts.utils.match_timing import now_local  # noqa: E402

log = logging.getLogger(__name__)

LOG_PATH = PROJECT / "logs" / "weekly-data-refresh.log"


@dataclass(frozen=True)
class StepResult:
    ok: bool
    detail: str


def step_espn_record() -> StepResult:
    """The match record: scoreboards, new summaries, every table, the id mapping."""
    from scripts.data.build_espn_record import refresh

    out = refresh()
    record = out.get("record") or {}
    if out.get("fetch_error"):
        return StepResult(False, f"ESPN could not be read: {out['fetch_error']}")
    if not record.get("seasons"):
        return StepResult(False, "no ESPN archive on disk")
    unknown = (record.get("matches_parquet") or {}).get("unknown_teams")
    if unknown:
        return StepResult(False, f"club name(s) not in config/team_names.py: {', '.join(unknown)}")
    return StepResult(True, f"{record.get('finished', 0)} matches on record, {out.get('new_matches', 0)} new")


def step_football_data() -> StepResult:
    """The season in play's football-data.co.uk file, asked for now."""
    from scraper.odds import refresh_season_file

    report = refresh_season_file(max_age_hours=0)
    if report["status"] not in ("updated", "unchanged"):
        return StepResult(False, f"{report['status']}: {report.get('error') or 'no file'}")
    return StepResult(True, f"{report['status']}, {report['rows_after']} matches with prices")


def step_weather() -> StepResult:
    """Measured weather for played matches that have none yet."""
    import pandas as pd

    from scraper import weather as wx

    matches = pd.read_parquet(DATA_DIR / "parsed" / "matches.parquet")
    played = matches[matches["home_score"].notna()]
    wx.fetch_weather_for_matches(played)
    stats = dict(wx.LAST_RUN_STATS)
    detail = (
        f"{stats.get('written', 0)} written, {stats.get('deferred_archive_lag', 0)} waiting on the archive "
        f"(~{wx.ARCHIVE_LAG_DAYS} days behind)"
    )
    failed = stats.get("fetch_failed", 0)
    no_city = stats.get("unresolved_city", 0)
    if failed or no_city:
        problems = [f"{failed} request(s) failed"] if failed else []
        problems += [f"{no_city} match(es) at a ground with no coordinates"] if no_city else []
        return StepResult(False, f"{'; '.join(problems)} ({detail})")
    return StepResult(True, detail)


def step_id_mapping() -> StepResult:
    """Every match of the record reaches the features (see health_check._mapping_coverage)."""
    from scripts.pipeline.health_check import _mapping_coverage

    found = _mapping_coverage(
        DATA_DIR / "parsed" / "match_id_mapping.parquet", DATA_DIR / "external" / "espn" / "matches.parquet"
    )
    if found["status"] != "OK":
        return StepResult(False, "; ".join(found.get("issues") or []) or found.get("error") or found["status"])
    return StepResult(True, f"{found.get('with_event_id', 0)} matches joined to the record")


def step_player_floors() -> StepResult:
    """The player model: scored walk-forward (every market per role, and the
    per-half split), fitted on every row and written with the gate that names it."""
    from scripts.betting import player_predictions as floors

    try:
        trained = floors.train()
    except floors.PlayerModelUnfit as e:
        return StepResult(False, f"the fit was not a model; the one on disk stays in use: {e}")
    full, halves = trained["backtest"], trained["halves"]
    if not full["markets"].get(floors.STARTER):
        return StepResult(False, "no season of the record had enough starters to score a market")
    passed = {role: sorted(k for k, g in by.items() if g["passed"]) for role, by in full["gate"].items()}
    halves_passed = sorted(k for k, g in halves["gate"].items() if g["passed"])
    return StepResult(
        True,
        f"seasons {full['test_seasons'][0]} to {full['test_seasons'][-1]}: "
        f"{len(passed[floors.STARTER])}/{len(full['gate'][floors.STARTER])} markets pass for a starter, "
        f"{len(passed.get(floors.SUB, []))}/{len(full['gate'].get(floors.SUB, {}))} for a substitute, "
        f"{len(halves_passed)}/{len(halves['gate'])} per half; fitted through {trained['model']['trained_through']}",
    )


def step_lineup_gate() -> StepResult:
    """Walk-forward score of the line-up predictor at both horizons. The gate
    it writes decides whether a start probability goes into the line-up file;
    a gate that fails is a measurement, not a failed step."""
    from scripts.prediction import lineup_predictor

    result = lineup_predictor.validate()
    said = []
    for horizon, gate in result["gate"].items():
        block = result["horizons"].get(horizon, {})
        if not block.get("n"):
            continue
        said.append(
            f"horizon {horizon}: {block['eleven_right']} of 11 right against {block['last_eleven_right']} for the "
            f"last eleven, skill {gate['skill']}, z {gate['z']}, {'passed' if gate['passed'] else 'NOT passed'}"
        )
    if not said:
        return StepResult(False, "no season of the record could be scored")
    press = result.get("press") or {}
    if press.get("club_matches"):
        # the model that reads the press is served only at the distances from the kickoff that ship by themselves
        by_lead = press.get("by_lead")
        leads = [name for name, band in (by_lead if isinstance(by_lead, dict) else {}).items() if band.get("ships")]
        used = f"in use at {', '.join(leads)} before a kickoff" if leads else "in use at no distance from the kickoff"
        said.append(
            f"with the press: {press['eleven_right']} of 11 right against {press['record_model_eleven_right']} for "
            f"the record's model on {press['club_matches']} club-matches, z {press.get('z_vs_record_model')}, "
            f"{used if press.get('ships') else 'NOT in use'}"
        )
    return StepResult(True, "; ".join(said))


def step_who_makes_more() -> StepResult:
    """Walk-forward score of the who-makes-more rows. A stat that does not pass
    is a measurement (its row is not shown), not a failed step."""
    from scripts.prediction import comparative_markets

    result = comparative_markets.validate()
    scored = {stat: gate for stat, gate in result["gate"].items() if gate.get("n")}
    if not scored:
        return StepResult(False, "no match of the record could be scored")
    return StepResult(
        True,
        "; ".join(
            f"{stat}: skill {gate['skill']}, z {gate['z']} on {gate['n']} matches, "
            f"{'shown' if gate['passed'] else 'NOT shown'}"
            for stat, gate in scored.items()
        ),
    )


def step_count_totals() -> StepResult:
    """Walk-forward score of the corners / cards over-under lines. A line that
    does not pass is a measurement (not shown), not a failed step."""
    from scripts.prediction import count_totals

    result = count_totals.validate()
    scored = {mid: gate for mid, gate in result["gate"].items() if gate.get("n")}
    if not scored:
        return StepResult(False, "no match of the record could be scored")
    shown = [mid for mid, gate in scored.items() if gate["passed"]]
    return StepResult(True, f"{len(shown)} of {len(scored)} lines shown: {', '.join(shown) or 'none'}")


def step_goal_timing() -> StepResult:
    """The simulator's profile, red-card multipliers, rare-event table and
    gate. A market that does not pass is a measurement; a gate that could not
    be taken at all (a model in use with no out-of-fold file) is a failed step:
    every simulator row is then shown unmeasured."""
    from scripts.models import goal_process

    out = goal_process.retake()
    gate = out["gate"]
    if gate.get("unmeasured"):
        return StepResult(False, f"the gate could not be taken: {gate['unmeasured']}")
    passed = sum(1 for verdict in gate["gate"].values() if verdict.get("passed"))
    return StepResult(
        True,
        f"profile on {out['profile_matches']} matches, red cards on {out['red_card_matches']}, "
        f"{out['rare_events']} rare-event rates; {passed} of {len(gate['gate'])} markets pass "
        f"on {gate['n_matches']} matches",
    )


#: In order. A new step must be one that can succeed from this machine (module docstring).
STEPS: tuple[tuple[str, Callable[[], StepResult]], ...] = (
    ("espn_record", step_espn_record),
    ("football_data", step_football_data),
    ("weather", step_weather),
    ("id_mapping", step_id_mapping),
    ("player_floors", step_player_floors),
    ("lineup_gate", step_lineup_gate),
    ("who_makes_more", step_who_makes_more),
    ("goal_timing", step_goal_timing),
    ("count_totals", step_count_totals),
)


def run_steps() -> dict[str, StepResult]:
    """Run every step; a step that raises has failed and the next one still runs."""
    results: dict[str, StepResult] = {}
    for name, step in STEPS:
        log.info("=== %s ===", name)
        try:
            results[name] = step()
        except Exception as exc:  # noqa: BLE001 - one source failing must not stop the others
            results[name] = StepResult(False, f"{type(exc).__name__}: {exc}")
        log.log(
            logging.INFO if results[name].ok else logging.ERROR,
            "  %s %s",
            "OK" if results[name].ok else "FAILED",
            results[name].detail,
        )
    return results


def main() -> int:
    started = time.time()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(LOG_PATH, mode="a"), logging.StreamHandler()],
    )
    log.info("WEEKLY DATA REFRESH — %s", now_local().strftime("%Y-%m-%d %H:%M:%S"))

    results = run_steps()
    failed = [name for name, result in results.items() if not result.ok]
    n_ok = len(results) - len(failed)
    log.info("%d/%d steps OK", n_ok, len(results))

    try:
        from scripts.pipeline.notify import notify_scheduler_run

        details = {"Steps OK": f"{n_ok}/{len(results)}"}
        for name in failed:
            details[name] = results[name].detail
        notify_scheduler_run(
            name="weekly-data-refresh",
            status="success" if not failed else ("warn" if n_ok else "fail"),
            duration_sec=time.time() - started,
            details=details,
            error=None if not failed else f"{len(failed)} step(s) failed: {', '.join(failed)}",
        )
    except Exception as exc:  # noqa: BLE001 - the card is not the job
        log.debug("Notify failed: %s", exc)

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
