"""System (/system): the one payload of the redesigned page.

The page is "is anything broken?". It reads the one status verdict the top
bar's dot reads (``/api/status``), never a verdict of its own, and composes the
readers that already exist for the rest: the launchd jobs and the match clock
(``/api/scheduler/status``), the Odds API plan (``/api/credits``) and the live
loop's controls (``/api/live``) and the risk gate's own verdict (``/api/system``).
Nothing here judges anything.

What this module adds is time. The scheduler payload writes its stamps as
naive strings in the server's own zone ("2026-12-07 09:00", "12:30"): the
page shows Italy time, and an iPhone on another zone would read them as its
own. Every stamp is handed on as an instant (UTC ISO) beside the string it
came from, and each kickoff carries the instants of its three stages, from the
scheduler's own stage table (``match_clock_stages``), never typed here.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Any

from flask import Blueprint, current_app, jsonify

bp = Blueprint("system_page", __name__)

# the match clock's stages, by the names the scheduler gives them
STAGES = {"lineup_fetch": "lineups", "prediction_update": "bets", "settlement_check": "settle"}
_OFFSET = re.compile(r"^T([+-])(\d+)$")


def local_stamp_to_utc(stamp: str | None, zone: tzinfo | None = None) -> str | None:
    """'2026-12-07 09:00' in the server's zone (or ``zone``) as a UTC ISO
    instant; None for an empty or unreadable stamp (never a guess)."""
    if not stamp:
        return None
    try:
        naive = datetime.strptime(str(stamp).strip()[:16], "%Y-%m-%d %H:%M")
    except ValueError:
        return None
    aware = naive.replace(tzinfo=zone) if zone is not None else naive.astimezone()
    return aware.astimezone(UTC).isoformat()


def stage_minutes(label: str | None) -> int | None:
    """'T-55' -> -55, 'T+120' -> 120: minutes from kickoff. None when unreadable."""
    m = _OFFSET.match(str(label or "").strip())
    if not m:
        return None
    n = int(m.group(2))
    return -n if m.group(1) == "-" else n


def _parse_utc(iso: str | None) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


def with_instants(sched: dict, zone: tzinfo | None = None) -> dict:
    """The scheduler payload with every stamp also as an instant.

    jobs: ``last_run_utc``; automations: ``last_utc``; each match window:
    ``stages_utc`` {lineups, bets, settle} from its ``kickoff_utc`` and the
    scheduler's stage labels. A stage whose label cannot be read is left out,
    not placed at kickoff."""
    out = dict(sched)
    out["launchd_jobs"] = [
        {**j, "last_run_utc": local_stamp_to_utc(j.get("last_run"), zone)} for j in sched.get("launchd_jobs") or []
    ]
    out["automations"] = [
        {**a, "last_utc": local_stamp_to_utc(a.get("last"), zone)} for a in sched.get("automations") or []
    ]
    offsets = {
        STAGES[name]: m
        for name, label in (sched.get("match_clock_stages") or {}).items()
        if name in STAGES and (m := stage_minutes(label)) is not None
    }
    windows = []
    for w in sched.get("match_windows") or []:
        ko = _parse_utc(w.get("kickoff_utc"))
        stages = {} if ko is None else {k: (ko + timedelta(minutes=m)).isoformat() for k, m in offsets.items()}
        windows.append({**w, "stages_utc": stages})
    out["match_windows"] = windows
    out["stage_offsets"] = offsets
    return out


def _call(endpoint: str) -> tuple[dict | None, str]:
    """Another route's own answer, as (payload, problem). A part that fails is
    named on the page, never shown as empty."""
    view = current_app.view_functions.get(endpoint)
    if view is None:
        return None, f"{endpoint} is not served"
    try:
        resp = view()
    except Exception as e:  # noqa: BLE001 - the page names the part that could not be read
        return None, f"{endpoint} failed ({type(e).__name__}: {e})"
    code = 200
    if isinstance(resp, tuple):
        resp, code = resp[0], resp[1]
    payload = resp.get_json(silent=True) if hasattr(resp, "get_json") else None
    if code >= 400 or not isinstance(payload, dict):
        why = (payload or {}).get("error") if isinstance(payload, dict) else None
        return None, f"{endpoint} answered {code}" + (f": {why}" if why else "")
    return payload, ""


LIVE_KEYS = (
    "auto_poll_active",
    "auto_poll_interval",
    "auto_poll_next_at",
    "live_fast_interval",
    "live_fast_at",
    "live_loop_alive",
    "live_loop_heartbeat_age_s",
    "live_loop_pid",
    "live_prices",
    "live_prices_note",
    "live_goal_pings",
    "inplay_pings",
    "inplay_backtest",
    "has_live",
)


def live_controls(live: dict) -> dict:
    """The loop's state and its settings; the day's matches are the Match page's."""
    out = {k: live.get(k) for k in LIVE_KEYS if k in live}
    out["tracked"] = len(live.get("matches") or {})
    return out


def last_run() -> dict:
    try:
        from scripts.pipeline.pipeline_state import load_state

        st = load_state()
    except Exception as e:  # noqa: BLE001 - said on the page
        return {"at": None, "status": None, "problem": f"pipeline_state.json could not be read ({type(e).__name__})"}
    return {"at": st.get("last_run") or None, "status": st.get("last_run_status") or None, "problem": ""}


@bp.route("/api/system/overview")
def api_system_overview():
    """Everything the System page shows above its folds, in one request."""
    status, status_problem = _call("api_status")
    sched, sched_problem = _call("api_scheduler_status")
    credits, credits_problem = _call("api_credits")
    live, live_problem = _call("api_live")
    system, system_problem = _call("api_system")
    problems = {
        k: v
        for k, v in (
            ("status", status_problem),
            ("clock", sched_problem),
            ("credits", credits_problem),
            ("live", live_problem),
        )
        if v
    }
    return jsonify(
        {
            "generated_at": datetime.now(UTC).isoformat(),
            "tz": "Europe/Rome",
            "status": (status or {}).get("status"),
            "next_kickoff": (status or {}).get("next_kickoff"),
            "clock": with_instants(sched) if sched else None,
            "credits": credits,
            "live": live_controls(live) if live else None,
            # the risk gate's own verdict: not part of the health report, so the dot
            # does not carry it; the page says it beside the report, never as "ok"
            "risk_gate": (system or {}).get("risk_gate"),
            "risk_gate_problem": (system or {}).get("risk_gate_problem") or system_problem,
            "last_run": last_run(),
            "problems": problems,
        }
    )
