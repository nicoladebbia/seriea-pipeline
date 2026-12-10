#!/usr/bin/env python3
"""Retrain-gate tests — specifically the season rollover.

The gate is ``needs_retrain = completed_matchweeks > last_retrained_matchweek``.
``completed_matchweeks`` is season-scoped (it restarts at 1 every August, derived
from ``latest_season_with_results``), but the persisted counter was not: it kept
climbing across seasons and stood at 67 on 2026-05-25. ``1 > 67`` is false, and a
Serie A season only ever reaches 38 — so the job went silently dead for the whole
of 2026-27, exiting 0 and logging "already retrained".

These tests exercise the ROLLOVER, not the steady state. A suite that only ever
compares two in-season numbers stays green against the exact bug it should pin.

Run with: python3 -m pytest tests/test_weekly_retrain.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pipeline.weekly_retrain import _last_retrained_for_season  # noqa: E402


def test_rollover_into_new_season_does_not_inherit_the_old_counter():
    """The bug: May's MW67 suppressed every matchweek of the next season."""
    state = {"last_retrained_matchweek": 67, "last_retrained_season": "2025-2026"}
    assert _last_retrained_for_season(state, "2026-2027") == 0
    # ...and therefore the gate opens on matchweek 1.
    assert 1 > _last_retrained_for_season(state, "2026-2027")


def test_legacy_state_without_a_season_is_treated_as_a_previous_season():
    """State written before the field existed must not suppress the new season."""
    state = {"last_retrained_matchweek": 67, "last_retrained_at": "2026-05-25T22:33:30Z"}
    assert _last_retrained_for_season(state, "2026-2027") == 0


def test_within_the_same_season_the_counter_still_suppresses_a_repeat():
    """The gate must keep doing its real job: no retraining twice on one MW."""
    state = {"last_retrained_matchweek": 5, "last_retrained_season": "2026-2027"}
    assert _last_retrained_for_season(state, "2026-2027") == 5
    assert not (5 > _last_retrained_for_season(state, "2026-2027"))


def test_within_the_same_season_a_new_matchweek_opens_the_gate():
    state = {"last_retrained_matchweek": 5, "last_retrained_season": "2026-2027"}
    assert 6 > _last_retrained_for_season(state, "2026-2027")


def test_empty_state_retrains():
    assert _last_retrained_for_season({}, "2026-2027") == 0


# --- what the retrain is, and when a matchweek counts as retrained ----------
#
# Until 2026-12-05 the job first trained a three-model blend nothing has loaded
# since the served 1X2 became the gated model alone (an Optuna search of hours
# whenever no tuned parameters were on file: always, since the rebuild), and
# stamped the matchweek as retrained only when that blend was "promoted". The
# retrain is the three served models, each through its own gate; the matchweek
# is retrained when every trainer reached a verdict.


def _fake_status(mw=3, season="2026-2027"):
    return {
        "season": season,
        "completed_matchweeks": mw,
        "current_matchweek": mw,
        "total_matches": mw * 10,
        "matches_in_progress": 0,
        "last_match_date": "2026-09-01",
        "days_since_last_match": 1,
        "last_retrained_matchweek": 0,
        "needs_retrain": True,
    }


_FOLLOWED = {"upcoming_features_built": {"serie_a": 13}, "predictions": 13, "goal_predictions": 13}


_REPLAYED = {"status": "OK", "detail": "10 match(es) built again as fixtures", "differs": {}}


_GATE_TAKEN = {"unmeasured": None, "n_matches": 1520,
               "gate": {"home_win": {"passed": True}, "goal_0_15": {"passed": False}}}


def _run_auto(monkeypatch, *, dry_run=False, models=None, rebuild_ok=True, served=None, replay=None, gate=None):
    """auto_retrain with every side effect stubbed. Returns (result, call log, saved state).

    ``models``: per trainer, the dict it returns (default: a held candidate).
    ``served``: what the shared prediction follow answers (default: it made them again).
    ``replay``: what the replay of the last played day answers (default: nothing differs).
    ``gate``: what the goal-timing backtest answers, or an exception it raises (default: taken).
    """
    from scripts.pipeline import notify as notify_mod
    from scripts.pipeline import weekly_retrain as wr

    held = {"promoted": False, "held": True, "reason": "level with the model on file"}
    models = {"no_odds": held, "xg": held, "over_under": held} | (models or {})
    calls, saved, cards = [], {}, []
    monkeypatch.setattr(wr, "get_matchweek_status", lambda *a, **k: _fake_status())
    monkeypatch.setattr(wr, "_load_retrain_state", lambda: {})
    monkeypatch.setattr(wr, "_save_retrain_state", lambda st: saved.update(st))
    monkeypatch.setattr(wr, "_append_metrics_history", lambda entry: None)
    monkeypatch.setattr(wr, "_notify", lambda *a, **k: None)
    monkeypatch.setattr(wr, "rebuild_features", lambda: (calls.append(("rebuild", None)), rebuild_ok)[1])
    monkeypatch.setattr(wr, "_archive_current_models", lambda *a, **k: calls.append(("archive", None)))
    monkeypatch.setattr(wr, "_replay_the_frame", lambda: (calls.append(("replay", None)), dict(replay or _REPLAYED))[1])
    # auto_retrain imports these inside its body: a stub of wr._notify does not
    # cover them (eleven real matchweek cards per suite run, 2026-09-06).
    week_cards = []
    monkeypatch.setattr(notify_mod, "notify_matchweek_summary", lambda **k: week_cards.append(k) or {})
    monkeypatch.setattr(notify_mod, "notify_retrain", lambda **k: cards.append(k) or {})

    def trainer(name):
        def run(dry_run=False):
            calls.append((name, dry_run))
            return dict(models[name], model=name)
        return run

    monkeypatch.setattr(wr, "retrain_no_odds", trainer("no_odds"))
    monkeypatch.setattr(wr, "retrain_xg_models", trainer("xg"))
    monkeypatch.setattr(wr, "_retrain_ou_classifiers", trainer("over_under"))
    monkeypatch.setattr(wr, "_predictions_follow", lambda: (calls.append(("follow", None)), dict(served or _FOLLOWED))[1])

    def take_gate():
        calls.append(("goal_timing_gate", None))
        if isinstance(gate, Exception):
            raise gate
        return dict(gate or _GATE_TAKEN)

    monkeypatch.setattr(wr, "_take_goal_timing_gate", take_gate)
    result = wr.auto_retrain(dry_run=dry_run)
    result["_cards"], result["_week_cards"] = cards, week_cards
    return result, calls, saved


_RELEASED = {"promoted": True, "reason": "passed the release gate"}
_CRASHED = {"promoted": False, "error": "KeyError: 'match_id'"}


def test_the_retrain_is_the_frame_then_a_copy_then_the_three_served_models(monkeypatch):
    _, calls, _ = _run_auto(monkeypatch)
    assert calls == [("rebuild", None), ("replay", None), ("archive", None),
                     ("no_odds", False), ("xg", False), ("over_under", False)]


def test_the_frame_just_rebuilt_is_replayed_before_any_trainer_selects_a_column(monkeypatch):
    """The trainers leave out what the replay names (unserved_columns reads its
    file), so it is taken on the frame they fit, not on whichever the health
    monitor last saw. What it left out is on the retrain's record."""
    named = {"status": "WARNING", "detail": "2 of 866 columns are built differently",
             "differs": {"home_ppg_pace": 5, "away_ppg_pace": 5}}
    result, calls, _ = _run_auto(monkeypatch, replay=named, dry_run=True)
    names = [c[0] for c in calls]
    assert names.index("rebuild") < names.index("replay") < names.index("no_odds")
    assert result["served_replay"]["left_out"] == ["away_ppg_pace", "home_ppg_pace"]
    assert result["served_replay"]["status"] == "WARNING"


def test_a_replay_that_cannot_run_is_said_and_leaves_a_gap(monkeypatch, caplog):
    from scripts.pipeline import health_check as hc
    from scripts.pipeline import weekly_retrain as wr

    def broken():
        raise RuntimeError("frame unreadable")

    monkeypatch.setattr(hc, "check_served_replay", broken)
    with caplog.at_level("ERROR"):
        replay = wr._replay_the_frame()
    assert replay["status"] == "WARNING" and "RuntimeError: frame unreadable" in replay["detail"]
    assert replay["differs"] == {} and "served replay could not run" in caplog.text
    assert replay["gap"] == "no replay on file"      # nothing on file says what a fixture is served differently

    # a replay that ran and said OK without measuring (no played day, a frame
    # its own build could not sign) leaves the same gap: the status is not the answer
    monkeypatch.setattr(hc, "check_served_replay", lambda: {"status": "OK", "detail": "no played match", "differs": {}})
    assert wr._replay_the_frame()["gap"] == "no replay on file"


def test_with_no_replay_of_the_rebuilt_frame_nothing_is_retrained(monkeypatch):
    """It was logged and the trainers went on, "their own gates still stand".
    A gate scores a model on the training frame: it cannot see a column a
    fixture is served differently. With no replay of the frame on file,
    `replay_named_columns` is [] and every trainer selects from the whole
    frame, the columns last week's replay named included."""
    gap = {"status": "OK", "detail": "the frame on file was built by code nobody signed", "differs": {},
           "gap": "the replay on file is of another frame than the one on file"}
    result, calls, saved = _run_auto(monkeypatch, replay=gap)
    assert [c[0] for c in calls] == ["rebuild", "replay"]            # no copy, no trainer, no follow
    assert "no replay of the rebuilt frame" in result["error"] and not result.get("completed")
    assert result["served_replay"]["gap"] == gap["gap"]
    assert saved == {}                                              # the matchweek is still owed its retrain


def test_the_summary_line_is_each_models_own_verdict(monkeypatch, caplog):
    """It counted model groups: "3 released, 0 failed" on the morning the
    O/U 1.5 candidate was held (one of the group's two lines was promoted)."""
    from scripts.pipeline import weekly_retrain as wr

    monkeypatch.setattr(wr, "retrain_no_odds", lambda dry_run=False: {"promoted": True})
    monkeypatch.setattr(wr, "retrain_xg_models", lambda dry_run=False: {"promoted": False, "held": True})
    monkeypatch.setattr(wr, "_retrain_ou_classifiers",
                        lambda dry_run=False: {"promoted": True, "lines": {"1.5": "held", "2.5": "promoted"}})
    with caplog.at_level("INFO"):
        wr.retrain_models()
    assert "Served models: 1X2 released; xG held; O/U 1.5 held, 2.5 promoted" in caplog.text


def test_no_unserved_blend_is_trained_on_the_scheduled_path():
    """Guard in the source: the three-model blend's trainers, its Optuna "full"
    mode and the second, ungated retrain command are gone."""
    from scripts.pipeline import weekly_retrain as wr

    for gone in ("quick_retrain", "full_retrain", "forced_retrain", "_load_tuned_params", "_is_last_week_of_month"):
        assert not hasattr(wr, gone), gone
    source = (PROJECT_ROOT / "scripts" / "pipeline" / "weekly_retrain.py").read_text()
    code = source.split('"""', 2)[2]
    assert "ml.training" not in code and "ml.ensemble" not in code and "train_optimized" not in code
    scheduler = (PROJECT_ROOT / "scripts" / "pipeline" / "scheduler.py").read_text()
    assert "run_model_retrain" not in scheduler and "train_unified" not in scheduler


def test_a_matchweek_whose_candidates_were_all_held_is_retrained(monkeypatch):
    """A held candidate is the gate working. The old rule stamped only when the
    unserved blend was promoted: a week of held candidates left the gate open
    and the job exited 1."""
    result, _, saved = _run_auto(monkeypatch)
    assert result["completed"] is True and result["promoted"] is False
    assert saved.get("last_retrained_matchweek") == 3
    assert saved.get("last_retrained_season") == "2026-2027"
    assert "1X2 held" in saved["last_verdict"]


def test_a_released_model_stamps_the_matchweek_too(monkeypatch):
    result, _, saved = _run_auto(monkeypatch, models={"xg": _RELEASED})
    assert result["promoted"] is True and saved.get("last_retrained_matchweek") == 3


def test_a_trainer_that_crashed_leaves_the_matchweek_open(monkeypatch):
    """Tried again at the next run, and the other two still ran to a verdict."""
    result, calls, saved = _run_auto(monkeypatch, models={"xg": _CRASHED, "over_under": _RELEASED})
    assert saved == {}
    assert result["completed"] is False and "xg: KeyError" in result["error"]
    assert ("over_under", False) in calls and ("follow", None) in calls


def test_a_dry_run_does_not_stamp_the_retrain_gate(monkeypatch):
    """--dry-run used to stamp the state: previewing closed the gate and the
    real Tuesday retrain then logged "already retrained" and did nothing."""
    result, calls, saved = _run_auto(monkeypatch, dry_run=True, models={"over_under": _RELEASED})
    assert saved == {}
    assert ("archive", None) not in calls, "a dry run replaces nothing: no copy to keep"
    assert ("over_under", True) in calls and ("no_odds", True) in calls and ("xg", True) in calls
    assert ("follow", None) not in calls
    # nor does a preview send the week's bets-and-results card again, to the same chat
    assert result["_week_cards"] == []
    assert len(_run_auto(monkeypatch)[0]["_week_cards"]) == 1


def test_a_failed_frame_rebuild_trains_nothing_and_records_nothing(monkeypatch):
    result, calls, saved = _run_auto(monkeypatch, rebuild_ok=False)
    assert calls == [("rebuild", None)]
    assert saved == {} and result["completed"] is False and result["error"] == "feature rebuild failed"


def test_predictions_follow_once_and_only_after_every_trainer(monkeypatch):
    result, calls, _ = _run_auto(monkeypatch, models={"no_odds": _RELEASED, "over_under": _RELEASED})
    names = [c[0] for c in calls]
    assert names.count("follow") == 1
    assert names.index("follow") > max(names.index("no_odds"), names.index("xg"), names.index("over_under"))
    assert result["predictions_refreshed_for"] == ["no_odds", "over_under"]
    assert result["served"]["predictions"] == 13


def test_the_retrain_makes_no_prediction_itself():
    """It ran the engine itself after a release: on the fixture rows of before
    the frame it had just rebuilt, with a log line that read a key the engine
    does not return ("0 matches predicted with new model" over thirteen), and
    an engine that wrote nothing counted as a refresh, after which the goals
    file was made again from the old numbers. The pipeline's follow is the one
    path: rows, then predictions, then goals, each only when its file moved."""
    source = (PROJECT_ROOT / "scripts" / "pipeline" / "weekly_retrain.py").read_text()
    assert "run_ensemble_predictions" not in source and "refresh_from_predictions" not in source
    assert "n_predictions" not in source
    assert "predictions_follow_the_frame" in source


def test_predictions_the_follow_left_behind_are_a_failed_refresh(monkeypatch):
    for served in ({"error": "RuntimeError: model file unreadable"},
                   {"waiting": "predictions: the last run wrote none, tried again in 30 min at most"}):
        result, calls, _ = _run_auto(monkeypatch, models={"over_under": _RELEASED}, served={"predictions": 0} | served)
        assert ("follow", None) in calls
        assert result.get("predictions_refresh_failed") is True
        assert "predictions_refreshed_for" not in result


def test_a_break_in_the_calendar_is_not_a_failed_refresh(monkeypatch):
    """20 December to 2 January: a model is released and there is no fixture
    inside the horizon to predict. Nothing failed and nothing was refreshed."""
    result, _, _ = _run_auto(
        monkeypatch, models={"xg": _RELEASED},
        served={"upcoming_features_built": {}, "predictions": 0, "goal_predictions": 0, "idle": "no fixture inside the serving horizon"},
    )
    assert "predictions_refresh_failed" not in result and "predictions_refreshed_for" not in result


def test_nothing_released_means_no_refresh(monkeypatch):
    result, calls, _ = _run_auto(monkeypatch)
    assert ("follow", None) not in calls
    assert "predictions_refreshed_for" not in result


def test_a_dry_run_refreshes_nothing(monkeypatch):
    result, calls, _ = _run_auto(monkeypatch, dry_run=True, models={"no_odds": {"promoted": False, "would_promote": True}})
    assert ("follow", None) not in calls and "served" not in result


def test_the_goal_timing_gate_is_taken_again_after_a_release_of_a_model_it_is_of(monkeypatch):
    """The simulator's gate names the xG and O/U models it was taken on. After
    either is released the file on disk measures a row nobody is served."""
    for released in ("xg", "over_under"):
        result, calls, _ = _run_auto(monkeypatch, models={released: _RELEASED})
        names = [c[0] for c in calls]
        assert names.count("goal_timing_gate") == 1 and names.index("goal_timing_gate") > names.index("follow")
        assert result["goal_timing_gate"] == "1 of 2 markets pass on 1520 matches"

    # the 1X2 model is no input of a goal row; a held candidate released nothing; a dry run released nothing
    for kwargs in ({"models": {"no_odds": _RELEASED}}, {}, {"dry_run": True, "models": {"xg": {"promoted": False, "would_promote": True}}}):
        result, calls, _ = _run_auto(monkeypatch, **kwargs)
        assert ("goal_timing_gate", None) not in calls and "goal_timing_gate" not in result


def test_a_gate_that_cannot_be_taken_is_said_and_the_retrain_stands(monkeypatch):
    result, _, saved = _run_auto(monkeypatch, models={"over_under": _RELEASED},
                                 gate={"unmeasured": "the O/U 2.5 model in use has no out-of-fold probabilities", "gate": {}})
    assert result["goal_timing_gate"].startswith("not measured: the O/U 2.5 model")
    assert result["completed"] is True and saved["last_retrained_matchweek"] == 3

    result, _, saved = _run_auto(monkeypatch, models={"xg": _RELEASED}, gate=RuntimeError("timeline unreadable"))
    assert result["goal_timing_gate"] == "could not be taken: RuntimeError: timeline unreadable"
    assert result["completed"] is True and "error" not in result and saved["last_retrained_matchweek"] == 3


def test_the_retrain_card_carries_each_models_verdict(monkeypatch):
    result, _, _ = _run_auto(monkeypatch, models={"xg": _CRASHED})
    (card,) = result["_cards"]
    assert card["matchweek"] == 3 and set(card["models"]) == {"no_odds", "xg", "over_under"}
    assert "xg: KeyError" in card["error"]


# --- the copies kept before a retrain ----------------------------------------


def _archive_tree(tmp_path, monkeypatch):
    from scripts.pipeline import weekly_retrain as wr

    universal = tmp_path / "universal"
    (universal / "over_under" / "prev").mkdir(parents=True)
    (universal / "catboost_no_odds.cbm").write_text("1x2")
    (universal / "xg_home.cbm").write_text("xg")
    (universal / "over_under" / "ou_2_5_catboost_latest.cbm").write_text("ou")
    (universal / "over_under" / "prev" / "ou_2_5_catboost_latest.cbm").write_text("older")
    archive = universal / "archive"
    for name in ("20261201T040000", "20261124T040000", "20261117T040000", "20261110T040000",
                 "draw_detector_removed_20261205", "20261204T2100_end_of_season_squad_values"):
        (archive / name).mkdir(parents=True)
        (archive / name / "catboost_no_odds.cbm").write_text(name)
    monkeypatch.setattr(wr, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(wr, "ARCHIVE_DIR", archive)
    monkeypatch.setattr(wr, "_notify", lambda *a, **k: None)
    monkeypatch.setattr(wr, "_predictions_follow", lambda: {"predictions": 13})
    monkeypatch.setattr(wr, "_take_goal_timing_gate", lambda: {"gate": {}, "n_matches": 0})
    return wr, universal, archive


def test_a_retrains_copy_survives_and_hand_named_folders_are_never_pruned(tmp_path, monkeypatch):
    """The old loop sorted every folder name and deleted all but the last:
    'draw_detector_removed_...' sorts after any timestamp, so the copy just
    made was deleted with every snapshot but that one."""
    wr, _, archive = _archive_tree(tmp_path, monkeypatch)
    made = wr._archive_current_models()
    assert made.exists() and (made / "catboost_no_odds.cbm").read_text() == "1x2"
    assert (made / "over_under" / "ou_2_5_catboost_latest.cbm").read_text() == "ou"
    assert not (made / "over_under" / "prev").exists(), "the trainer's own prev/ is not a model on file"
    left = {d.name for d in archive.iterdir()}
    assert {"draw_detector_removed_20261205", "20261204T2100_end_of_season_squad_values"} <= left
    own = sorted(n for n in left if wr._OWN_ARCHIVE.match(n))
    assert len(own) == wr.ARCHIVE_KEEP and own[-1] == made.name
    assert "20261110T040000" not in left and "20261117T040000" not in left


def test_rollback_restores_the_last_copy_a_retrain_made_not_the_last_folder_by_name(tmp_path, monkeypatch):
    """By name the last folder is the draw detector deleted on 2026-12-05."""
    wr, universal, _ = _archive_tree(tmp_path, monkeypatch)
    assert wr.rollback() is True
    assert (universal / "catboost_no_odds.cbm").read_text() == "20261201T040000"
    assert wr.rollback("20261204T2100_end_of_season_squad_values") is True
    assert (universal / "catboost_no_odds.cbm").read_text() == "20261204T2100_end_of_season_squad_values"
    assert wr.rollback("no_such_copy") is False


def test_a_model_put_back_is_a_release_and_the_predictions_follow_it(tmp_path, monkeypatch):
    """The copy was restored with its old date (copy2): the predictions made by
    the model it replaced looked newer than the model, so nothing made them
    again, and rollback itself never asked."""
    import os
    import time

    wr, universal, archive = _archive_tree(tmp_path, monkeypatch)
    last_week = time.time() - 7 * 86400
    os.utime(archive / "20261201T040000" / "catboost_no_odds.cbm", (last_week, last_week))
    predictions_made = time.time() - 3600  # by the model about to be replaced
    followed = []
    monkeypatch.setattr(wr, "_predictions_follow", lambda: followed.append(1) or {"predictions": 13})

    assert wr.rollback() is True

    assert (universal / "catboost_no_odds.cbm").stat().st_mtime > predictions_made
    assert followed == [1]


def test_a_model_put_back_has_the_goal_timing_gate_taken_on_it(tmp_path, monkeypatch, caplog):
    """The simulator's gate names the models it was taken on. After a rollback
    it is a gate of the models just replaced: every simulator row is shown
    unmeasured until somebody takes it again, and a rollback is run by hand."""
    import logging

    wr, _, _ = _archive_tree(tmp_path, monkeypatch)
    order = []
    monkeypatch.setattr(wr, "_predictions_follow", lambda: order.append("follow") or {"predictions": 13})
    monkeypatch.setattr(wr, "_take_goal_timing_gate",
                        lambda: order.append("gate") or {"gate": {"home_win": {"passed": True}}, "n_matches": 1520})
    with caplog.at_level(logging.INFO, logger=wr.log.name):
        assert wr.rollback() is True
    assert order == ["follow", "gate"]
    assert "Goal-timing gate on the restored models: 1 of 1 markets pass on 1520 matches" in caplog.text

    # a gate that cannot be taken is said, and the rollback stands
    def _refused():
        raise RuntimeError("timeline unreadable")

    monkeypatch.setattr(wr, "_take_goal_timing_gate", _refused)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=wr.log.name):
        assert wr.rollback() is True
    assert "could not be taken: RuntimeError: timeline unreadable" in caplog.text
    # a copy that does not exist restores nothing and takes nothing
    order.clear()
    monkeypatch.setattr(wr, "_take_goal_timing_gate", lambda: order.append("gate") or {})
    assert wr.rollback("no_such_copy") is False and order == []


def test_rollback_leaves_what_the_copy_held_and_keeps_what_it_replaced(tmp_path, monkeypatch):
    """A file released after the copy was made stayed: the out-of-fold
    predictions of the new regressors beside the old regressors, for the next
    xG gate to score its candidate against a model no longer on file."""
    wr, universal, archive = _archive_tree(tmp_path, monkeypatch)
    kept = archive / "20261201T040000"
    (kept / "xg_home.cbm").write_text("xg of the copy")
    (kept / "over_under").mkdir()
    (kept / "over_under" / "ou_2_5_catboost_latest.cbm").write_text("ou of the copy")
    (universal / "xg_oof.parquet").write_text("of regressors released after the copy")
    (universal / "over_under" / "ou_1_5_catboost_latest.cbm").write_text("a line promoted after the copy")

    assert wr.rollback() is True

    assert (universal / "xg_home.cbm").read_text() == "xg of the copy"
    assert not (universal / "xg_oof.parquet").exists()
    assert not (universal / "over_under" / "ou_1_5_catboost_latest.cbm").exists()
    assert (universal / "over_under" / "ou_2_5_catboost_latest.cbm").read_text() == "ou of the copy"
    # the trainer's own prev/ is not a level the copy is made of
    assert (universal / "over_under" / "prev" / "ou_2_5_catboost_latest.cbm").read_text() == "older"
    # what was on file is kept, under a name no retrain prunes or restores by itself
    [before] = [d for d in archive.iterdir() if d.name.endswith("_before_rollback")]
    assert (before / "xg_oof.parquet").read_text() == "of regressors released after the copy"
    assert (before / "catboost_no_odds.cbm").read_text() == "1x2"
    assert (before / "over_under" / "ou_1_5_catboost_latest.cbm").read_text() == "a line promoted after the copy"
    assert before not in wr._own_archives()

    # a hand-named folder may hold three files of one model: it removes nothing
    (universal / "xg_away.cbm").write_text("still here")
    assert wr.rollback("draw_detector_removed_20261205") is True
    assert (universal / "xg_away.cbm").read_text() == "still here" and (universal / "xg_home.cbm").exists()


def test_rollback_with_no_copy_of_its_own_restores_nothing(tmp_path, monkeypatch):
    wr, universal, archive = _archive_tree(tmp_path, monkeypatch)
    import shutil

    for d in list(archive.iterdir()):
        if wr._OWN_ARCHIVE.match(d.name):
            shutil.rmtree(d)
    assert wr.rollback() is False
    assert (universal / "catboost_no_odds.cbm").read_text() == "1x2"


# --- a held candidate is a verdict, a crash is an error ----------------------


def _fake_proc(returncode, stderr=""):
    import subprocess

    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout="", stderr=stderr)


def _retrain_no_odds(monkeypatch, returncode, stderr="", dry_run=False):
    from scripts.pipeline import weekly_retrain as wr

    seen = {}
    history = []

    def run(cmd, **kwargs):
        seen["cmd"] = cmd
        return _fake_proc(returncode, stderr)

    monkeypatch.setattr(wr.subprocess, "run", run)
    monkeypatch.setattr(wr, "_append_metrics_history", history.append)
    return wr.retrain_no_odds(dry_run=dry_run), seen, history


def test_the_1x2_trainers_held_exit_is_a_verdict_with_the_gates_reasons(monkeypatch):
    from scripts.models.retrain_no_odds_catboost import EXIT_HELD
    from scripts.pipeline import weekly_retrain as wr

    assert wr.NO_ODDS_EXIT_HELD == EXIT_HELD and EXIT_HELD not in (0, 1)
    stderr = "MODEL REJECTED\n  \u2717 Candidate log-loss 0.9912 worse than incumbent 0.9797\n  \u2717 Accuracy 0.41 < catastrophic floor 0.42\n"
    result, _, history = _retrain_no_odds(monkeypatch, EXIT_HELD, stderr)
    assert result["promoted"] is False and result["held"] is True and "error" not in result
    assert result["reason"] == "Candidate log-loss 0.9912 worse than incumbent 0.9797; Accuracy 0.41 < catastrophic floor 0.42"
    assert history[0]["held"] is True and history[0]["promoted"] is False


def test_the_1x2_trainers_crash_is_an_error(monkeypatch):
    result, _, _ = _retrain_no_odds(monkeypatch, 1, "Traceback ...\nKeyError: 'season'")
    assert result["promoted"] is False and "held" not in result and "KeyError" in result["error"]


def test_the_1x2_trainers_exit_0_is_a_release_and_in_a_dry_run_only_a_would_be(monkeypatch):
    real, seen, _ = _retrain_no_odds(monkeypatch, 0)
    assert real["promoted"] is True and "--dry-run" not in seen["cmd"]
    assert {"--walkforward-final", "--fit-calibrator"} <= set(seen["cmd"])
    dry, seen, _ = _retrain_no_odds(monkeypatch, 0, dry_run=True)
    assert dry["promoted"] is False and dry["would_promote"] is True and "--dry-run" in seen["cmd"]


def test_the_1x2_trainer_exits_with_its_held_code_at_the_gate():
    """The rejection branch, and only it, exits EXIT_HELD."""
    source = (PROJECT_ROOT / "scripts" / "models" / "retrain_no_odds_catboost.py").read_text()
    branch = source[source.index("MODEL REJECTED"):]
    assert "sys.exit(EXIT_HELD)" in branch[: branch.index("Model PASSES the release gate")]
    assert source.count("sys.exit(EXIT_HELD)") == 1


def test_the_xg_retrain_reports_the_trainers_verdict(monkeypatch):
    import scripts.models.train_xg as txg
    from scripts.pipeline import weekly_retrain as wr

    history = []
    monkeypatch.setattr(wr, "_append_metrics_history", history.append)
    reports = {
        "released": {"promoted": True, "held": False, "reason": "skill +0.10", "gate": {"passed": True}},
        "held": {"promoted": False, "held": True, "reason": "worse than the regressors on file", "gate": {"passed": False}},
        "dry": {"promoted": False, "held": False, "reason": "skill +0.10", "gate": {"passed": True}},
    }
    seen = {}

    def fake(which):
        def train_xg(dry_run=False):
            seen["dry_run"] = dry_run
            return reports[which]
        return train_xg

    monkeypatch.setattr(txg, "train_xg", fake("released"))
    assert wr.retrain_xg_models() == {"model": "xg_home/xg_away", "promoted": True, "reason": "skill +0.10"}
    monkeypatch.setattr(txg, "train_xg", fake("held"))
    held = wr.retrain_xg_models()
    assert held["promoted"] is False and held["held"] is True and "error" not in held
    monkeypatch.setattr(txg, "train_xg", fake("dry"))
    dry = wr.retrain_xg_models(dry_run=True)
    assert seen["dry_run"] is True and dry["promoted"] is False and dry["would_promote"] is True
    assert [h["held"] for h in history] == [False, True, False]

    def boom(dry_run=False):
        raise RuntimeError("no feature frame")

    monkeypatch.setattr(txg, "train_xg", boom)
    crashed = wr.retrain_xg_models()
    assert crashed["promoted"] is False and "no feature frame" in crashed["error"] and "held" not in crashed


# --- the feature store must survive a crashed write -------------------------


def test_feature_writes_are_atomic(tmp_path, monkeypatch):
    """build_features wrote straight onto the live parquet. A crash mid-write
    leaves the production feature store truncated and the next pipeline step
    reads it without complaining. Simulate the crash and check the old file
    is still intact."""
    import pandas as pd

    from features.build import _atomic_to_parquet

    out = tmp_path / "features_serie_a.parquet"
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(out, index=False)

    boom = pd.DataFrame({"a": [9]})
    real_to_parquet = pd.DataFrame.to_parquet

    def exploding(self, path, *a, **k):
        real_to_parquet(self, path, *a, **k)
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", exploding)
    try:
        _atomic_to_parquet(boom, out)
    except OSError:
        pass
    monkeypatch.setattr(pd.DataFrame, "to_parquet", real_to_parquet)

    survived = pd.read_parquet(out)
    assert list(survived["a"]) == [1, 2, 3], "a failed write clobbered the store"


def test_atomic_write_leaves_no_tmp_file_behind(tmp_path):
    import pandas as pd

    from features.build import _atomic_to_parquet

    out = tmp_path / "features_serie_a.parquet"
    _atomic_to_parquet(pd.DataFrame({"a": [1]}), out)
    assert out.exists()
    assert list(tmp_path.glob("*.tmp")) == []


# --- the O/U trainer's verdict ------------------------------------------------


def test_retrain_ou_classifiers_reports_the_trainer_verdict_per_line(monkeypatch):
    """Maps the trainer report onto the auxiliary-model contract, real and dry."""
    import scripts.models.train_over_under as tou
    from scripts.pipeline import weekly_retrain as wr

    history = []
    monkeypatch.setattr(wr, "_append_metrics_history", history.append)
    seen = {}

    def fake_train(lines, top_k, dry_run=False):
        seen["dry_run"] = dry_run
        return {"timestamp": "t", "lines": {
            "1.5": {"promoted": not dry_run, "would_promote": True, "dry_run": dry_run,
                    "promotion_reason": "better", "holdout": {}, "cv_metrics": {}},
            "2.5": {"promoted": False, "would_promote": False, "dry_run": dry_run,
                    "promotion_reason": "worse", "holdout": {}, "cv_metrics": {}},
        }}

    monkeypatch.setattr(tou, "train_over_under", fake_train)

    real = wr._retrain_ou_classifiers()
    assert seen["dry_run"] is False
    assert real == {"model": "over_under", "promoted": True,
                    "lines": {"1.5": "promoted", "2.5": "held"}}
    assert [h["promoted"] for h in history] == [True, False]
    assert not any("dry_run" in h for h in history)

    history.clear()
    dry = wr._retrain_ou_classifiers(dry_run=True)
    assert seen["dry_run"] is True
    assert dry == {"model": "over_under", "promoted": False,
                   "lines": {"1.5": "would_promote", "2.5": "would_hold"}}
    assert all(h.get("dry_run") is True for h in history)


def test_retrain_ou_classifiers_failure_is_an_error_not_a_crash(monkeypatch):
    import scripts.models.train_over_under as tou
    from scripts.pipeline import weekly_retrain as wr

    def boom(**kw):
        raise RuntimeError("no features")

    monkeypatch.setattr(tou, "train_over_under", boom)
    out = wr._retrain_ou_classifiers()
    assert out["promoted"] is False and "no features" in out["error"]


# --- one entry point ----------------------------------------------------------


def test_the_cli_retrains_through_the_scheduled_jobs_own_entry_point():
    """cli.py once called the trainers directly and skipped the O/U retrain and
    the prediction refresh. One entry point, so the two cannot diverge."""
    cli_src = (PROJECT_ROOT / "cli.py").read_text()
    retrain_cmd = cli_src[cli_src.index("def retrain("):cli_src.index("def rollback(")]
    assert "auto_retrain(dry_run=dry_run, force=force)" in retrain_cmd
    for direct in ("retrain_models(", "retrain_no_odds(", "retrain_xg_models(", "train_xg(", "--quick", "--full"):
        assert direct not in retrain_cmd, direct


def test_the_job_fails_only_when_a_trainer_could_not_reach_a_verdict():
    """The exit code launchd keeps (and the health check reads) is decided by
    ``completed``, never by whether a candidate happened to be released."""
    import inspect

    from scripts.pipeline import weekly_retrain as wr

    main_src = inspect.getsource(wr.main)
    assert 'sys.exit(0 if result.get("completed") else 1)' in main_src
    assert "os._exit" not in main_src


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
