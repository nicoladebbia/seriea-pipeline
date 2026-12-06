"""The live loop process at a frozen clock (reliability phase 8, 2026-09-06):
arms on the kickoff window or a web request, polls on its interval, fast-ticks
between polls, stops after four empty polls and does not re-arm for a finished
match, and announces itself through a heartbeat the web app and health check read."""
from __future__ import annotations

import json

import pytest

import scripts.data.live_monitor as lm


@pytest.fixture
def state(monkeypatch):
    store: dict = {}
    import scripts.pipeline.pipeline_state as ps
    monkeypatch.setattr(ps, "load_state", lambda: dict(store))

    def save_state(st):
        store.clear()
        store.update(st)
        return "fake"

    monkeypatch.setattr(ps, "save_state", save_state)
    return store


@pytest.fixture
def status_file(tmp_path, monkeypatch):
    p = tmp_path / "live_loop_status.json"
    monkeypatch.setattr(lm, "LIVE_LOOP_STATUS_FILE", p)
    return p


class _Poll:
    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        r = self.results.pop(0) if self.results else {"has_live_matches": True}
        if isinstance(r, Exception):
            raise r
        return r


def _win(open_: bool):
    seen = []

    def window(stopped_at=0.0):
        seen.append(stopped_at)
        return open_

    window.seen = seen
    return window


def test_window_closed_means_no_poll_and_no_arming(state):
    st = lm.LiveLoopState(interval=60, fast_interval=5)
    poll = _Poll()
    lm.live_loop_step(st, 1000.0, poll=poll, fast=_Poll(), window=_win(False))
    assert st.active is False and poll.calls == 0


def test_window_open_arms_polls_now_and_fast_ticks_between_polls(state):
    st = lm.LiveLoopState(interval=60, fast_interval=5)
    poll, fast = _Poll({"has_live_matches": True}), _Poll({"has_live_matches": True, "refreshed": 2})
    lm.live_loop_step(st, 1000.0, poll=poll, fast=fast, window=_win(True))
    assert st.active and poll.calls == 1 and st.has_live
    assert st.next_poll_at == 1060.0 and fast.calls == 0
    lm.live_loop_step(st, 1004.0, poll=poll, fast=fast, window=_win(True))
    assert fast.calls == 0, "fast tick is not due before fast_interval"
    lm.live_loop_step(st, 1005.0, poll=poll, fast=fast, window=_win(True))
    assert fast.calls == 1 and st.fast_refreshed == 2 and st.fast_at == 1005.0
    assert poll.calls == 1, "the Odds API poll is not repeated before its interval"
    lm.live_loop_step(st, 1060.0, poll=poll, fast=fast, window=_win(True))
    assert poll.calls == 2


def test_four_empty_polls_stop_the_loop_and_the_window_learns_the_stop_time(state):
    st = lm.LiveLoopState(interval=60, fast_interval=5)
    poll = _Poll(*[{"has_live_matches": False}] * 4)
    w = _win(True)
    now = 1000.0
    for _ in range(4):
        lm.live_loop_step(st, now, poll=poll, fast=_Poll(), window=w)
        now += 60.0
    assert poll.calls == 4 and st.active is False and st.stopped_at == 1180.0
    # the next arm check hands the stop time to the gate, which decides on it
    w2 = _win(False)
    lm.live_loop_step(st, now + 60.0, poll=poll, fast=_Poll(), window=w2)
    assert w2.seen == [1180.0] and st.active is False and poll.calls == 4


def test_a_web_stop_request_is_consumed_once_and_a_start_request_arms_off_window(state):
    st = lm.LiveLoopState(interval=60, fast_interval=5)
    poll = _Poll()
    lm.live_loop_step(st, 1000.0, poll=poll, fast=_Poll(), window=_win(True))
    assert st.active
    lm.request_live_loop("stop")
    lm.live_loop_step(st, 1001.0, poll=poll, fast=_Poll(), window=_win(False))
    assert st.active is False
    # the same stop request must not fight a later re-arm
    st.next_arm_check = 0.0
    lm.live_loop_step(st, 1100.0, poll=poll, fast=_Poll(), window=_win(True))
    assert st.active is True
    lm.request_live_loop("stop")
    lm.live_loop_step(st, 1101.0, poll=poll, fast=_Poll(), window=_win(False))
    assert st.active is False
    lm.request_live_loop("start")
    lm.live_loop_step(st, 1102.0, poll=poll, fast=_Poll(), window=_win(False))
    assert st.active is True, "an explicit start request arms even with the window closed"


def test_an_interval_chosen_on_the_page_applies_at_the_next_poll(state):
    st = lm.LiveLoopState(interval=300, fast_interval=5)
    poll = _Poll()
    lm.live_loop_step(st, 1000.0, poll=poll, fast=_Poll(), window=_win(True))
    assert st.next_poll_at == 1300.0
    lm.save_live_poll_interval(60)
    lm.live_loop_step(st, 1300.0, poll=poll, fast=_Poll(), window=_win(True))
    assert st.interval == 60 and st.next_poll_at == 1360.0


def test_three_auth_errors_stop_the_loop_but_one_generic_error_does_not(state):
    st = lm.LiveLoopState(interval=60, fast_interval=5)
    poll = _Poll(RuntimeError("boom"), RuntimeError("401 Unauthorized"), RuntimeError("401 Unauthorized"),
                 RuntimeError("OUT_OF_USAGE_CREDITS"))
    now = 1000.0
    lm.live_loop_step(st, now, poll=poll, fast=_Poll(), window=_win(True))
    assert st.active, "a generic error keeps the loop alive"
    for _ in range(3):
        now += 60.0
        lm.live_loop_step(st, now, poll=poll, fast=_Poll(), window=_win(True))
    assert st.active is False and st.stopped_at == 0.0, "an auth stop is not a finished match"


def test_the_process_writes_a_heartbeat_the_web_app_reads_and_a_stale_one_reads_dead(state, status_file, monkeypatch):
    monkeypatch.setattr(lm, "poll_once", _Poll({"has_live_matches": True}))
    monkeypatch.setattr(lm, "refresh_live_fast", _Poll({"has_live_matches": True, "refreshed": 1}))
    monkeypatch.setattr(lm, "live_window_open", _win(True))
    clock = iter([1000.0, 1001.0, 1002.0, 1003.0])
    st = lm.run_live_loop(sleep=lambda s: None, clock=lambda: next(clock), max_ticks=3)
    assert st.active and status_file.exists()
    raw = json.loads(status_file.read_text())
    # written on the state change at tick 1 (armed + polled); ticks 2-3 changed nothing
    # and are inside the 15s heartbeat cadence, so the file still says 1000.0
    assert raw["active"] is True and raw["pid"] and raw["heartbeat"] == 1000.0 and raw["polls"] == 1
    fresh = lm.read_live_loop_status(now=1010.0)
    assert fresh["alive"] is True and fresh["active"] is True and fresh["heartbeat_age_s"] == 10
    stale = lm.read_live_loop_status(now=1000.0 + lm.LIVE_LOOP_STALE_SEC + 1)
    assert stale["alive"] is False and stale["active"] is False, "a dead loop is not polling, whatever its file said"
    assert lm.read_live_loop_status(now=1.0)["alive"] is True  # a heartbeat in the future is still a heartbeat


def test_no_status_file_reads_as_never_ran(status_file):
    st = lm.read_live_loop_status(now=1000.0)
    assert st["alive"] is False and st["heartbeat_age_s"] is None and st["active"] is False


def test_health_check_reads_the_heartbeat_and_escalates_inside_the_window():
    from scripts.pipeline.health_check import check_live_loop
    alive = {"alive": True, "active": True, "pid": 42, "heartbeat_age_s": 3}
    assert check_live_loop(alive, window_open=True)["status"] == "OK"
    dead = {"alive": False, "active": False, "pid": 42, "heartbeat_age_s": 900}
    assert check_live_loop(dead, window_open=False)["status"] == "WARNING"
    crit = check_live_loop(dead, window_open=True)
    assert crit["status"] == "CRITICAL" and "900s old" in crit["detail"]
    never = check_live_loop({"alive": False, "heartbeat_age_s": None}, window_open=True)
    assert never["status"] == "CRITICAL" and "never" in never["detail"]


# ---------------------------------------------------------------------------
# The loop runs the code on disk (2026-12-06)
# ---------------------------------------------------------------------------
# A KeepAlive process runs the code it was started with. With a module of its
# own changed on disk and no match in hand the loop returns, the process ends
# and launchd starts it on the code on disk.

def _end(behind):
    return lm.service_code.END


def _ticks(n: int):
    clock = iter(float(1000 + i) for i in range(n + 1))
    return lambda: next(clock)


def test_an_idle_loop_whose_code_changed_ends_to_be_started_again(state, status_file, monkeypatch, caplog):
    import logging

    poll = _Poll()
    monkeypatch.setattr(lm, "poll_once", poll)
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    slept = []
    with caplog.at_level(logging.INFO, logger=lm.log.name):
        st = lm.run_live_loop(sleep=slept.append, clock=_ticks(50), max_ticks=50,
                              code_behind=lambda: ["scripts/data/live_espn.py"], restarts=lambda: True, ending=_end)
    assert slept == [], "it returned at the first look, before a second tick"
    assert not st.active and poll.calls == 0
    assert json.loads(status_file.read_text())["heartbeat"] == 1000.0, "the last heartbeat is written before it goes"
    assert any("ending to be started again on the code on disk (changed since it started: scripts/data/live_espn.py)"
               in r.getMessage() for r in caplog.records)


def test_a_loop_with_a_match_in_hand_goes_on_and_ends_when_it_is_idle(state, status_file, monkeypatch, caplog):
    import logging

    # live for the first poll, then nothing: four empty polls stop the loop
    poll = _Poll({"has_live_matches": True}, *[{"has_live_matches": False}] * lm.EMPTY_POLLS_TO_STOP)
    monkeypatch.setattr(lm, "poll_once", poll)
    monkeypatch.setattr(lm, "refresh_live_fast", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(True))
    monkeypatch.setattr(lm, "load_live_poll_interval", lambda *a: 1)
    monkeypatch.setattr(lm.service_code, "CHECK_EVERY_S", 1)
    seen_active = []

    def behind():
        return ["scripts/data/live_monitor.py"]

    slept = []
    with caplog.at_level(logging.INFO, logger=lm.log.name):
        st = lm.run_live_loop(sleep=lambda s: (slept.append(s), seen_active.append(True)),
                              clock=_ticks(200), max_ticks=200, code_behind=behind, restarts=lambda: True, ending=_end)
    assert poll.calls == 1 + lm.EMPTY_POLLS_TO_STOP, "it polled the match to its end before going"
    assert not st.active and st.stopped_at > 0
    assert 1 <= len(slept) < 200, "and returned as soon as it was idle, not at max_ticks"
    said = [r.getMessage() for r in caplog.records if "older than the disk" in r.getMessage()]
    assert said == ["Live loop runs code older than the disk (scripts/data/live_monitor.py): "
                    "it ends at the first minute with no match in hand"], "said once, not once a minute"


def test_a_loop_started_by_hand_is_never_ended_for_new_code(state, status_file, monkeypatch, caplog):
    import logging

    monkeypatch.setattr(lm, "poll_once", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    monkeypatch.setattr(lm.service_code, "CHECK_EVERY_S", 1)
    slept = []
    with caplog.at_level(logging.WARNING, logger=lm.log.name):
        lm.run_live_loop(sleep=slept.append, clock=_ticks(5), max_ticks=5,
                         code_behind=lambda: ["scripts/data/live_espn.py"], restarts=lambda: False)
    assert len(slept) == 5
    said = [r.getMessage() for r in caplog.records if "older than the disk" in r.getMessage()]
    assert len(said) == 1 and said[0].endswith("not started by launchd, restart it by hand")


def test_a_look_at_the_code_that_fails_never_stops_the_loop(state, status_file, monkeypatch):
    monkeypatch.setattr(lm, "poll_once", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))

    def broken():
        raise OSError("process table not readable")

    slept = []
    lm.run_live_loop(sleep=slept.append, clock=_ticks(3), max_ticks=3, code_behind=broken, restarts=lambda: True, ending=_end)
    assert len(slept) == 3


def test_the_code_is_looked_at_once_a_minute_and_not_every_tick(state, status_file, monkeypatch):
    monkeypatch.setattr(lm, "poll_once", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    looks = []
    lm.run_live_loop(sleep=lambda s: None, clock=_ticks(130), max_ticks=130,
                     code_behind=lambda: looks.append(1) or [], restarts=lambda: True, ending=_end)
    assert len(looks) == 3, "at 0s, 60s and 120s"


def test_a_loop_started_again_remembers_the_match_it_saw_finish(state, status_file, monkeypatch):
    """The stop time lived in the process: a loop started again in the tail of
    a kickoff window armed for a match it had seen finish and polled four more
    times for nothing."""
    import time as _time

    stopped = _time.time() - 600
    status_file.write_text(json.dumps({"stopped_at": stopped, "heartbeat": stopped}))
    window = _win(False)
    monkeypatch.setattr(lm, "poll_once", _Poll())
    monkeypatch.setattr(lm, "live_window_open", window)
    st = lm.run_live_loop(sleep=lambda s: None, clock=_ticks(2), max_ticks=1, code_behind=lambda: [], restarts=lambda: True, ending=_end)
    assert st.stopped_at == stopped
    assert window.seen == [stopped], "the arming gate is asked with the stop time of the process before"


@pytest.mark.parametrize("content", ["{not json", "[]", '{"stopped_at": "x"}', '{"stopped_at": 99999999999}', "{}"])
def test_a_stop_time_that_cannot_be_believed_is_none(status_file, content):
    status_file.write_text(content)
    assert lm._last_stop_on_file() == 0.0


def test_no_status_file_is_no_stop_time(status_file):
    assert lm._last_stop_on_file() == 0.0


@pytest.mark.parametrize("verdict, said", [
    ("not_cured", ["Live loop runs code older than the disk (scripts/ghost.py): a restart did not cure it: it stays up"]),
    ("broken", ["Live loop runs code older than the disk (scripts/ghost.py): the code on disk does not import "
                "(no reason on file): it stays up on the code it loaded"]),
    ("settling", []),
])
def test_a_loop_told_to_stay_up_stays_up_and_says_why_once(state, status_file, monkeypatch, caplog, verdict, said):
    """Files still being written, code on disk that does not import, a restart
    that cured nothing: ending would start it once a minute for ever, or on
    nothing at all."""
    import logging

    monkeypatch.setattr(lm, "poll_once", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    monkeypatch.setattr(lm.service_code, "CHECK_EVERY_S", 1)
    slept = []
    with caplog.at_level(logging.WARNING, logger=lm.log.name):
        lm.run_live_loop(sleep=slept.append, clock=_ticks(5), max_ticks=5,
                         code_behind=lambda: ["scripts/ghost.py"], restarts=lambda: True, ending=lambda behind: verdict)
    assert len(slept) == 5
    assert [r.getMessage() for r in caplog.records if "older than the disk" in r.getMessage()] == said


def test_a_question_of_ending_that_fails_never_stops_the_loop(state, status_file, monkeypatch):
    monkeypatch.setattr(lm, "poll_once", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))

    def broken(behind):
        raise OSError("no interpreter")

    slept = []
    lm.run_live_loop(sleep=slept.append, clock=_ticks(3), max_ticks=3,
                     code_behind=lambda: ["scripts/ghost.py"], restarts=lambda: True, ending=broken)
    assert len(slept) == 3


# A request from /live is consumed once, by its timestamp, and the timestamp
# lived in the process: every start took the last "start" on file as new.

def _clock_from(start: float, n: int):
    clock = iter(start + i for i in range(n + 1))
    return lambda: next(clock)


def _request(state, action: str, at: float) -> None:
    from datetime import UTC, datetime

    state[lm.LIVE_LOOP_REQUEST_KEY] = {"action": action, "at": datetime.fromtimestamp(at, UTC).isoformat()}


def test_a_loop_started_again_does_not_take_last_months_start_request_as_new(state, status_file, monkeypatch):
    start = 1_800_000_000.0
    _request(state, "start", start - 30 * 86400)
    poll = _Poll()
    monkeypatch.setattr(lm, "poll_once", poll)
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    st = lm.run_live_loop(sleep=lambda s: None, clock=_clock_from(start, 6), max_ticks=5,
                          code_behind=lambda: [], restarts=lambda: True, ending=_end)
    assert not st.active and poll.calls == 0, "it armed and polled for a request the process before it had taken"


def test_a_request_pressed_while_the_loop_was_between_two_processes_is_still_taken(state, status_file, monkeypatch):
    start = 1_800_000_000.0
    _request(state, "start", start - 20)
    poll = _Poll()
    monkeypatch.setattr(lm, "poll_once", poll)
    monkeypatch.setattr(lm, "refresh_live_fast", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    st = lm.run_live_loop(sleep=lambda s: None, clock=_clock_from(start, 3), max_ticks=2,
                          code_behind=lambda: [], restarts=lambda: True, ending=_end)
    assert st.active and poll.calls == 1


def test_a_request_pressed_after_the_loop_started_is_taken(state, status_file, monkeypatch):
    start = 1_800_000_000.0
    _request(state, "start", start - 30 * 86400)
    poll = _Poll()
    monkeypatch.setattr(lm, "poll_once", poll)
    monkeypatch.setattr(lm, "refresh_live_fast", _Poll())
    monkeypatch.setattr(lm, "live_window_open", _win(False))
    pressed = []

    def sleep(_s):
        if not pressed:
            pressed.append(1)
            _request(state, "start", start + 1)

    st = lm.run_live_loop(sleep=sleep, clock=_clock_from(start, 4), max_ticks=3,
                          code_behind=lambda: [], restarts=lambda: True, ending=_end)
    assert st.active and poll.calls == 1


@pytest.mark.parametrize("at", ["yesterday", ""])
def test_a_request_nobody_can_date_is_not_a_new_one(state, at):
    state[lm.LIVE_LOOP_REQUEST_KEY] = {"action": "start", "at": at}
    assert lm._request_of_the_last_process(1_800_000_000.0) == at
