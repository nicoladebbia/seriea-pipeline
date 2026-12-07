"""A process launchd keeps alive notices that its code changed on disk.

The dashboard, the live loop and the Telegram bot run for days on the code
they loaded at start. `scripts.utils.service_code` lists the modules of a
process that changed since it began; each service ends itself at the first
minute with nothing in hand so that launchd starts it on the code on disk, and
the health check names one that stays behind or says nothing.
"""

from __future__ import annotations

import json
import logging
import os
import time
import types

import pytest

from scripts.pipeline import health_check as hc
from scripts.utils import service_code as svc

T0 = 1_800_000_000.0  # when the process under test "began"


def _module(path) -> types.SimpleNamespace:
    return types.SimpleNamespace(__file__=str(path))


def _file(root, rel: str, mtime: float):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x = 1\n")
    os.utime(path, (mtime, mtime))
    return path


# ---------------------------------------------------------------------------
# Which modules changed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "etime, seconds",
    [
        ("00:07", 7.0),
        ("10:26", 626.0),
        ("01:02:03", 3723.0),
        ("2-01:02:03", 176523.0),
        ("  09:16\n", 556.0),
    ],
)
def test_the_process_tables_elapsed_time_is_read(etime, seconds):
    assert svc._elapsed_seconds(etime) == seconds


@pytest.mark.parametrize("etime", ["", "abc", "1:2:3:4", "x-01:02:03", "12"])
def test_an_elapsed_time_that_is_not_one_is_none(etime):
    assert svc._elapsed_seconds(etime) is None


def test_this_process_began_before_now_and_not_long_ago():
    began = svc.process_started_at()
    assert began <= time.time()
    assert time.time() - began < 6 * 3600, "the suite does not run for six hours: the start time was misread"
    assert svc.process_started_at() == began, "asked once, then kept"


def test_only_a_repository_module_newer_than_the_process_is_named(tmp_path):
    root = tmp_path / "repo"
    modules = {
        "old": _module(_file(root, "scripts/old.py", T0 - 500)),
        "edited": _module(_file(root, "scripts/edited.py", T0 + 30)),
        "package": _module(_file(root, ".venv/lib/site-packages/pandas/core.py", T0 + 30)),
        "elsewhere": _module(_file(tmp_path, "outside/lib.py", T0 + 30)),
        "compiled": types.SimpleNamespace(__file__=str(root / "scripts" / "fast.so")),
        "builtin": types.SimpleNamespace(),
    }
    assert svc.changed_since(T0, now=T0 + 60, modules=modules, root=root) == ["scripts/edited.py"]


def test_a_module_whose_file_is_gone_is_named(tmp_path):
    root = tmp_path / "repo"
    gone = _file(root, "features/removed.py", T0 - 500)
    modules = {"gone": _module(gone)}
    gone.unlink()
    assert svc.changed_since(T0, now=T0 + 60, modules=modules, root=root) == ["features/removed.py"]


def test_a_file_dated_in_the_future_says_nothing_until_the_clock_passes_it(tmp_path):
    """Counted at once it would restart the service every minute until then."""
    root = tmp_path / "repo"
    modules = {"skewed": _module(_file(root, "web/skewed.py", T0 + 3600))}
    assert svc.changed_since(T0, now=T0 + 60, modules=modules, root=root) == []
    assert svc.changed_since(T0, now=T0 + 3601, modules=modules, root=root) == ["web/skewed.py"]


def test_a_process_just_started_on_the_edited_file_is_not_behind(tmp_path):
    """What ends the restart: the next process began after the edit."""
    root = tmp_path / "repo"
    modules = {"edited": _module(_file(root, "scripts/edited.py", T0 + 30))}
    assert svc.changed_since(T0 + 45, now=T0 + 60, modules=modules, root=root) == []


def test_launchd_restarts_only_a_job_of_its_own(monkeypatch):
    monkeypatch.setenv("XPC_SERVICE_NAME", "com.seriea-pipeline.live-loop")
    assert svc.restarts_by_itself()
    monkeypatch.setenv("XPC_SERVICE_NAME", "application.com.apple.Terminal.1234")
    assert not svc.restarts_by_itself()
    monkeypatch.setenv("XPC_SERVICE_NAME", "0")
    assert not svc.restarts_by_itself()
    monkeypatch.delenv("XPC_SERVICE_NAME")
    assert not svc.restarts_by_itself()


# ---------------------------------------------------------------------------
# What a service says, and what the health check reads
# ---------------------------------------------------------------------------


def test_a_service_says_what_it_found_and_since_when(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    edited = _file(root, "scripts/edited.py", T0 - 500)
    modules = {"edited": _module(edited)}

    assert svc.report("live-loop", now=T0 + 60, started_at=T0, modules=modules) == []
    said = svc.read_state("live-loop")
    assert said["behind"] == [] and said["behind_since"] is None and said["pid"] == os.getpid()
    assert said["checked_at"] == T0 + 60

    os.utime(edited, (T0 + 90, T0 + 90))
    assert svc.report("live-loop", now=T0 + 120, started_at=T0, modules=modules) == ["scripts/edited.py"]
    assert svc.report("live-loop", now=T0 + 180, started_at=T0, modules=modules) == ["scripts/edited.py"]
    said = svc.read_state("live-loop")
    assert said["behind_since"] == T0 + 120, "the clock starts when the process first found itself behind"
    assert said["checked_at"] == T0 + 180

    # the next process (another start time) is not behind, and carries no clock over
    assert svc.report("live-loop", now=T0 + 240, started_at=T0 + 200, modules=modules) == []
    assert svc.read_state("live-loop")["behind_since"] is None


def test_a_state_file_that_cannot_be_read_is_silence(tmp_path):
    assert svc.read_state("web-dashboard") is None
    svc.STATE_DIR.mkdir(parents=True)
    svc.state_path("web-dashboard").write_text("{not json")
    assert svc.read_state("web-dashboard") is None
    svc.state_path("web-dashboard").write_text("[1, 2]")
    assert svc.read_state("web-dashboard") is None


def _say(name: str, *, checked_at: float, behind=(), behind_since=None, by_itself=True) -> None:
    svc.STATE_DIR.mkdir(parents=True, exist_ok=True)
    svc.state_path(name).write_text(
        json.dumps(
            {
                "service": name,
                "pid": 4242,
                "started_at": T0,
                "checked_at": checked_at,
                "behind": list(behind),
                "behind_since": behind_since,
                "restarts_by_itself": by_itself,
            }
        )
    )


def _all_current(now: float) -> None:
    for name in svc.SERVICES:
        _say(name, checked_at=now - 30)


def test_three_services_on_the_code_on_disk_are_quiet():
    now = T0 + 5000
    _all_current(now)
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said == {"status": "OK", "waiting": [], "detail": "3 services run the code on disk"}


def test_a_service_behind_for_a_minute_is_a_wait_and_not_a_warning():
    now = T0 + 5000
    _all_current(now)
    _say("live-loop", checked_at=now - 20, behind=["scripts/data/live_espn.py"], behind_since=now - 600)
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said["status"] == "OK"
    assert said["waiting"] == [
        "the live loop is behind the disk (scripts/data/live_espn.py) and restarts at its first idle minute"
    ]


def test_a_service_that_never_found_an_idle_minute_is_named_with_its_restart():
    now = T0 + 50_000
    _all_current(now)
    _say(
        "web-dashboard",
        checked_at=now - 20,
        behind=["web/app.py", "web/advisor.py"],
        behind_since=now - (hc.SERVICE_BEHIND_MAX_H + 1) * 3600,
    )
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said["status"] == "WARNING"
    assert (
        "the dashboard (pid 4242) has run code older than the disk for 4.0h (web/app.py, web/advisor.py)"
        in said["detail"]
    )
    assert "launchctl kickstart -k gui/$(id -u)/com.seriea-pipeline.web-dashboard" in said["detail"]


def test_a_service_started_by_hand_and_behind_is_named_at_once():
    now = T0 + 5000
    _all_current(now)
    _say("telegram-bot", checked_at=now - 20, behind=["web/advisor.py"], behind_since=now - 60, by_itself=False)
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said["status"] == "WARNING" and "the Telegram bot (pid 4242) runs code older than the disk" in said["detail"]
    assert "started by hand" in said["detail"]


def test_a_service_that_stopped_saying_anything_is_named():
    now = T0 + 5000
    _all_current(now)
    _say("live-loop", checked_at=now - hc.SERVICE_SILENT_MAX_S - 60)
    svc.state_path("telegram-bot").unlink()
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said["status"] == "WARNING"
    assert "the live loop last said which code it runs 16 min ago (pid 4242): not running, or stuck" in said["detail"]
    assert "the Telegram bot has never said which code it runs" in said["detail"]


def test_what_a_service_says_reaches_the_report(monkeypatch):
    from tests.test_health_report import _all_quiet

    _all_quiet(monkeypatch)
    monkeypatch.setattr(
        hc,
        "check_services_run_the_code_on_disk",
        lambda: {"status": "WARNING", "detail": "the dashboard has never said which code it runs"},
    )
    report = hc.run_health_check()
    assert report["overall_status"] != "HEALTHY"
    assert len(report["issues"]) == 1
    assert "Always-on processes: the dashboard has never said which code it runs" in str(report["issues"][0])


# ---------------------------------------------------------------------------
# Work in hand
# ---------------------------------------------------------------------------


def test_a_streamed_answer_is_in_hand_until_its_last_piece():
    assert not svc.anything_in_hand()
    stream = svc.holding(iter(["a", "b"]))
    assert svc.anything_in_hand(), "held from the moment it is handed to the server: the request is let go before"
    assert next(stream) == "a" and svc.anything_in_hand()
    assert next(stream) == "b" and svc.anything_in_hand()
    with pytest.raises(StopIteration):
        next(stream)
    assert not svc.anything_in_hand()


def test_a_reader_that_goes_away_lets_go_of_the_answer():
    stream = svc.holding(iter(["a", "b"]))
    next(stream)
    assert svc.anything_in_hand()
    stream.close()
    assert not svc.anything_in_hand()


def test_an_answer_nobody_ever_read_is_let_go_of_when_it_is_closed_or_dropped():
    def pieces():
        yield "a"

    stream = svc.holding(pieces())
    assert svc.anything_in_hand()
    stream.close()          # the server closes what it never iterated (the reader left before the first piece)
    stream.close()          # and closing twice counts once
    assert not svc.anything_in_hand()
    svc.holding(pieces())   # handed to nobody
    import gc

    gc.collect()
    assert not svc.anything_in_hand()


def test_a_stream_that_breaks_is_let_go_of():
    def pieces():
        yield "a"
        raise RuntimeError("the model went away")

    stream = svc.holding(pieces())
    assert next(stream) == "a"
    with pytest.raises(RuntimeError):
        next(stream)
    assert not svc.anything_in_hand()


def test_the_door_shuts_only_with_nothing_in_hand_and_then_takes_nothing_more():
    with svc.in_hand():
        assert svc.close_if_idle() is False, "a request got in first: the process stays up"
    assert svc.begin_unless_closing() is True
    svc.end()
    assert svc.close_if_idle() is True
    assert svc.begin_unless_closing() is False, "the look and the door are one step: nothing gets in after it"
    assert not svc.anything_in_hand()


def test_ending_more_than_began_never_goes_below_nothing():
    svc.end()
    assert not svc.anything_in_hand()
    with svc.in_hand():
        assert svc.anything_in_hand()
    assert not svc.anything_in_hand()


# ---------------------------------------------------------------------------
# The dashboard
# ---------------------------------------------------------------------------


def _end(files):
    return svc.END


@pytest.fixture
def dashboard(monkeypatch):
    import web.app as app_module

    for flag in (
        "_pipeline_running",
        "_smart_refresh_running",
        "_settle_running",
        "_snapshot_running",
        "_extra_markets_running",
        "_match_record_running",
    ):
        monkeypatch.setattr(app_module, flag, False)
    return app_module


def test_a_request_is_in_hand_while_it_is_answered_and_not_after(dashboard, monkeypatch):
    seen = []

    def probe():
        seen.append(dashboard._in_hand_now())
        return "ok"

    monkeypatch.setitem(dashboard.app.view_functions, "api_settle_status", probe)
    assert dashboard._in_hand_now() == ""
    assert dashboard.app.test_client().get("/api/settle/status").status_code == 200
    assert seen == ["a request or an answer being sent"]
    assert dashboard._in_hand_now() == "", "the request is let go of when it has been answered"


def test_a_request_that_fails_is_let_go_of_too(dashboard, monkeypatch):
    def broken():
        raise RuntimeError("boom")

    monkeypatch.setitem(dashboard.app.view_functions, "api_settle_status", broken)
    monkeypatch.setitem(dashboard.app.config, "PROPAGATE_EXCEPTIONS", False)
    assert dashboard.app.test_client().get("/api/settle/status").status_code == 500
    assert dashboard._in_hand_now() == ""


def test_the_dashboard_on_the_code_on_disk_does_nothing(dashboard):
    ended = []
    assert dashboard.code_watch_step({}, behind=[], restarts=True, end=lambda: ended.append(1), ending=_end) == "current"
    assert ended == []


def test_the_dashboard_behind_and_idle_ends_to_be_started_again(dashboard, caplog):
    ended = []
    with caplog.at_level(logging.INFO, logger=dashboard.log.name):
        state = dashboard.code_watch_step({}, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1), ending=_end)
    assert state == "ended" and ended == [1]
    assert any(
        "ending to be started again on the code on disk (changed since it started: web/app.py)" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize(
    "flag, what",
    [
        ("_pipeline_running", "a pipeline run"),
        ("_settle_running", "a settlement"),
        ("_smart_refresh_running", "a refresh"),
        ("_match_record_running", "a match-record refresh"),
    ],
)
def test_the_dashboard_behind_with_a_job_in_hand_waits_and_says_so_once(dashboard, monkeypatch, caplog, flag, what):
    """launchd kills the children of a job that ends: a pipeline run among them."""
    monkeypatch.setattr(dashboard, flag, True)
    ended, said = [], {}
    with caplog.at_level(logging.INFO, logger=dashboard.log.name):
        for _ in range(3):
            assert (
                dashboard.code_watch_step(said, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1), ending=_end)
                == "busy"
            )
    assert ended == []
    lines = [r.getMessage() for r in caplog.records if "older than the disk" in r.getMessage()]
    assert lines == [f"The dashboard runs code older than the disk (web/app.py); it ends when {what} is done"]
    monkeypatch.setattr(dashboard, flag, False)
    assert dashboard.code_watch_step(said, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1), ending=_end) == "ended"


def test_the_dashboard_behind_with_an_answer_being_sent_waits(dashboard):
    ended = []
    with svc.in_hand():
        assert (
            dashboard.code_watch_step({}, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1), ending=_end) == "busy"
        )
    assert ended == []


def test_a_request_that_arrives_while_the_dashboard_is_ending_is_refused_not_cut(dashboard):
    """Between the last look ("nothing in hand") and the end of the process a
    request could arrive and be cut. The look shuts the door."""
    ended = []
    assert dashboard.code_watch_step({}, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1),
                                     ending=_end) == "ended"
    answer = dashboard.app.test_client().get("/api/settle/status")
    assert answer.status_code == 503 and answer.headers["Retry-After"] == "5"
    assert not svc.anything_in_hand(), "a refused request is not counted, and not let go of twice"


def test_a_request_that_got_in_before_the_door_keeps_the_dashboard_up(dashboard):
    ended = []
    state = dashboard.code_watch_step({}, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1),
                                      ending=_end, close=lambda: False)
    assert state == "busy" and ended == []
    assert dashboard.app.test_client().get("/api/settle/status").status_code == 200, "and the door is not shut"


def test_files_still_being_written_keep_the_dashboard_up_and_nothing_is_said(dashboard, caplog):
    ended, said = [], {}
    with caplog.at_level(logging.INFO, logger=dashboard.log.name):
        for _ in range(3):
            assert dashboard.code_watch_step(said, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1),
                                             ending=lambda files: svc.SETTLING) == "settling"
    assert ended == [] and [r for r in caplog.records if "older than the disk" in r.getMessage()] == []
    assert dashboard.app.test_client().get("/api/settle/status").status_code == 200


def test_code_on_disk_that_does_not_import_keeps_the_dashboard_up_and_is_said_once(dashboard, caplog):
    svc._write_state("web-dashboard", {"import_error": {"error": "SyntaxError: invalid syntax"}})
    ended, said = [], {}
    with caplog.at_level(logging.WARNING, logger=dashboard.log.name):
        for _ in range(3):
            assert dashboard.code_watch_step(said, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1),
                                             ending=lambda files: svc.BROKEN) == "broken"
    assert ended == []
    assert [r.getMessage() for r in caplog.records] == [
        "The dashboard runs code older than the disk (web/app.py): the code on disk does not import "
        "(SyntaxError: invalid syntax): it stays up on the code it loaded"
    ]


class _ThreadThatLooks:
    """In place of threading.Thread: notes the job flag at the moment the
    thread is started, and never runs the job."""

    seen: list = []

    def __init__(self, target=None, daemon=None, **_kw):
        pass

    def start(self):
        type(self).seen.append(type(self).look())


@pytest.mark.parametrize(
    "route, flag",
    [
        ("/api/refresh", "_pipeline_running"),
        ("/api/refresh/snapshot", "_snapshot_running"),
        ("/api/refresh/smart", "_smart_refresh_running"),
        ("/api/settle", "_settle_running"),
        ("/api/match-record/refresh", "_match_record_running"),
    ],
)
def test_a_job_is_in_hand_before_its_thread_starts(dashboard, monkeypatch, route, flag):
    """The flag was set by the thread's first line, after the request that
    started it had been answered and let go: the process could end for new
    code in between, and a second click start a second job."""
    _ThreadThatLooks.seen = []
    _ThreadThatLooks.look = staticmethod(lambda: (getattr(dashboard, flag), dashboard._job_in_hand()))
    monkeypatch.setattr(dashboard.threading, "Thread", _ThreadThatLooks)
    answer = dashboard.app.test_client().post(route)
    assert answer.status_code == 200 and answer.get_json()["ok"] is True, answer.get_json()
    assert len(_ThreadThatLooks.seen) == 1
    running, in_hand = _ThreadThatLooks.seen[0]
    assert running is True and in_hand != ""


def test_a_dashboard_started_by_hand_is_never_ended_and_says_so_once(dashboard, caplog):
    ended, said = [], {}
    with caplog.at_level(logging.WARNING, logger=dashboard.log.name):
        for _ in range(3):
            assert (
                dashboard.code_watch_step(said, behind=["web/app.py"], restarts=False, end=lambda: ended.append(1))
                == "by_hand"
            )
    assert ended == []
    assert len([r for r in caplog.records if "restart it by hand" in r.getMessage()]) == 1


def test_the_chat_answer_is_streamed_in_hand():
    """The request that starts a chat answer ends before the answer does."""
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "web" / "advisor.py").read_text()
    assert 'mimetype="text/event-stream"' in src
    assert src.count("service_code.holding(generate())") == src.count('mimetype="text/event-stream"')


# ---------------------------------------------------------------------------
# The Telegram bot
# ---------------------------------------------------------------------------


@pytest.fixture
def bot(tmp_path, monkeypatch):
    import scripts.pipeline.telegram_bot as bot_module

    monkeypatch.setattr(bot_module, "_RESTART_OFFSET_FILE", tmp_path / "restart_offset.json")
    monkeypatch.setattr(bot_module, "_KEYBOARD_STATE_FILE", tmp_path / "keyboard.json")
    monkeypatch.setattr(bot_module, "_code_checked_at", 0.0)
    monkeypatch.setattr(bot_module, "_said_behind", "")
    monkeypatch.setattr(svc, "ending", lambda name, behind, now=None: svc.END)
    return bot_module


def test_the_bot_ends_for_new_code_only_when_launchd_starts_it_again(bot, monkeypatch):
    monkeypatch.setattr(svc, "report", lambda name, now=None: ["web/advisor.py"])
    monkeypatch.setattr(svc, "restarts_by_itself", lambda: False)
    assert bot._ends_for_new_code(now=T0) is False
    monkeypatch.setattr(svc, "restarts_by_itself", lambda: True)
    assert bot._ends_for_new_code(now=T0 + 10) is False, "asked again inside the minute: not looked at"
    assert bot._ends_for_new_code(now=T0 + svc.CHECK_EVERY_S) is True


def test_the_bot_on_the_code_on_disk_goes_on_and_a_failed_look_does_not_stop_it(bot, monkeypatch):
    monkeypatch.setattr(svc, "restarts_by_itself", lambda: True)
    monkeypatch.setattr(svc, "report", lambda name, now=None: [])
    assert bot._ends_for_new_code(now=T0) is False

    def broken(name, now=None):
        raise OSError("disk")

    monkeypatch.setattr(svc, "report", broken)
    assert bot._ends_for_new_code(now=T0 + 100) is False


def test_an_idle_bot_waiting_for_its_token_ends_for_new_code_too(bot, monkeypatch):
    monkeypatch.setattr(bot, "_get_env", lambda name: "")
    monkeypatch.setattr(bot, "_running", True)
    monkeypatch.setattr(bot.time, "sleep", lambda seconds: pytest.fail("it should have ended before waiting"))
    monkeypatch.setattr(bot, "_ends_for_new_code", lambda: True)
    assert bot.wait_for_credentials(recheck_s=60) is None


def test_the_place_in_the_queue_is_handed_over_once(bot):
    assert bot._handed_over_offset(now=T0) is None, "no handover: a first start, a crash, a reboot"
    bot._hand_over_offset(918273, now=T0)
    assert bot._handed_over_offset(now=T0 + 20) == 918273
    assert not bot._RESTART_OFFSET_FILE.exists()
    assert bot._handed_over_offset(now=T0 + 21) is None, "read once: a later start skips the queue as before"


def test_a_handover_from_a_bot_that_was_down_is_not_a_restart(bot):
    bot._hand_over_offset(918273, now=T0)
    assert bot._handed_over_offset(now=T0 + bot.RESTART_HANDOVER_S + 1) is None
    assert not bot._RESTART_OFFSET_FILE.exists(), "an old handover is removed, not kept for the start after"


@pytest.mark.parametrize(
    "content", ["{not json", '{"offset": "x", "at": 1}', '{"at": 1}', '{"offset": -5, "at": 1800000000}']
)
def test_a_handover_that_cannot_be_read_is_no_handover(bot, content):
    bot._RESTART_OFFSET_FILE.write_text(content)
    assert bot._handed_over_offset(now=T0) is None
    assert not bot._RESTART_OFFSET_FILE.exists()


class _Telegram:
    """Telegram's side of the bot's loop: a queue of updates, and what was asked."""

    def __init__(self, bot, monkeypatch, *, queued=(), latest=None):
        self.bot = bot
        self.queue = list(queued)       # update ids still to be handed out
        self.latest = latest            # the newest update Telegram holds when the bot starts
        self.asked: list[int] = []      # the offset of every getUpdates
        self.handled: list[int] = []    # update ids whose command ran
        self.sent: list[str] = []
        self.on_handle = {}             # update id -> something to do while it is handled
        self.end_after_polls = None
        self.handing_out: list[int] = []
        monkeypatch.setattr(bot, "_running", True)      # put back after a test that stops the bot
        monkeypatch.setattr(bot, "_acquire_lock", lambda: None)
        monkeypatch.setattr(bot, "_release_lock", lambda: None)
        monkeypatch.setattr(bot.signal, "signal", lambda *a: None)
        monkeypatch.setattr(bot, "wait_for_credentials", lambda: ("token", "77"))
        monkeypatch.setattr(bot, "_get_env", lambda name: "")
        monkeypatch.setattr(bot, "_register_commands", lambda token: None)
        monkeypatch.setattr(bot, "ConversationManager", lambda: object())
        monkeypatch.setattr(bot, "_extract_photo", lambda message, token: None)
        monkeypatch.setattr(bot, "_tg_send_message", lambda token, chat, text, **kw: self.sent.append(text) or True)
        monkeypatch.setattr(bot, "_tg_request", self.request)
        monkeypatch.setattr(bot, "_handle_start", self.handle)
        monkeypatch.setattr(bot, "_ends_for_new_code", self.ends)
        monkeypatch.setattr(bot.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(bot._rate_limiter, "allow", lambda: True)

    def request(self, token, method, params=None, timeout=None):
        assert method == "getUpdates", method
        offset = params["offset"]
        self.asked.append(offset)
        if offset == -1:
            return [{"update_id": self.latest}] if self.latest is not None else []
        self.queue = [u for u in self.queue if u >= offset]     # an offset confirms everything before it
        self.handing_out = self.queue[: params["limit"]]
        return [{"update_id": u, "message": {"chat": {"id": 77}, "text": "/start", "from": {}}}
                for u in self.handing_out]

    def handle(self):
        # the loop gives a handler no id: it is the next of the batch just handed out
        update = self.handing_out.pop(0)
        self.handled.append(update)
        todo = self.on_handle.get(update)
        if todo:
            todo()
        return f"answer to {update}"

    def ends(self):
        polls = len([o for o in self.asked if o != -1])
        return self.end_after_polls is not None and polls >= self.end_after_polls

    def run(self):
        self.bot.run_bot()


def test_a_bot_that_ends_for_new_code_hands_over_the_update_after_the_last_it_handled(bot, monkeypatch):
    tg = _Telegram(bot, monkeypatch, queued=[501, 502], latest=500)
    tg.end_after_polls = 1
    tg.run()
    assert tg.asked == [-1, 501], "no handover on file: it skipped what was queued before it started"
    assert tg.handled == [501, 502]
    assert json.loads(bot._RESTART_OFFSET_FILE.read_text())["offset"] == 503

    # the process launchd starts: it resumes there, skips nothing and answers nothing twice
    after = _Telegram(bot, monkeypatch, queued=[503], latest=503)
    after.end_after_polls = 1
    after.run()
    assert after.asked == [503], "it did not ask for the newest update to skip the queue"
    assert after.handled == [503]


def test_a_bot_that_starts_with_no_handover_still_skips_the_queue(bot, monkeypatch):
    """At most once: a command that took an action is never run again by a
    bot that crashed after it. Only a clean stop hands its place over."""
    tg = _Telegram(bot, monkeypatch, queued=[498, 499, 500, 501], latest=500)
    tg.end_after_polls = 1
    tg.run()
    assert tg.asked == [-1, 501]
    assert tg.handled == [501], "498 to 500 were sent to a bot that was down: not run now"


def test_a_command_that_raises_is_not_run_again_and_the_one_after_it_is_not_lost(bot, monkeypatch):
    tg = _Telegram(bot, monkeypatch, queued=[601, 602, 603], latest=600)

    def boom():
        raise RuntimeError("the handler broke")

    tg.on_handle[602] = boom
    tg.end_after_polls = 2
    tg.run()
    assert tg.asked == [-1, 601, 603], "the batch was cut at 602; the next poll asks from 603"
    assert tg.handled == [601, 602, 603]
    assert json.loads(bot._RESTART_OFFSET_FILE.read_text())["offset"] == 604


def test_a_bot_stopped_by_a_signal_hands_its_place_over_too(bot, monkeypatch):
    tg = _Telegram(bot, monkeypatch, queued=[701, 702], latest=700)
    tg.on_handle[701] = lambda: bot._signal_handler(15, None)   # launchd stops it while 701 is being answered
    tg.run()
    assert tg.handled == [701, 702], "the batch it had taken is finished"
    assert tg.asked == [-1, 701]
    assert json.loads(bot._RESTART_OFFSET_FILE.read_text())["offset"] == 703


# ---------------------------------------------------------------------------
# A restart that does not cure it is not tried again
# ---------------------------------------------------------------------------
# What ends a restart is that the next process began after the edit. When that
# does not hold (a module whose file never existed, a start time misread from
# the process table) ending again would start the service once a minute for
# ever: the kind of loop the bot's missing token once was, 1,440 lines a day.

def _as_process(monkeypatch, pid: int) -> None:
    monkeypatch.setattr(svc.os, "getpid", lambda: pid)


def _imports():
    return None


LATER = 30 + svc.SETTLE_S   # after T0: the edit of T0 + 30 has been still for SETTLE_S


def test_a_service_ends_once_for_a_file_and_not_again_for_the_same_file(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    _file(root, "web/app.py", T0 + 30)

    _as_process(monkeypatch, 100)
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER, imports=_imports) == svc.END
    assert svc.read_state("web-dashboard")["ended"] == {"at": T0 + LATER, "pid": 100, "for": {"web/app.py": T0 + 30}}

    _as_process(monkeypatch, 101)   # the process launchd started: behind the same file, as it still is
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER + 60, imports=_imports) == svc.NOT_CURED
    assert svc.read_state("web-dashboard")["not_cured"] is True
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER + 120, imports=_imports) == svc.NOT_CURED


def test_a_file_edited_again_is_a_new_reason_to_end(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    edited = _file(root, "web/app.py", T0 + 30)
    _as_process(monkeypatch, 100)
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER, imports=_imports) == svc.END
    _as_process(monkeypatch, 101)
    os.utime(edited, (T0 + LATER + 10, T0 + LATER + 10))
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + 2 * LATER, imports=_imports) == svc.END
    assert svc.read_state("web-dashboard")["not_cured"] is False


def test_another_file_is_a_new_reason_to_end(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    _file(root, "web/app.py", T0 + 30)
    _file(root, "web/advisor.py", T0 + 30)
    _as_process(monkeypatch, 100)
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER, imports=_imports) == svc.END
    _as_process(monkeypatch, 101)
    assert svc.ending("web-dashboard", ["web/advisor.py", "web/app.py"], now=T0 + LATER + 60,
                      imports=_imports) == svc.END


def test_a_module_whose_file_is_never_there_ends_the_service_once(tmp_path, monkeypatch):
    monkeypatch.setattr(svc, "ROOT", tmp_path / "repo")
    _as_process(monkeypatch, 100)
    assert svc.ending("live-loop", ["scripts/ghost.py"], now=T0 + 60, imports=_imports) == svc.END
    _as_process(monkeypatch, 101)
    assert svc.ending("live-loop", ["scripts/ghost.py"], now=T0 + 120, imports=_imports) == svc.NOT_CURED


def test_what_a_service_ended_for_survives_its_next_report(tmp_path, monkeypatch):
    """report() rewrites the file every minute: the ending must still be there
    when the next process asks whether it may end."""
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    edited = _file(root, "web/app.py", T0 + 30)
    modules = {"app": _module(edited)}
    _as_process(monkeypatch, 100)
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER, imports=_imports) == svc.END
    _as_process(monkeypatch, 101)
    # a start time misread as long ago: the new process finds itself behind the same file
    assert svc.report("web-dashboard", now=T0 + LATER + 60, started_at=T0, modules=modules) == ["web/app.py"]
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + LATER + 61, imports=_imports) == svc.NOT_CURED
    assert svc.report("web-dashboard", now=T0 + LATER + 120, started_at=T0, modules=modules) == ["web/app.py"]
    said = svc.read_state("web-dashboard")
    assert said["not_cured"] is True and said["ended"]["pid"] == 100


# ---------------------------------------------------------------------------
# A service does not end into a tree that is still being written or is broken
# ---------------------------------------------------------------------------
# Before a service ended itself, a tree that would not import could not touch
# it. Ending at the first idle minute after ANY write would start it on half
# an edit (and again when the formatter rewrote the file a second later), or
# on a syntax error: launchd starts that once a minute until somebody mends
# the file, and for those minutes there is no dashboard, no bot, no live loop.


def test_a_file_changed_a_moment_ago_may_still_be_being_written(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    _file(root, "web/app.py", T0 + 30)
    asked = []
    imports = lambda: asked.append(1)   # noqa: E731

    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + 31, imports=imports) == svc.SETTLING
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + 29 + svc.SETTLE_S, imports=imports) == svc.SETTLING
    assert asked == [] and svc.read_state("web-dashboard") is None, "nothing tried, nothing put on file"
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + 30 + svc.SETTLE_S, imports=imports) == svc.END


def test_the_newest_of_several_files_decides_and_a_file_that_is_gone_is_not_waited_for(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    _file(root, "web/app.py", T0)
    _file(root, "web/advisor.py", T0 + 500)
    files = ["web/advisor.py", "web/app.py", "web/removed.py"]
    assert svc.ending("web-dashboard", files, now=T0 + 520, imports=_imports) == svc.SETTLING
    assert svc.ending("web-dashboard", files, now=T0 + 500 + svc.SETTLE_S, imports=_imports) == svc.END


def _git(root, *args) -> None:
    import subprocess

    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",  # noqa: S607
                    "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def test_work_git_has_not_been_given_is_work_in_hand(tmp_path, _service_code_state_isolated):
    """A tree that imports is not a tree that is finished. On 2026-12-06 the
    bot was started on the first file of an edit of three and crashed on a
    name that file no longer had; the third was saved ten minutes later."""
    uncommitted = _service_code_state_isolated.uncommitted
    root = tmp_path / "repo"
    for rel in ("web/app.py", "web/advisor.py", "scripts/old.py"):
        _file(root, rel, T0)
    assert uncommitted(["web/app.py"], root=root) is None, "not a repository: git cannot be asked"
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "first")
    everything = ["scripts/new.py", "scripts/old.py", "web/advisor.py", "web/app.py"]
    assert uncommitted(everything, root=root) == []
    assert uncommitted([], root=root) == []

    (root / "web" / "app.py").write_text("x = 2\n")             # edited
    (root / "web" / "advisor.py").write_text("x = 3\n")
    _git(root, "add", "web/advisor.py")                          # staged is not committed
    (root / "scripts" / "old.py").unlink()                       # deleted
    _file(root, "scripts/new.py", T0)                            # new, never added
    assert uncommitted(everything, root=root) == everything
    assert uncommitted(["web/app.py"], root=root) == ["web/app.py"], "only the files that were asked about"

    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "second")
    assert uncommitted(everything, root=root) == []


def test_a_service_does_not_end_onto_work_in_hand_and_ends_once_it_is_committed(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    _file(root, "web/app.py", T0)
    _file(root, "web/advisor.py", T0)
    files = ["web/advisor.py", "web/app.py"]
    tried = []

    def imports():
        tried.append(1)

    now = T0 + 1000
    assert svc.ending("web-dashboard", files, now=now, imports=imports, pending=lambda f: ["web/app.py"]) == svc.UNCOMMITTED
    assert tried == [], "nothing is tried while the work is in hand"
    said = svc.read_state("web-dashboard")
    assert said["uncommitted"] == ["web/app.py"] and said.get("ended") is None
    assert svc.why_it_stays("web-dashboard", svc.UNCOMMITTED) == (
        "web/app.py is not committed: it ends by itself once the change is (or restart it by hand)")

    assert svc.ending("web-dashboard", files, now=now + 60, imports=imports, pending=lambda f: []) == svc.END
    said = svc.read_state("web-dashboard")
    assert said["uncommitted"] is None and said["ended"]["for"] == {"web/advisor.py": T0, "web/app.py": T0}


def test_a_machine_where_git_cannot_be_asked_still_restarts_its_services(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    _file(root, "web/app.py", T0)
    assert svc.ending("web-dashboard", ["web/app.py"], now=T0 + 1000, imports=_imports, pending=lambda f: None) == svc.END


def test_work_in_hand_is_kept_by_the_next_look_and_is_a_wait_until_it_was_forgotten(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    edited = _file(root, "web/app.py", T0 + 30)
    modules = {"app": _module(edited)}
    monkeypatch.setattr(svc, "restarts_by_itself", lambda: True)

    def the_other_two_are_current(at: float) -> None:
        for name in svc.SERVICES:
            if name != "web-dashboard":
                _say(name, checked_at=at)

    now = T0 + 1000
    svc.report("web-dashboard", now=now, started_at=T0, modules=modules)
    assert svc.ending("web-dashboard", ["web/app.py"], now=now, imports=_imports,
                      pending=lambda f: ["web/app.py"]) == svc.UNCOMMITTED
    svc.report("web-dashboard", now=now + 60, started_at=T0, modules=modules)   # report() rewrites the file
    assert svc.read_state("web-dashboard")["uncommitted"] == ["web/app.py"]

    the_other_two_are_current(now + 60)
    said = hc.check_services_run_the_code_on_disk(now=now + 90)
    assert said["status"] == "OK"
    assert said["waiting"] == ["the dashboard is behind the disk and restarts once web/app.py is committed"]

    late = now + hc.SERVICE_UNCOMMITTED_MAX_H * 3600 + 600
    svc.report("web-dashboard", now=late - 30, started_at=T0, modules=modules)
    the_other_two_are_current(late - 30)
    said = hc.check_services_run_the_code_on_disk(now=late)
    assert said["status"] == "WARNING"
    assert "web/app.py holds a change that is not committed. It restarts by itself once it is" in said["detail"]


def test_the_dashboard_waiting_for_a_commit_says_so_once_and_not_as_a_fault(dashboard, caplog):
    svc._write_state("web-dashboard", {"uncommitted": ["web/app.py"]})
    ended, said = [], {}
    with caplog.at_level(logging.INFO, logger=dashboard.log.name):
        for _ in range(3):
            assert dashboard.code_watch_step(said, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1),
                                             ending=lambda files: svc.UNCOMMITTED) == "uncommitted"
    assert ended == []
    lines = [(r.levelname, r.getMessage()) for r in caplog.records if "older than the disk" in r.getMessage()]
    assert lines == [("INFO", "The dashboard runs code older than the disk (web/app.py): web/app.py is not "
                              "committed: it ends by itself once the change is (or restart it by hand)")]


def test_code_that_does_not_import_keeps_the_service_up_and_is_put_on_file(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    edited = _file(root, "web/app.py", T0)
    tried = []

    def imports():
        tried.append(1)
        return "SyntaxError: invalid syntax"

    now = T0 + 1000
    assert svc.ending("web-dashboard", ["web/app.py"], now=now, imports=imports) == svc.BROKEN
    said = svc.read_state("web-dashboard")
    assert said["import_error"] == {"at": now, "for": {"web/app.py": T0}, "error": "SyntaxError: invalid syntax"}
    assert said.get("ended") is None, "it did not end: nothing says it did"

    # asked again every minute: the same files as they were are not tried again
    assert svc.ending("web-dashboard", ["web/app.py"], now=now + 60, imports=imports) == svc.BROKEN
    assert svc.ending("web-dashboard", ["web/app.py"], now=now + 120, imports=imports) == svc.BROKEN
    assert len(tried) == 1

    # until IMPORT_RECHECK_S has passed: the cure may be a file this process never loaded
    assert svc.ending("web-dashboard", ["web/app.py"], now=now + svc.IMPORT_RECHECK_S, imports=imports) == svc.BROKEN
    assert len(tried) == 2

    # or the file is mended: tried at once (it has been still for SETTLE_S), and the service ends
    os.utime(edited, (now + 700, now + 700))
    assert svc.ending("web-dashboard", ["web/app.py"], now=now + 700 + svc.SETTLE_S, imports=_imports) == svc.END
    said = svc.read_state("web-dashboard")
    assert said["import_error"] is None and said["ended"]["for"] == {"web/app.py": now + 700}


def test_an_import_error_is_kept_by_the_next_look_and_forgotten_when_the_service_is_current(tmp_path, monkeypatch):
    """report() rewrites the file every minute."""
    root = tmp_path / "repo"
    monkeypatch.setattr(svc, "ROOT", root)
    edited = _file(root, "web/app.py", T0 + 30)
    modules = {"app": _module(edited)}
    now = T0 + 1000
    svc.report("web-dashboard", now=now, started_at=T0, modules=modules)
    assert svc.ending("web-dashboard", ["web/app.py"], now=now, imports=lambda: "ImportError: no b") == svc.BROKEN
    svc.report("web-dashboard", now=now + 60, started_at=T0, modules=modules)
    assert svc.read_state("web-dashboard")["import_error"]["error"] == "ImportError: no b"
    assert svc.why_it_stays("web-dashboard", svc.BROKEN) == (
        "the code on disk does not import (ImportError: no b): it stays up on the code it loaded")
    svc.report("web-dashboard", now=now + 120, started_at=T0 + 100, modules=modules)    # a process started after the edit
    assert svc.read_state("web-dashboard")["import_error"] is None


def _package(root, name: str, body: str):
    pkg = root / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(body)
    return f"{name}.mod"


def test_the_import_check_is_a_new_interpreter_on_the_code_on_disk(tmp_path, _service_code_state_isolated):
    import_error = _service_code_state_isolated.import_error
    root = tmp_path / "repo"
    good = _package(root, "good", "x = 1\n")
    assert import_error([good], root=root) is None
    bad = _package(root, "bad", "def broken(:\n    pass\n")
    assert import_error([good, bad], root=root).startswith("SyntaxError")
    half = _package(root, "half", "from good import moved_away\n")       # an edit of two files, one of them saved
    assert import_error([half], root=root).startswith("ImportError: cannot import name 'moved_away'")
    assert import_error([], root=root) is None, "nothing of the repository loaded: nothing to try"


def test_an_import_check_that_does_not_finish_is_not_a_yes(tmp_path, _service_code_state_isolated):
    import_error = _service_code_state_isolated.import_error
    root = tmp_path / "repo"
    slow = _package(root, "slow", "import time\ntime.sleep(30)\n")
    assert import_error([slow], root=root, timeout=0.5) == "the import check did not finish in 0s"


def test_the_import_check_is_not_taken_for_a_job_of_launchd(tmp_path, monkeypatch, _service_code_state_isolated):
    import_error = _service_code_state_isolated.import_error
    root = tmp_path / "repo"
    monkeypatch.setenv("XPC_SERVICE_NAME", "com.seriea-pipeline.web-dashboard")
    says = _package(root, "says", "import os\nassert 'XPC_SERVICE_NAME' not in os.environ, 'the child thinks it is the service'\n"
                                  "assert os.environ.get('SERVICE_CODE_IMPORT_CHECK') == '1', 'nothing tells a module it is only being tried'\n")
    assert import_error([says], root=root) is None


def test_the_dashboard_starts_no_work_in_the_interpreter_that_only_tries_the_code(dashboard, monkeypatch):
    """Loading web.app starts the market-intel thread. In the import check it
    would recompute the analysis beside the real dashboard's thread and be cut
    off when the check ends."""
    monkeypatch.setattr(dashboard, "_in_test_process", lambda: False)
    monkeypatch.delenv("WERKZEUG_RUN_MAIN", raising=False)
    monkeypatch.delenv(svc.IMPORT_CHECK_ENV, raising=False)
    assert dashboard._starts_background_work() is True
    monkeypatch.setenv(svc.IMPORT_CHECK_ENV, "1")
    assert dashboard._starts_background_work() is False


def test_what_is_tried_is_what_the_process_loaded_named_by_its_path(tmp_path):
    root = tmp_path / "repo"
    started_as = _file(root, "web/app.py", T0)                  # python web/app.py
    lazy = _file(root, "scripts/betting/picks.py", T0)          # loaded inside a function: the entry would not reach it
    gone = _file(root, "scripts/old.py", T0)
    gone.unlink()
    modules = {
        "__main__": _module(started_as),
        "__mp_main__": _module(started_as),                     # multiprocessing's second name for the same module
        "web.advisor": _module(_file(root, "web/advisor.py", T0)),
        "web": _module(_file(root, "web/__init__.py", T0)),
        "picks": _module(lazy),                                 # imported under a short name from a script's folder
        "scripts.old": _module(gone),
        "flask.app": _module(_file(root, ".venv/lib/python3.13/site-packages/flask/app.py", T0)),
        "thing": _module(_file(tmp_path, "other/thing.py", T0)),
        "odd": _module(_file(root, "scripts/one-shot.py", T0)),  # not a name an import statement can say
        "builtin": types.SimpleNamespace(),
    }
    assert svc.modules_to_import(modules, root=root) == ["scripts.betting.picks", "web", "web.advisor", "web.app"]


def test_everything_this_process_would_ask_a_new_interpreter_for_is_a_file_of_the_repository():
    """The check ran on stand-in modules only, and the dashboard asked a new
    interpreter for '__mp_main__' on its first real try."""
    names = svc.modules_to_import()
    assert "scripts.utils.service_code" in names and "tests.test_service_code" in names
    for name in names:
        path = svc.ROOT.joinpath(*name.split("."))
        assert path.with_suffix(".py").exists() or (path / "__init__.py").exists(), name
    assert not [name for name in names if "__main__" in name or name.startswith(("_pytest", "flask"))]


def test_the_services_own_modules_import_in_a_new_interpreter(_service_code_state_isolated):
    """The real check on real modules: the three entry modules, as a new
    process of each service would load them."""
    entries = ["scripts.data.live_monitor", "scripts.pipeline.telegram_bot", "scripts.utils.service_code"]
    assert _service_code_state_isolated.import_error(entries) is None


def test_code_on_disk_that_does_not_import_is_named_at_once():
    now = T0 + 5000
    _all_current(now)
    _say("telegram-bot", checked_at=now - 20, behind=["web/advisor.py"], behind_since=now - 120)
    state = json.loads(svc.state_path("telegram-bot").read_text())
    state["import_error"] = {"at": now - 60, "for": {"web/advisor.py": 1.0}, "error": "SyntaxError: invalid syntax"}
    svc.state_path("telegram-bot").write_text(json.dumps(state))
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said["status"] == "WARNING"
    assert ("the Telegram bot (pid 4242) runs code older than the disk (web/advisor.py) and stays up on it: "
            "the code on disk does not import (SyntaxError: invalid syntax)") in said["detail"]


def test_a_restart_that_did_not_cure_it_is_named_at_once():
    now = T0 + 5000
    _all_current(now)
    _say("web-dashboard", checked_at=now - 20, behind=["web/app.py"], behind_since=now - 60)
    state = json.loads(svc.state_path("web-dashboard").read_text())
    state["not_cured"] = True
    svc.state_path("web-dashboard").write_text(json.dumps(state))
    said = hc.check_services_run_the_code_on_disk(now=now)
    assert said["status"] == "WARNING"
    assert "the dashboard (pid 4242) ended itself for web/app.py and is behind the same files after the restart" in said["detail"]


def test_the_dashboard_does_not_end_again_for_what_a_restart_did_not_cure(dashboard, caplog):
    ended, said = [], {}
    with caplog.at_level(logging.WARNING, logger=dashboard.log.name):
        for _ in range(3):
            assert dashboard.code_watch_step(said, behind=["web/app.py"], restarts=True, end=lambda: ended.append(1),
                                             ending=lambda files: svc.NOT_CURED) == "not_cured"
    assert ended == []
    assert len([r for r in caplog.records if "a restart did not cure it" in r.getMessage()]) == 1


def test_the_bot_does_not_end_again_for_what_a_restart_did_not_cure(bot, monkeypatch, caplog):
    monkeypatch.setattr(svc, "report", lambda name, now=None: ["web/advisor.py"])
    monkeypatch.setattr(svc, "restarts_by_itself", lambda: True)
    monkeypatch.setattr(svc, "ending", lambda name, behind, now=None: svc.NOT_CURED)
    with caplog.at_level(logging.WARNING, logger=bot.log.name):
        assert bot._ends_for_new_code(now=T0) is False
        assert bot._ends_for_new_code(now=T0 + 100) is False
    assert len([r for r in caplog.records if "a restart did not cure it: it stays up" in r.getMessage()]) == 1
