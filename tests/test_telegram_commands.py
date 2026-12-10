"""The command registry and the router must name the same set.

Until 2026-09-07 three hand-maintained lists described the bot's surface and
all three disagreed: the router dispatched ~27 commands, `_MENU_COMMANDS`
registered 12, `/help` listed ~22. `/record` was in the ☰ menu but missing
from `/help`; `/match`, `/fill`, `/league`, `/parlays`, `/summary` and
`/clear` were reachable but advertised nowhere.

`_COMMANDS` is now the single definition and `/help` + `_MENU_COMMANDS` are
derived from it. This file is what keeps it honest: it parses the router's own
dispatch branches out of the source and asserts set equality. Add a command to
the router without registering it (or vice versa) and this fails.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from scripts.pipeline import telegram_bot as TB

BOT_SRC = Path(TB.__file__).read_text(encoding="utf-8")


def _router_commands() -> set[str]:
    """Every command name the dispatch chain compares `cmd` against.

    Matches the three shapes the router actually uses:
        cmd == "/live"
        cmd in ("/sfide", "/h2h")
        cmd.startswith("/player")
    """
    # NOTE: the character class MUST allow digits — `/h2h` is a real alias and
    # an `[a-z]+` class silently misses it, which is how the first run of this
    # file "found" a registered-but-unreachable command that was reachable all
    # along. A name-shaped signal is a hypothesis about content.
    cmd_re = r"(/[a-z0-9_]+)"
    names: set[str] = set()
    for m in re.finditer(r'cmd\s*==\s*"' + cmd_re + r'"', BOT_SRC):
        names.add(m.group(1))
    for m in re.finditer(r'cmd\s+in\s+\(([^)]*)\)', BOT_SRC):
        names.update(re.findall(r'"' + cmd_re + r'"', m.group(1)))
    for m in re.finditer(r'cmd\.startswith\("' + cmd_re + r'"\)', BOT_SRC):
        names.add(m.group(1))
    return {n.lstrip("/") for n in names}


def test_the_router_parser_actually_finds_commands():
    """Guard the guard: a regex that matches nothing would make every
    assertion below vacuously pass."""
    found = _router_commands()
    assert len(found) >= 20, f"router parser found only {found} — regex is broken"
    # Known-present anchors, one per dispatch shape.
    assert "live" in found       # cmd == "/live"
    assert "sfide" in found      # cmd in ("/sfide", "/h2h")
    assert "h2h" in found        # ...and the digit-bearing alias next to it
    assert "player" in found     # cmd.startswith("/player")


def test_every_registered_command_is_reachable_in_the_router():
    missing = sorted(TB.ALL_COMMAND_NAMES - _router_commands())
    assert not missing, (
        f"registered but the router never dispatches them: {missing} — "
        "either add a branch or drop them from _COMMANDS"
    )


def test_every_router_command_is_registered():
    unregistered = sorted(_router_commands() - TB.ALL_COMMAND_NAMES)
    assert not unregistered, (
        f"reachable but undocumented: {unregistered} — add them to _COMMANDS "
        "(in_menu=False is fine) so /help lists them"
    )


def test_menu_is_derived_and_within_telegram_limits():
    menu = TB._MENU_COMMANDS
    assert menu, "the ☰ menu must not be empty"
    assert len(menu) <= 100, "Telegram setMyCommands accepts at most 100"
    for entry in menu:
        assert set(entry) == {"command", "description"}
        assert entry["description"], f"/{entry['command']} has a blank menu label"
        assert not entry["command"].startswith("/"), "setMyCommands wants bare names"
        assert entry["command"] in TB.ALL_COMMAND_NAMES


def test_help_lists_every_fanta_and_betting_command():
    """The /record regression: in the menu, absent from /help."""
    help_text = TB._handle_help()
    for c in TB._COMMANDS:
        if c["group"] in (TB._GROUP_FANTA, TB._GROUP_BETTING):
            assert f"/{c['command']}" in help_text, (
                f"/{c['command']} is registered but /help does not mention it"
            )


def test_help_mentions_record_specifically():
    """A true-positive anchor: this is the command that was actually missing,
    so a refactor that silently empties the loop above is caught here."""
    assert "/record" in TB._handle_help()


@pytest.mark.parametrize("field", ["command", "help", "group"])
def test_registry_rows_are_complete(field):
    for c in TB._COMMANDS:
        assert c.get(field), f"{c.get('command', '?')} is missing '{field}'"


def test_no_duplicate_command_names():
    seen: list[str] = []
    for c in TB._COMMANDS:
        seen.append(c["command"])
        seen.extend(c.get("aliases", []))
    dupes = {n for n in seen if seen.count(n) > 1}
    assert not dupes, f"a name is claimed twice: {sorted(dupes)}"


def test_every_registered_command_appears_in_help():
    """The registry killed the drift between the router and the ☰ menu, but
    `_handle_help` still ended with two HAND-TYPED lines two lines below the
    loop that derives the rest — and the Legacy one listed 8 of 11 commands
    (/leg, /deposit, /cancel were missing). Both lines are derived now.

    `/help` is exempt from its own output.
    """
    import re

    from scripts.pipeline.telegram_bot import _COMMANDS, _handle_help

    rendered = re.sub(r"<[^>]+>", "", _handle_help())
    missing = [c["command"] for c in _COMMANDS
               if c["command"] != "help" and f"/{c['command']}" not in rendered]
    assert not missing, f"reachable but undocumented in /help: {missing}"


def test_help_lists_no_command_the_router_cannot_dispatch():
    """The other direction: /help must not advertise a dead command."""
    import re

    from scripts.pipeline.telegram_bot import ALL_COMMAND_NAMES, _handle_help

    rendered = re.sub(r"<[^>]+>", "", _handle_help())
    # Only the command tokens, not prose containing a slash.
    advertised = {m.group(1) for m in re.finditer(r"(?:^|[\s(])/([a-z0-9_]+)", rendered)}
    unknown = advertised - ALL_COMMAND_NAMES
    assert not unknown, f"/help advertises commands with no handler: {sorted(unknown)}"


# --- starting without credentials ---------------------------------------------

def test_the_bot_waits_for_its_token_instead_of_exiting(monkeypatch, caplog):
    """KeepAlive + sys.exit(1) on a missing token was a restart every minute for
    as long as .env lacked the line. The bot idles, says once what is missing,
    and starts by itself when the lines appear."""
    import logging

    import scripts.pipeline.telegram_bot as bot

    env: dict[str, str] = {}
    sleeps: list[float] = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 5:                      # the user adds the two lines while the bot waits
            env.update({"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "42"})

    monkeypatch.setattr(bot, "_get_env", lambda name: env.get(name, ""))
    monkeypatch.setattr(bot.time, "sleep", fake_sleep)
    monkeypatch.setattr(bot, "_running", True)
    with caplog.at_level(logging.WARNING, logger=bot.log.name):
        assert bot.wait_for_credentials(recheck_s=2) == ("123:abc", "42")
    said = [r.getMessage() for r in caplog.records if "not set in .env" in r.getMessage()]
    assert said == ["TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID not set in .env: the bot is idle and looks again every 2s"]
    assert len(sleeps) >= 5 and max(sleeps) <= 1.0     # short steps, so a stop is honoured within a second


def test_a_stop_while_waiting_ends_the_wait(monkeypatch):
    import scripts.pipeline.telegram_bot as bot

    monkeypatch.setattr(bot, "_get_env", lambda name: "")
    monkeypatch.setattr(bot, "_running", True)
    monkeypatch.setattr(bot.time, "sleep", lambda seconds: setattr(bot, "_running", False))
    assert bot.wait_for_credentials(recheck_s=60) is None


def test_only_the_chat_id_missing_is_named_alone(monkeypatch, caplog):
    import logging

    import scripts.pipeline.telegram_bot as bot

    monkeypatch.setattr(bot, "_get_env", lambda name: "123:abc" if name == "TELEGRAM_BOT_TOKEN" else "")
    monkeypatch.setattr(bot, "_running", True)
    monkeypatch.setattr(bot.time, "sleep", lambda seconds: setattr(bot, "_running", False))
    with caplog.at_level(logging.WARNING, logger=bot.log.name):
        assert bot.wait_for_credentials() is None
    assert any(r.getMessage().startswith("TELEGRAM_CHAT_ID not set in .env") for r in caplog.records)


# ---------------------------------------------------------------------------
# The keyboard under the typing field
# ---------------------------------------------------------------------------
# Until 2026-12-07 the six buttons were a table typed beside the registry (two
# under the same icon, "Bets" under the icon the menu gives the bankroll) and
# the grid went out with EVERY answer: it opened under each one, hid when a
# button was tapped and opened again with the reply. A button is its command
# now, and the chat is sent the keyboard once per layout.

TELEGRAM_BUTTON_STYLES = {"primary", "success", "danger"}  # Bot API, KeyboardButton.style


def _buttons() -> list[dict]:
    return [button for row in TB._reply_keyboard()["keyboard"] for button in row]


def test_every_button_is_a_registered_command_under_the_menus_own_icon():
    menu_icon = {c["command"]: c["menu"].split(" ", 1)[0] for c in TB._COMMANDS if c["menu"]}
    on_keyboard = [command for row in TB._KEYBOARD_ROWS for command in row]
    assert len(on_keyboard) == len(set(on_keyboard)), "a command sits on the keyboard once"
    assert [b["text"] for b in _buttons()] == [TB._button_label(c) for c in on_keyboard]
    for command in on_keyboard:
        assert command in menu_icon, f"/{command} is on the keyboard and has no menu line to take its icon from"
        icon, name = TB._button_label(command).split(" ")
        assert icon == menu_icon[command] and name.lower() == command
    icons = [b["text"].split(" ")[0] for b in _buttons()]
    assert len(icons) == len(set(icons)), f"two buttons under one icon: {icons}"


def test_the_keyboard_is_one_telegram_takes():
    markup = TB._reply_keyboard()
    assert 1 <= len(markup["input_field_placeholder"]) <= 64
    assert all(1 <= len(row) <= 4 for row in markup["keyboard"]) and len(markup["keyboard"]) <= 2
    assert all(b.get("style", "primary") in TELEGRAM_BUTTON_STYLES for b in _buttons())
    assert sum("style" in b for b in _buttons()) <= 1, "one button in colour: the place to start"
    # it neither hides at a tap (and comes back with the reply) nor is forced open
    assert markup["one_time_keyboard"] is False and markup["is_persistent"] is False
    assert markup["resize_keyboard"] is True


@pytest.mark.parametrize(
    ("tapped", "command"),
    [
        ("📅 Today", "/today"),
        ("⚽ XI", "/xi"),
        ("📸 Formazioni", "/formazioni"),
        # buttons of the layouts before this one: a phone shows them until the new keyboard arrives
        ("💰 Bets", "/bets"),
        ("⚽ Today", "/today"),
        ("📊 Bankroll", "/bankroll"),
        ("🎯 Match", "/match"),
        ("📋 Summary", "/summary"),
        ("📊 Record", "/record"),
    ],
)
def test_a_tapped_button_is_its_command_whichever_layout_it_came_from(tapped, command):
    assert TB._command_of_button(tapped) == command


@pytest.mark.parametrize(
    "typed",
    [
        "How is inter doing ?",
        "Live",  # a word, not a button: the model answers it
        "⚽ is Inter good",
        "🎰 Parlays",  # no such command
        "1 today",
        "⚽",
        "",
        # a mark and a command's name, typed: the first reading took any of these for a tap
        "- clear",  # ... and emptied the conversation
        "? help",
        "→ match",
        "• live",
        "⚽ live",  # a button writes its name with a capital
    ],
)
def test_a_typed_message_is_not_a_button(typed):
    assert TB._command_of_button(typed) is None


def test_every_button_reaches_a_branch_of_the_router():
    router = _router_commands()
    for button in _buttons():
        assert (TB._command_of_button(button["text"]) or "").lstrip("/") in router


@pytest.fixture
def keyboard_file(tmp_path, monkeypatch):
    monkeypatch.setattr(TB, "_KEYBOARD_STATE_FILE", tmp_path / "keyboard.json")
    return tmp_path / "keyboard.json"


def test_a_chat_is_sent_the_keyboard_once_per_layout(keyboard_file, monkeypatch):
    first = TB._keyboard_to_send("77")
    assert first == TB._reply_keyboard(), "a chat that never had it is sent it"
    assert TB._keyboard_to_send("77") == first, "not kept until Telegram took the message"
    TB._keyboard_was_sent("77", first)
    assert TB._keyboard_to_send("77") is None, "sent again, it would open under every answer"
    assert TB._keyboard_to_send("77", asked_for=True) == first, "/start and /help bring it back"
    assert TB._keyboard_to_send("78") == first, "another chat has not been sent it"

    # a change to a button, a row or the hint is another layout
    monkeypatch.setattr(TB, "_KEYBOARD_PLACEHOLDER", "Ask anything")
    changed = TB._keyboard_to_send("77")
    assert changed is not None and changed["input_field_placeholder"] == "Ask anything"


@pytest.mark.parametrize("content", ["{not json", "[]", '{"77": "another layout"}'])
def test_a_state_file_that_cannot_vouch_for_the_layout_sends_the_keyboard(keyboard_file, content):
    keyboard_file.write_text(content)
    assert TB._keyboard_to_send("77") == TB._reply_keyboard()


def test_a_state_file_that_cannot_be_written_costs_no_answer(keyboard_file, monkeypatch, caplog):
    def refused(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(TB, "atomic_write_json", refused)
    TB._keyboard_was_sent("77", TB._reply_keyboard())
    assert "Keyboard layout not kept" in caplog.text
    assert TB._keyboard_to_send("77") is not None


def test_the_loop_sends_the_keyboard_with_the_first_answer_and_not_with_the_next(tmp_path, monkeypatch):
    """Driven through `run_bot` against a stand-in Telegram: the keyboard goes
    with the first answer, not with the second, again when asked for (/help),
    and a message Telegram refused does not count as the chat having it."""
    from tests import test_service_code as loop

    monkeypatch.setattr(TB, "_RESTART_OFFSET_FILE", tmp_path / "restart_offset.json")
    monkeypatch.setattr(TB, "_KEYBOARD_STATE_FILE", tmp_path / "keyboard.json")
    monkeypatch.setattr(TB, "_code_checked_at", 0.0)
    monkeypatch.setattr(TB, "_said_behind", "")
    monkeypatch.setattr(TB, "_handle_record", lambda: "the record")
    typed = ["/record", "/record", "/record", "/help", "📊 Record"]
    telegram = loop._Telegram(TB, monkeypatch, queued=list(range(501, 501 + len(typed))), latest=500)
    telegram.end_after_polls = 1

    def updates(token, method, params=None, timeout=None):
        handed = telegram.request(token, method, params, timeout)
        for update in handed:
            if "message" in update:
                update["message"]["text"] = typed[update["update_id"] - 501]
        return handed

    sent: list[tuple[str, dict | None]] = []
    took = iter([False, True, True, True, True])  # Telegram refuses the first message

    def send(token, chat, text, reply_markup=None, **kw):
        sent.append((text, reply_markup))
        return next(took)

    monkeypatch.setattr(TB, "_tg_request", updates)
    monkeypatch.setattr(TB, "_tg_send_message", send)
    telegram.run()

    keyboard = TB._reply_keyboard()
    assert [text for text, _ in sent] == ["the record", "the record", "the record", TB._handle_help(), "the record"]
    assert [markup for _, markup in sent] == [keyboard, keyboard, None, keyboard, None], (
        "refused, sent, not again, asked for with /help, not again (and the tapped button ran its command)"
    )
