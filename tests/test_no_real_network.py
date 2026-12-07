"""The suite's network guard (tests/conftest.py::_no_real_network), and its twin:
no test sees this machine's credentials."""

import os
import socket
import urllib.request

import pytest


def test_a_fetch_is_refused_and_remembered(_no_real_network):
    """Refused where it is made, and kept for the failure at the end of the
    test: code under test usually catches the refusal."""
    with pytest.raises(OSError, match="tests may not open the network"):
        urllib.request.urlopen("http://example.invalid/forecast", timeout=1)  # noqa: S310
    assert _no_real_network and "example.invalid" in _no_real_network[0]
    _no_real_network.clear()  # this test asked on purpose


def test_curl_cffi_is_refused_too(_no_real_network):
    cffi = pytest.importorskip("curl_cffi.requests")
    with pytest.raises(OSError, match="tests may not open the network"):
        cffi.get("https://example.invalid/scoreboard", timeout=1)
    assert _no_real_network == ["curl_cffi GET https://example.invalid/scoreboard"]
    _no_real_network.clear()


def test_this_machine_is_still_reachable(_no_real_network):
    """A test server on the loopback is not the network."""
    server = socket.socket()
    try:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        client = socket.create_connection(server.getsockname(), timeout=2)
        client.close()
    finally:
        server.close()
    assert _no_real_network == []



# ---------------------------------------------------------------------------
# No test sees this machine's credentials (tests/conftest.py, top)
# ---------------------------------------------------------------------------
# Found 2026-12-07, the day the keys came back to this machine: with ODDS_API_KEY in
# `.env`, two scheduler tests asked the Odds API for its event list and the suite went
# red, after months of passing on a machine with no key. Every assertion below names a
# credential and never shows its value: a plain `assert reader(name) == ""` would print
# the key in the failure.


def test_no_test_sees_this_machines_credentials():
    from scripts.data import live_monitor, odds_fetcher
    from scripts.pipeline import notify, telegram_bot
    from tests.conftest import CREDENTIAL_NAMES

    documented = {
        "ODDS_API_KEY",
        "APIFOOTBALL_KEY",
        "FOOTBALLDATA_KEY",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "ANTHROPIC_API_KEY",
    }
    assert documented <= set(CREDENTIAL_NAMES), sorted(documented - set(CREDENTIAL_NAMES))

    in_the_environment = sorted(name for name in CREDENTIAL_NAMES if os.environ.get(name))
    assert not in_the_environment, f"set in a test's environment: {in_the_environment}"

    through_a_file_reader = sorted(
        name for name in CREDENTIAL_NAMES if notify._load_env_key(name) or telegram_bot._get_env(name)
    )
    assert not through_a_file_reader, f"read from this machine's .env: {through_a_file_reader}"
    # A message does not hide the value: `assert not reader(), "..."` still prints what
    # the reader returned when it fails, and that is the key. Ask for a bool first.
    football_data_key_read = bool(live_monitor._get_footballdata_key())
    assert not football_data_key_read, "FOOTBALLDATA_KEY read from this machine's .env"
    odds_key_held = bool(odds_fetcher.API_KEY)
    assert not odds_key_held, "the odds fetcher was imported holding this machine's key"


def test_a_key_typed_in_later_is_found_and_a_test_never_reads_the_file(monkeypatch, tmp_path):
    """`config.settings.env_value`, the one rule of the three readers a long-lived
    process asks (notify, the bot, the live loop): a value in the environment wins;
    with none, or an EMPTY one, the file is read as it stands now; never in a test.

    For one day an empty name in the environment was the answer. python-dotenv leaves
    exactly that for `NAME=` with nothing typed after it, so a dashboard started on a
    `.env` of empty assignments said "not configured" for a token filled in later."""
    import config.settings as settings
    from scripts.data import live_monitor
    from scripts.pipeline import notify, telegram_bot

    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nTELEGRAM_BOT_TOKEN=\nexport FOOTBALLDATA_KEY=\"from-the-file\"\n")
    monkeypatch.setattr(settings, "ENV_FILE", env_file)

    # in a test process: the name the suite blanked stays blank, and so does no name
    monkeypatch.setenv("FOOTBALLDATA_KEY", "")
    assert live_monitor._get_footballdata_key() == ""
    monkeypatch.delenv("FOOTBALLDATA_KEY")
    assert live_monitor._get_footballdata_key() == ""
    assert settings.env_value("FOOTBALLDATA_KEY") == ""

    # what a service is: not a test (the file is the one in tmp_path from here on)
    monkeypatch.setattr(settings, "in_test_process", lambda: False)
    assert live_monitor._get_footballdata_key() == "from-the-file"
    monkeypatch.setenv("FOOTBALLDATA_KEY", "")
    assert live_monitor._get_footballdata_key() == "from-the-file"
    monkeypatch.setenv("FOOTBALLDATA_KEY", "from-the-environment")
    assert live_monitor._get_footballdata_key() == "from-the-environment"

    # the dashboard's case: started on `TELEGRAM_BOT_TOKEN=`, the token typed in afterwards
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    assert notify._load_env_key("TELEGRAM_BOT_TOKEN") == ""
    assert telegram_bot._get_env("TELEGRAM_BOT_TOKEN") == ""
    env_file.write_text("TELEGRAM_BOT_TOKEN=an-old-one\nTELEGRAM_BOT_TOKEN='typed-in-later'\n")
    assert notify._load_env_key("TELEGRAM_BOT_TOKEN") == "typed-in-later"
    assert telegram_bot._get_env("TELEGRAM_BOT_TOKEN") == "typed-in-later"

    # no file at all is no key, not an error
    env_file.unlink()
    assert notify._load_env_key("TELEGRAM_BOT_TOKEN") == ""


def test_a_child_of_the_suite_is_a_test_process_whatever_it_was_started_without():
    """`env_value` reads `.env` for a name that is empty in the environment, except in a
    test process. A child knows it is one by PYTEST_CURRENT_TEST, which is not in a
    child started outside a test body, or by a test that took it out of the environment
    it hands on: that child was a service with every name blanked, and was handed this
    machine's keys from the file. The run's own marker is set by conftest.py before any
    project module is imported, and every child inherits it."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    import config.settings as settings

    env = {name: value for name, value in os.environ.items() if name != "PYTEST_CURRENT_TEST"}
    assert env.get(settings.TEST_RUN_ENV), "tests/conftest.py no longer marks the run"
    child = subprocess.run(  # noqa: S603 (this interpreter, a line of our own)
        [
            sys.executable,
            "-c",
            "import sys; from config.settings import in_test_process; "
            "assert 'pytest' not in sys.modules; print(in_test_process())",
        ],
        env=env,
        cwd=Path(settings.__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert child.stdout.strip() == "True", child.stderr[-400:]
