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
    assert not live_monitor._get_footballdata_key(), "FOOTBALLDATA_KEY read from this machine's .env"
    assert not odds_fetcher.API_KEY, "the odds fetcher was imported holding this machine's key"


def test_a_name_in_the_environment_is_the_answer_and_the_file_is_read_without_one(monkeypatch, tmp_path):
    """The rule the blanking stands on, for the readers that open `.env` themselves:
    a name that is IN the environment wins, also when it is empty; with no such name
    the file is still read (launchd hands a job no credentials)."""
    from scripts.data import live_monitor
    from scripts.pipeline import notify, telegram_bot

    (tmp_path / ".env").write_text(
        "# comment\nTELEGRAM_BOT_TOKEN=from-the-file\nFOOTBALLDATA_KEY=from-the-file\n"
    )
    monkeypatch.setattr(notify, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(telegram_bot, "PROJECT_ROOT", tmp_path)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    assert notify._load_env_key("TELEGRAM_BOT_TOKEN") == ""
    assert telegram_bot._get_env("TELEGRAM_BOT_TOKEN") == ""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "from-the-environment")
    assert notify._load_env_key("TELEGRAM_BOT_TOKEN") == "from-the-environment"
    assert telegram_bot._get_env("TELEGRAM_BOT_TOKEN") == "from-the-environment"
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN")
    assert notify._load_env_key("TELEGRAM_BOT_TOKEN") == "from-the-file"
    assert telegram_bot._get_env("TELEGRAM_BOT_TOKEN") == "from-the-file"

    # the live monitor's reader finds the repository from its own path: only the
    # environment half can be shown without the machine's file
    monkeypatch.setenv("FOOTBALLDATA_KEY", "")
    assert live_monitor._get_footballdata_key() == ""
    monkeypatch.setenv("FOOTBALLDATA_KEY", "from-the-environment")
    assert live_monitor._get_footballdata_key() == "from-the-environment"
