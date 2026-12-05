"""The suite's network guard (tests/conftest.py::_no_real_network)."""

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
