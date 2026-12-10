"""The dashboard answers this machine and the owner's Tailscale devices only."""

from __future__ import annotations

import pytest

import web.app as W


@pytest.mark.parametrize(
    "addr",
    ["127.0.0.1", "::1", "100.126.157.100", "100.125.77.37", "fd7a:115c:a1e0::5e37:9d65", "::ffff:100.94.136.29"],
)
def test_loopback_and_tailscale_are_let_in(addr: str) -> None:
    assert W.client_allowed(addr)


@pytest.mark.parametrize("addr", ["192.168.4.20", "10.0.0.5", "131.94.1.1", "8.8.8.8", "", None, "not-an-ip"])
def test_the_wifi_and_the_internet_are_refused(addr: str | None) -> None:
    assert not W.client_allowed(addr)


def test_a_request_from_the_home_wifi_gets_403_and_a_tailscale_one_does_not() -> None:
    with W.app.test_client() as client:
        refused = client.get("/api/scheduler/status", environ_base={"REMOTE_ADDR": "192.168.4.20"})
        assert refused.status_code == 403
        allowed = client.get("/api/scheduler/status", environ_base={"REMOTE_ADDR": "100.125.77.37"})
        assert allowed.status_code != 403
