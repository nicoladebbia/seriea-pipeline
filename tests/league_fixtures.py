"""Helpers for tests that need a league other than Serie A to be ACTIVE.

``config.leagues.ACTIVE_LEAGUES`` is Serie A only as shipped, and it is imported
BY VALUE all over the tree (``from config.leagues import ACTIVE_LEAGUES``).
``monkeypatch.setattr("config.leagues.ACTIVE_LEAGUES", [...])`` rebinds the name
in ONE module and every other importer keeps the old list — a test written that
way passes or fails depending on which module it happens to reach. These helpers
mutate the one list object in place, so every importer sees the change, and
restore it afterwards.

Import the fixture into the test module that needs it::

    from tests.league_fixtures import epl_active  # noqa: F401

or switch inside one test, to assert both states on the same inputs::

    with active_leagues("serie_a", "premier_league"):
        ...
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from config import leagues


@contextmanager
def active_leagues(*keys: str) -> Iterator[list[str]]:
    """Make exactly ``keys`` the active leagues for the duration of the block."""
    before = list(leagues.ACTIVE_LEAGUES)
    leagues.ACTIVE_LEAGUES[:] = list(keys)
    try:
        yield leagues.ACTIVE_LEAGUES
    finally:
        leagues.ACTIVE_LEAGUES[:] = before


@pytest.fixture
def epl_active() -> Iterator[list[str]]:
    """Serie A + Premier League, the two-league system the EPL code was written for."""
    with active_leagues("serie_a", "premier_league") as active:
        yield active
