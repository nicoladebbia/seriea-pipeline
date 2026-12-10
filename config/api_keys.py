"""The Odds API key, from the environment (.env is loaded on import).

Every other key is read where it is used, by its name in .env.example
(TELEGRAM_BOT_TOKEN, FOOTBALLDATA_KEY, ...). This module held a getter for
each until 2026-12-05; none had a caller and one read a name
(FOOTBALLDATA_API_KEY) that no .env ever carried.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

def get_odds_api_key() -> str:
    """The Odds API key. The plan size is config.settings.ODDS_API_MONTHLY_CREDITS."""
    return os.environ.get("ODDS_API_KEY", "")
