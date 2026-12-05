"""Scrape player market values and transfer data from Transfermarkt.

Uses the transfermarkt-datasets project (dcaribou/transfermarkt-datasets)
which publishes cleaned CSV/Parquet data on Kaggle. We download the
pre-built datasets rather than scraping Transfermarkt directly, since:
  1. No API key needed
  2. Data is already cleaned and structured
  3. Covers all major leagues including Serie A

Datasets:
  - players.csv: player profiles (name, DOB, position, foot, height, citizenship)
  - player_valuations.csv: historical market values per player over time
  - transfers.csv: all transfers with fee, clubs, dates
  - clubs.csv: club profiles
  - appearances.csv: player appearances per game

Kaggle dataset: https://www.kaggle.com/datasets/davidcariboo/player-scores
Direct download: https://github.com/dcaribou/transfermarkt-datasets

Since the automated updates are currently paused on that repo, we also
provide a direct Transfermarkt HTML scraper as fallback.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup

from config.settings import DATA_DIR, HEADERS, atomic_write_parquet, get_current_season

log = logging.getLogger(__name__)

TM_DIR = DATA_DIR / "external" / "transfermarkt"
SERIE_A_TM_ID = "IT1"  # Transfermarkt competition code for Serie A

# Transfermarkt base
TM_BASE = "https://www.transfermarkt.com"

# Per-league Transfermarkt team IDs: canonical_name -> (slug, verein_id)
# Team names MUST match the canonical names from config/team_names.py

# All Premier League team IDs on Transfermarkt (canonical_name -> (slug, verein_id))
# Includes all teams from 2017-2026 seasons
EPL_TEAMS_TM: dict[str, tuple[str, int]] = {
    "Arsenal": ("arsenal-fc", 11),
    "Aston Villa": ("aston-villa", 405),
    "Bournemouth": ("afc-bournemouth", 989),
    "Brentford": ("brentford-fc", 1148),
    "Brighton": ("brighton-amp-hove-albion", 1237),
    "Burnley": ("burnley-fc", 1132),
    "Cardiff": ("cardiff-city", 2687),
    "Coventry": ("coventry-city", 990),  # promoted 2026-27
    "Chelsea": ("fc-chelsea", 631),
    "Crystal Palace": ("crystal-palace", 873),
    "Everton": ("fc-everton", 29),
    "Fulham": ("fc-fulham", 931),
    "Huddersfield": ("huddersfield-town", 1110),
    "Hull": ("hull-city", 3008),
    "Ipswich": ("ipswich-town", 677),
    "Leeds": ("leeds-united", 399),
    "Leicester": ("leicester-city", 1003),
    "Liverpool": ("fc-liverpool", 31),
    "Luton": ("luton-town", 1031),
    "Man City": ("manchester-city", 281),
    "Man United": ("manchester-united", 985),
    "Middlesbrough": ("middlesbrough-fc", 432),
    "Newcastle": ("newcastle-united", 762),
    "Norwich": ("norwich-city", 1123),
    "Nottingham Forest": ("nottingham-forest", 703),
    "QPR": ("queens-park-rangers", 1039),
    "Sheffield United": ("sheffield-united", 350),
    "Southampton": ("fc-southampton", 180),
    "Stoke": ("stoke-city", 512),
    "Sunderland": ("afc-sunderland", 289),
    "Swansea": ("swansea-city", 2288),
    "Tottenham": ("tottenham-hotspur", 148),
    "Watford": ("fc-watford", 1010),
    "West Brom": ("west-bromwich-albion", 984),
    "West Ham": ("west-ham-united", 379),
    "Wigan": ("wigan-athletic", 1071),
    "Wolves": ("wolverhampton-wanderers", 543),
    # Historical EPL teams (pre-2017, in match data from 2005+)
    "Birmingham": ("birmingham-city", 337),
    "Blackburn": ("blackburn-rovers", 164),
    "Blackpool": ("fc-blackpool", 1181),
    "Bolton": ("bolton-wanderers", 355),
    "Charlton": ("charlton-athletic", 358),
    "Derby": ("derby-county", 22),
    "Portsmouth": ("fc-portsmouth", 1020),
    "Reading": ("fc-reading", 1032),
}

# All Serie A team IDs on Transfermarkt (team_name -> (slug, verein_id)).
# Every Serie A club of 2005-06 .. 2026-27, with the id and slug TM's own
# competition page uses (competition_clubs()). Checked 2026-12-04: for each of
# the 22 seasons the ids on IT1/saison_id/<year> resolve to exactly that
# season's home teams in matches.parquet, and no club has two ids.
# Seven entries used to carry ids that are on no Serie A competition page
# (Chievo 1045, Brescia 1006, Crotone 2566, SPAL 3522, Spezia 3775,
# Cremonese 3898, Pisa 1029); 3522 is in fact Spezia's. Fixed from the pages.
SERIE_A_TEAMS_TM: dict[str, tuple[str, int]] = {
    "Ascoli": ("ascoli-calcio", 408),
    "Atalanta": ("atalanta-bc", 800),
    "Bari": ("ssc-bari", 332),
    "Benevento": ("benevento-calcio", 4171),
    "Bologna": ("fc-bologna", 1025),
    "Brescia": ("brescia-calcio", 19),
    "Cagliari": ("cagliari-calcio", 1390),
    "Carpi": ("carpi-fc-1909", 4102),
    "Catania": ("catania-calcio", 1627),
    "Cesena": ("cesena-fc", 1429),
    "Chievo": ("chievo-verona", 862),
    "Como": ("como-1907", 1047),
    "Cremonese": ("us-cremonese", 2239),
    "Crotone": ("fc-crotone", 4083),
    "Empoli": ("fc-empoli", 749),
    "Fiorentina": ("acf-fiorentina", 430),
    "Frosinone": ("frosinone-calcio", 8970),
    "Genoa": ("genoa-cfc", 252),
    "Inter": ("inter-milan", 46),
    "Juventus": ("juventus-fc", 506),
    "Lazio": ("ss-lazio", 398),
    "Lecce": ("us-lecce", 1005),
    "Livorno": ("as-livorno", 1210),
    "Messina": ("acr-messina", 1104),
    "Milan": ("ac-milan", 5),
    "Monza": ("ac-monza", 2919),
    "Napoli": ("ssc-napoli", 6195),
    "Novara": ("novara-calcio", 6692),
    "Palermo": ("palermo-fc", 458),
    "Parma": ("parma-calcio-1913", 130),
    "Pescara": ("delfino-pescara-1936", 2921),
    "Pisa": ("ac-pisa-1909", 4172),
    "Reggina": ("reggina-1914", 1386),
    "Roma": ("as-roma", 12),
    "Salernitana": ("us-salernitana-1919", 380),
    "Sampdoria": ("uc-sampdoria", 1038),
    "Sassuolo": ("us-sassuolo-calcio", 6574),
    "Siena": ("acn-siena-1904", 1387),
    "SPAL": ("spal", 2722),
    "Spezia": ("spezia-calcio", 3522),
    "Torino": ("torino-fc", 416),
    "Treviso": ("acd-treviso", 2251),
    "Udinese": ("udinese-calcio", 410),
    "Venezia": ("venezia-fc", 607),
    "Verona": ("hellas-verona", 276),
}

TM_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/121.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Transfermarkt bans scrapers that keep going after it says no. Every request in
# this module goes through _get_page(), which turns the first 403/429/503 or
# challenge page into TransfermarktBlocked instead of retrying or moving on to
# the next club. Callers save what they already have before letting it propagate.
_BLOCK_STATUSES = (403, 429, 503)
_BLOCK_MARKERS = ("captcha", "access denied", "unusual traffic", "just a moment", "cf-chl")


class TransfermarktBlocked(RuntimeError):
    """Transfermarkt refused (403/429/503) or served a challenge page: stop, do not retry."""


def _get_page(url: str) -> str:
    """GET one Transfermarkt page. Raises TransfermarktBlocked on a refusal,
    requests.RequestException on any other transport/HTTP failure."""
    resp = requests.get(url, headers=TM_HEADERS, timeout=30)
    status = getattr(resp, "status_code", 200)
    if status in _BLOCK_STATUSES:
        raise TransfermarktBlocked(f"HTTP {status} from {url}")
    resp.raise_for_status()
    text = resp.text
    low = text.lower()
    if any(marker in low for marker in _BLOCK_MARKERS):
        raise TransfermarktBlocked(f"challenge page served for {url}")
    return text


# League -> team dict lookup
LEAGUE_TEAMS_TM: dict[str, dict[str, tuple[str, int]]] = {
    "serie_a": SERIE_A_TEAMS_TM,
    "premier_league": EPL_TEAMS_TM,
}


def _get_league_teams(league: str) -> dict[str, tuple[str, int]]:
    """Return the team dict for a league key. Defaults to Serie A."""
    teams = LEAGUE_TEAMS_TM.get(league)
    if teams is None:
        raise ValueError(f"No Transfermarkt team mapping for league '{league}'. Available: {sorted(LEAGUE_TEAMS_TM)}")
    return teams


_COMPETITION_IDS: dict[str, str] = {"serie_a": "IT1", "premier_league": "GB1"}


def competition_clubs(season: str, league: str = "serie_a") -> dict[int, tuple[str, str]]:
    """The clubs TM lists in a league's competition page for a season.

    Returns {verein_id: (slug, display name)} using the slug TM itself links to
    for that season. Raises TransfermarktBlocked on a refusal and
    requests.RequestException on any other failure; returns {} when the page
    parses to no club (layout change).
    """
    comp = _COMPETITION_IDS.get(league)
    if comp is None:
        return {}
    tm_season = season.split("-")[0]
    html = _get_page(f"{TM_BASE}/x/startseite/wettbewerb/{comp}/saison_id/{tm_season}")
    soup = BeautifulSoup(html, "lxml")
    clubs: dict[int, tuple[str, str]] = {}
    # The league table is the first table.items; club links elsewhere on the page
    # (sidebars) are not members, so anchor on its rows and fall back to every
    # season-stamped club link only if the table is absent.
    table = soup.select_one("table.items")
    anchors = (
        table.select("td.hauptlink a[href*='/startseite/verein/']")
        if table is not None
        else soup.select("a[href*='/startseite/verein/']")
    )
    for a in anchors:
        m = re.match(rf"^/([^/]+)/startseite/verein/(\d+)/saison_id/{tm_season}", a.get("href", ""))
        if m:
            clubs.setdefault(int(m.group(2)), (m.group(1), (a.get("title") or a.get_text(strip=True)).strip()))
    return clubs


def current_league_teams(season: str, league: str = "serie_a") -> set[str] | None:
    """Team names actually in a league for a season, from TM's competition page.

    The static team maps are historical supersets; this resolves the ACTUAL
    member clubs for ``season`` by matching TM verein IDs on the competition
    page against the map. Returns None on any failure so callers fall back to
    the full map rather than silently scraping nothing.
    """
    try:
        clubs = competition_clubs(season, league)
    except (requests.RequestException, TransfermarktBlocked) as e:
        log.warning("Could not fetch %s %s competition page (%s) — using full map", league, season, e)
        return None
    if not clubs:
        log.warning("No club IDs parsed from %s competition page — using full map", league)
        return None
    names = {name for name, (_slug, cid) in _get_league_teams(league).items() if cid in clubs}
    return names or None


def _league_cache_prefix(league: str) -> str:
    """Return file prefix for league-specific cache files.

    Serie A uses no prefix (backward compatible), other leagues use league key.
    """
    if league == "serie_a":
        return ""
    return f"{league}_"


SQUAD_CACHE_MAX_AGE_HOURS = 24  # squads move daily while the window is open


def _prune_to_league(df: pd.DataFrame, league_teams: dict, only_teams: set | None):
    """Drop clubs that are not in this season's league.

    The static team map is a historical superset and the cache was append-only,
    so a per-season squad file accumulated every club that had ever been
    scraped into it. market_values_2026_2027.parquet held 29 clubs for a
    20-club league — Chievo (last in Serie A 2018-19), SPAL, Crotone, Benevento,
    Brescia, Sampdoria, Salernitana, Empoli and Verona, 256 players who were
    rendered on /rosters as though they were current squad members.

    Only prunes when the caller named the current clubs; with only_teams=None
    the map really is the intended (historical) scope and nothing is dropped.
    """
    if only_teams is None or df.empty or "team" not in df.columns:
        return df
    keep = set(league_teams.keys())
    dropped = set(df["team"].unique()) - keep
    if dropped:
        log.info("Pruning %d club(s) no longer in the league: %s", len(dropped), ", ".join(sorted(dropped)))
    return df[df["team"].isin(keep)].reset_index(drop=True)


def _is_current_or_future(season: str) -> bool:
    """True for the live season (squads still move), False for any finished one."""
    return int(season.split("-")[0]) >= int(get_current_season().split("-")[0])


def _replace_club_rows(df: pd.DataFrame | None, new_rows: list[dict], team: str) -> pd.DataFrame:
    """Swap one club's rows into the cache frame (never appends a club twice)."""
    new_df = pd.DataFrame(new_rows)
    if df is None or df.empty:
        return new_df
    if "team" in df.columns:
        df = df[df["team"] != team]
    return pd.concat([df, new_df], ignore_index=True)


def _write_cache(path, df: pd.DataFrame) -> None:
    """Persist atomically. Called after EVERY club so a ban or a crash mid-season
    keeps everything fetched so far (the cache resumes by clubs present)."""
    TM_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_parquet(path, df, index=False)


def _drop_future_joined(players: list[dict], season: str) -> None:
    """A past squad page's "Joined" is the player's CURRENT stint at that club
    (Buffon's 2011-12 row says 2019-07-04, his return from PSG), so any date after
    the season ended is information the season did not have: blank it."""
    end_year = int(season.split("-")[-1])
    cutoff = f"{end_year}-06-30"
    for p in players:
        jd = p.get("joined_date")
        if jd and jd > cutoff:
            p["joined_date"] = None


def scrape_squad_market_values(
    season: str = "2024-2025",
    league: str = "serie_a",
    only_teams: set[str] | None = None,
) -> pd.DataFrame:
    """Scrape market values for all squads in a league from Transfermarkt.

    Args:
        season: Season string, e.g. "2024-2025"
        league: League key from LEAGUE_TEAMS_TM (e.g. "serie_a", "premier_league")
        only_teams: optional set of team names to restrict to (the map is a
            historical superset — pass the current clubs to avoid wasted fetches).

    Returns DataFrame with columns:
        team, player_name, position, market_value_eur, age, nationality
    """
    league_teams = _get_league_teams(league)
    if only_teams is not None:
        league_teams = {k: v for k, v in league_teams.items() if k in only_teams}
    prefix = _league_cache_prefix(league)
    cache_path = TM_DIR / f"{prefix}market_values_{season.replace('-', '_')}.parquet"
    cached_df = None
    teams_to_scrape = dict(league_teams)  # copy

    if cache_path.exists():
        cached_df = pd.read_parquet(cache_path)
        cached_teams = set(cached_df["team"].unique()) if "team" in cached_df.columns else set()
        all_teams = set(league_teams.keys())
        missing = all_teams - cached_teams
        age_h = (time.time() - cache_path.stat().st_mtime) / 3600
        # The 24h TTL is for the squad that is still moving. A finished season's
        # file is final: without this an interrupted historical backfill would
        # re-scrape every completed season on the next day's resume.
        fresh_enough = age_h < SQUAD_CACHE_MAX_AGE_HOURS or not _is_current_or_future(season)
        if not missing and fresh_enough:
            log.info("Loading cached market values from %s (%d teams, %.0fh old)", cache_path, len(cached_teams), age_h)
            pruned = _prune_to_league(cached_df, league_teams, only_teams)
            if len(pruned) != len(cached_df):
                # Persist it. Every consumer of this data — /api/rosters most
                # visibly — reads the parquet directly, so pruning only the
                # return value would leave the ghosts on screen.
                pruned.to_parquet(cache_path, index=False)
            return pruned
        if not missing:
            # Every club is present but the squads are stale. Before 2026-08-25
            # this returned here unconditionally, so a squad file froze the day
            # it was first completed: it never re-scraped, through a whole
            # transfer window, and /rosters served whatever roster existed then.
            log.info(
                "Cache complete but %.0fh old (> %dh) — re-scraping all %d clubs",
                age_h,
                SQUAD_CACHE_MAX_AGE_HOURS,
                len(league_teams),
            )
        else:
            # Only scrape the missing teams
            log.info("Cache exists but missing %d teams: %s — scraping those", len(missing), missing)
            teams_to_scrape = {k: v for k, v in league_teams.items() if k in missing}

    league_name = league.replace("_", " ").title()
    log.info("Scraping market values for %d %s teams (%s)", len(teams_to_scrape), league_name, season)
    # Convert season to TM format: "2024-2025" -> "2024"
    tm_season = season.split("-")[0]
    df = cached_df

    for team_name, (slug, verein_id) in teams_to_scrape.items():
        url = f"{TM_BASE}/{slug}/kader/verein/{verein_id}/saison_id/{tm_season}/plus/1"
        log.info("Fetching %s market values: %s", team_name, url)

        # A block (403/429/challenge) propagates at once: whatever earlier clubs
        # fetched is already on disk (checkpointed below), and retrying or moving
        # on to the next club is how scrapers get banned.
        try:
            html = _get_page(url)
        except requests.RequestException as e:
            log.warning("Failed to fetch %s: %s", team_name, e)
            time.sleep(5)
            continue

        players = _parse_squad_page(html, team_name)
        if not players:
            raise TransfermarktBlocked(
                f"{team_name} {season}: squad page parsed to 0 players (challenge page or layout change) — {url}"
            )
        if not _is_current_or_future(season):
            _drop_future_joined(players, season)

        # REPLACE the rows for the club just scraped rather than appending: a
        # bare concat doubled every squad on the first TTL refresh.
        df = _replace_club_rows(df, players, team_name)
        _write_cache(cache_path, _prune_to_league(df, league_teams, only_teams))
        time.sleep(4)  # Respectful delay

    if df is None:
        df = pd.DataFrame()
    df = _prune_to_league(df, league_teams, only_teams)

    if not df.empty or cached_df is not None:
        _write_cache(cache_path, df)
    log.info("Saved %d player market values to %s", len(df), cache_path)
    return df


def prior_season_squads_path(season: str, league: str = "serie_a"):
    return TM_DIR / f"{_league_cache_prefix(league)}prior_season_squads_{season.replace('-', '_')}.parquet"


def scrape_prior_season_squads(season: str, league: str = "serie_a") -> pd.DataFrame:
    """The squad pages of the season BEFORE ``season`` for the clubs whose
    previous season is not on disk: the promoted clubs (they were in Serie B, so
    last season's league file does not hold them) and every club of the first
    season on disk.

    A past squad page shows each player's value at the END of that season,
    which is the value known when the next one starts. The squad-value
    features price a season's matches from it (the season's own file carries
    values from its end, i.e. the season's outcome). Without this file a
    promoted club's pre-season value is known for under half its squad.

    One request per club, checkpointed per club, resumable; a finished season
    never changes, so a complete file is never fetched again.
    """
    prefix = _league_cache_prefix(league)
    start = int(season.split("-")[0])
    this_path = TM_DIR / f"{prefix}market_values_{season.replace('-', '_')}.parquet"
    out_path = prior_season_squads_path(season, league)
    if not this_path.exists():
        log.info("No squad file for %s yet: no prior-season squads to fetch", season)
        return pd.DataFrame()
    clubs = set(pd.read_parquet(this_path, columns=["team"])["team"].dropna().unique())
    prev_path = TM_DIR / f"{prefix}market_values_{start - 1}_{start}.parquet"
    if prev_path.exists():
        clubs -= set(pd.read_parquet(prev_path, columns=["team"])["team"].dropna().unique())
    df = pd.read_parquet(out_path) if out_path.exists() else None
    done = set(df["team"].unique()) if df is not None and "team" in df.columns else set()
    league_teams = _get_league_teams(league)
    todo = sorted(c for c in clubs - done if c in league_teams)
    for unknown in sorted(clubs - done - set(league_teams)):
        log.warning("No Transfermarkt id for %s: its %d-%d squad is not fetched", unknown, start - 1, start)
    if not todo:
        return df if df is not None else pd.DataFrame()

    prev_season = f"{start - 1}-{start}"
    log.info("Fetching %s squads of %d club(s) new to %s: %s", prev_season, len(todo), season, ", ".join(todo))
    for team_name in todo:
        slug, verein_id = league_teams[team_name]
        url = f"{TM_BASE}/{slug}/kader/verein/{verein_id}/saison_id/{start - 1}/plus/1"
        try:
            html = _get_page(url)
        except requests.RequestException as e:
            log.warning("Failed to fetch %s %s: %s", team_name, prev_season, e)
            time.sleep(5)
            continue
        players = _parse_squad_page(html, team_name)
        if not players:
            raise TransfermarktBlocked(
                f"{team_name} {prev_season}: squad page parsed to 0 players (challenge page or layout change) — {url}"
            )
        _drop_future_joined(players, prev_season)
        df = _replace_club_rows(df, players, team_name)
        _write_cache(out_path, df)
        time.sleep(4)  # Respectful delay
    return df if df is not None else pd.DataFrame()


def _parse_squad_page(html: str, team_name: str) -> list[dict]:
    """Parse a Transfermarkt squad page for player market values."""
    soup = BeautifulSoup(html, "lxml")
    rows = []

    # A past season's squad page has NO "Contract" column (TM only shows it for
    # the live squad): its last bare-date cell is the JOINED date. Reading it as
    # contract_until (the positional rule below) gave Del Piero a contract that
    # ends in 1993. Decide from the header, not from the cell position.
    headers = [th.get_text(strip=True).lower() for th in soup.select("table.items thead th")]
    has_contract_col = (not headers) or any("contract" in h for h in headers)

    # Find player rows in the squad table
    for row in soup.select("table.items tbody tr"):
        cells = row.find_all("td")
        if len(cells) < 4:
            continue

        player_data: dict = {"team": team_name}

        # Player name
        name_link = row.select_one("td.hauptlink a")
        if name_link:
            player_data["player_name"] = name_link.get_text(strip=True)
        else:
            continue

        # Position
        pos_td = row.select("td.posrela")
        if pos_td:
            pos_span = pos_td[0].select_one("tr:last-child td")
            if pos_span:
                player_data["position"] = pos_span.get_text(strip=True)

        # Age — on the squad page the age is the parenthesized number in the
        # date-of-birth cell, e.g. "01/07/2000 (26)". The OLD code grabbed the
        # first standalone 1-2 digit cell, which is the SHIRT NUMBER
        # (td.rueckennummer, e.g. "9") — so Scamacca (shirt 9) got age 9. Parse
        # "(NN)" instead; fall back to a plausible bare age only if no DOB found.
        player_data["age"] = None
        for td in cells:
            m = re.search(r"\((\d{1,2})\)", td.get_text(strip=True))
            if m:
                player_data["age"] = int(m.group(1))
                break
        if player_data["age"] is None:
            for td in cells:
                # skip the shirt-number cell explicitly
                if "rueckennummer" in (td.get("class") or []):
                    continue
                text = td.get_text(strip=True)
                if re.match(r"^\d{2}$", text) and 15 <= int(text) <= 45:
                    player_data["age"] = int(text)
                    break

        # Joined date + contract expiry — both render as dd/mm/yyyy in centered
        # cells (joined comes before contract-until). Collect all full-date cells
        # in row order: [-1] is the contract expiry, [-2] the joined date. The DOB
        # cell is "dd/mm/yyyy (NN)" so it carries a "(" — exclude it so it isn't
        # mistaken for the joined date. Verified 2026-07-14: cell[9]=joined,
        # cell[11]=contract-until on the /plus/1 squad layout.
        date_cells = []
        for td in cells:
            t = td.get_text(strip=True)
            if re.fullmatch(r"\d{2}/\d{2}/\d{4}", t):  # bare date, no "(age)"
                date_cells.append(t)
        if date_cells and has_contract_col:
            player_data["contract_until"] = _tm_date_iso(date_cells[-1])
            if len(date_cells) >= 2:
                player_data["joined_date"] = _tm_date_iso(date_cells[-2])
        elif date_cells:
            player_data["joined_date"] = _tm_date_iso(date_cells[-1])

        # Market value (last cell typically)
        mv_cell = row.select_one("td.rechts.hauptlink")
        if mv_cell:
            player_data["market_value_eur"] = _parse_market_value(mv_cell.get_text(strip=True))

        # Nationality
        flag_imgs = row.select("td.zentriert img.flaggenrahmen")
        if flag_imgs:
            player_data["nationality"] = flag_imgs[0].get("title", "")

        rows.append(player_data)

    return rows


def _tm_date_iso(text: str) -> Optional[str]:
    """Convert a Transfermarkt 'dd/mm/yyyy' date to ISO 'yyyy-mm-dd', else None."""
    m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", (text or "").strip())
    if not m:
        return None
    d, mth, y = m.groups()
    return f"{y}-{mth}-{d}"


def scrape_transfers(
    season: str = "2024-2025",
    league: str = "serie_a",
    only_teams: set[str] | None = None,
    window: str = "both",
) -> pd.DataFrame:
    """Scrape all transfers for a league/season.

    window: which transfer window(s) to fetch, and how to TAG each row.
        "both"   → fetch summer + winter separately and tag every row with a
                   ``window`` column ("summer"/"winter"). This is the default and
                   the form the daily cron uses so the file always carries the
                   window flag (the leak-free net_squad_delta filter and the live
                   jan_* features both depend on being able to tell them apart).
        "summer" → summer window only (w_s=s), rows tagged "summer".
        "winter" → winter window only (w_s=w), rows tagged "winter".
    Tagging matters: net_squad_delta must exclude winter (a January signing must
    not retroactively inflate that season's August matches — training leak), while
    the jan_* features specifically read winter rows. A single untagged file can
    serve neither correctly.

    Fetches each team's transfer page once and parses both the Arrivals
    and Departures tables separately (they appear as table[0] and table[1]).

    Args:
        season: Season string, e.g. "2024-2025"
        league: League key from LEAGUE_TEAMS_TM (e.g. "serie_a", "premier_league")
        only_teams: optional set of team names to restrict the scrape to. The
            Serie A map is a historical superset (relegated clubs kept for
            backfilling old seasons); pass the current season's clubs so a
            daily run doesn't waste ~12 requests on clubs no longer in the
            league (see current_league_teams()).

    Returns DataFrame with columns:
        team, player_name, age, transfer_type (in/out),
        from_club, to_club, fee_eur, fee_text, is_loan
    """
    league_teams = _get_league_teams(league)
    if only_teams is not None:
        league_teams = {k: v for k, v in league_teams.items() if k in only_teams}
    prefix = _league_cache_prefix(league)
    cache_path = TM_DIR / f"{prefix}transfers_{season.replace('-', '_')}.parquet"
    cached_df = None
    teams_to_scrape = dict(league_teams)

    if cache_path.exists():
        cached_df = pd.read_parquet(cache_path)
        cached_teams = set(cached_df["team"].unique()) if "team" in cached_df.columns else set()
        missing = set(league_teams.keys()) - cached_teams
        if not missing:
            log.info("Loading cached transfers from %s (%d teams)", cache_path, len(cached_teams))
            pruned = _prune_to_league(cached_df, league_teams, only_teams)
            if len(pruned) != len(cached_df):
                # Persist it. /api/transfers reads this parquet directly, so
                # pruning only the return value would leave the ghosts on screen.
                pruned.to_parquet(cache_path, index=False)
            return pruned
        log.info("Cache exists but missing %d teams: %s — scraping those", len(missing), missing)
        teams_to_scrape = {k: v for k, v in league_teams.items() if k in missing}

    league_name = league.replace("_", " ").title()
    log.info("Scraping transfers for %d %s teams (%s)", len(teams_to_scrape), league_name, season)
    tm_season = season.split("-")[0]

    # (window label, w_s query value) pairs to fetch. TM's w_s param filters the
    # transfer window: s=summer, w=winter. "both" fetches each separately so every
    # row is unambiguously tagged (parsing a merged page's section order is
    # fragile; two explicit fetches are not).
    _WS = {"summer": "s", "winter": "w"}
    if window == "both":
        windows = [("summer", "s"), ("winter", "w")]
    elif window in _WS:
        windows = [(window, _WS[window])]
    else:
        raise ValueError(f"window must be 'both'/'summer'/'winter', got {window!r}")

    df = cached_df
    empty_streak = 0
    for team_name, (slug, verein_id) in teams_to_scrape.items():
        club_rows: list[dict] = []
        n_in = n_out = 0
        complete = True
        for win_label, ws in windows:
            url = (
                f"{TM_BASE}/{slug}/transfers/verein/{verein_id}/saison_id/{tm_season}/pos//detailpos/0/w_s/{ws}/plus/1"
            )
            # TransfermarktBlocked propagates: the clubs finished before this one
            # are already on disk, and this club's half-fetched windows are
            # dropped so a resume redoes it whole.
            try:
                html = _get_page(url)
            except requests.RequestException as e:
                log.warning("Failed to fetch %s %s transfers: %s", team_name, win_label, e)
                time.sleep(5)
                complete = False
                continue

            arrivals, departures = _parse_transfers_page(html, team_name)
            for r in arrivals + departures:
                r["window"] = win_label
            club_rows.extend(arrivals)
            club_rows.extend(departures)
            n_in += len(arrivals)
            n_out += len(departures)
            time.sleep(4)
        log.info("  %s: %d arrivals, %d departures", team_name, n_in, n_out)
        # Every Serie A club has transfers in a season; two clubs in a row whose
        # pages parse to nothing is a block served as a normal-looking page.
        empty_streak = empty_streak + 1 if (complete and not club_rows) else 0
        if empty_streak >= 2:
            raise TransfermarktBlocked(
                f"{season}: transfer pages of {empty_streak} consecutive clubs parsed to 0 rows "
                "(challenge page or layout change)"
            )
        if not complete or not club_rows:
            # A club is cached by having rows, so a half-failed one is simply
            # retried next run; an empty club is not a result worth caching.
            continue
        df = _replace_club_rows(df, club_rows, team_name)
        _write_cache(cache_path, _prune_to_league(df, league_teams, only_teams))

    if df is None:
        df = pd.DataFrame()

    # Same two ingredients as the squad cache: a team map that is a historical
    # superset and an append-only merge. scrape_squad_market_values got this
    # prune on 2026-08-25; this writer did not, and by 2026-09-07 the Serie A
    # file held 30 clubs for a 20-club league -- 299 of 891 rows belonging to
    # Chievo, SPAL, Crotone, Benevento, Brescia, Sampdoria, Salernitana,
    # Empoli, Pisa and Verona, a third of the /transfers page.
    df = _prune_to_league(df, league_teams, only_teams)

    if not df.empty or cached_df is not None:
        _write_cache(cache_path, df)
    log.info("Saved %d transfers to %s", len(df), cache_path)
    return df


def scrape_rumors(
    season: str = "2026-2027",
    league: str = "serie_a",
    only_teams: set[str] | None = None,
    coverage: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Scrape UNCONFIRMED transfer rumors per club (Transfermarkt /geruechte).

    Rumors are SPECULATION, not done deals — this data is display-only and must
    NEVER feed the model (compute_net_squad_delta reads transfers_*, never
    rumors_*). Each rumor carries the honest signals TM actually provides:
    the player's market value, the linked club, the most-recent-source date and
    URL (freshness/traceability). No fabricated probability — TM's per-rumor
    "assessment" is frequently blank, so we do not invent a number.

    Rumors change and expire, so this OVERWRITES rumors_<season>.parquet each
    run (no incremental cache) and stamps scraped_at. All rows are confirmed=False.
    The append-only lifetime record lives in scripts.data.rumor_history, which
    is what any retrospective study must read -- this file alone is
    survivorship-biased.

    Args:
        coverage: optional out-param.  If given, it is filled with
            ``{club: "ok" | "fetch_failed"}`` per club attempted.  A club we
            could not fetch is NOT the same as a club with zero rumors, and
            rumor_history needs that distinction to tell "rumor dropped" from
            "scraper was blind".

    Returns columns: team, player_name, age, current_club, market_value_eur,
    market_value_text, source_date, source_url, confirmed, scraped_at.
    """
    league_teams = _get_league_teams(league)
    if only_teams is not None:
        league_teams = {k: v for k, v in league_teams.items() if k in only_teams}
    prefix = _league_cache_prefix(league)
    cache_path = TM_DIR / f"{prefix}rumors_{season.replace('-', '_')}.parquet"
    scraped_at = pd.Timestamp.utcnow().isoformat()

    all_rows: list[dict] = []
    for team_name, (slug, verein_id) in league_teams.items():
        url = f"{TM_BASE}/{slug}/geruechte/verein/{verein_id}"
        try:
            resp = requests.get(url, headers=TM_HEADERS, timeout=30)
            resp.raise_for_status()
        except requests.RequestException as e:
            log.warning("Failed to fetch %s rumors: %s", team_name, e)
            if coverage is not None:
                coverage[team_name] = "fetch_failed"
            time.sleep(5)
            continue
        rows = _parse_rumors_page(resp.text, team_name)
        for r in rows:
            r["confirmed"] = False
            r["scraped_at"] = scraped_at
        all_rows.extend(rows)
        # Fetched and parsed: this club is COVERED even if it has zero rumors.
        # "Zero rumors today" is real information; "we never looked" is not.
        if coverage is not None:
            coverage[team_name] = "ok"
        log.info("  %s: %d rumors", team_name, len(rows))
        time.sleep(4)

    df = pd.DataFrame(all_rows)
    TM_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    log.info("Saved %d rumors to %s", len(df), cache_path)
    return df


def _parse_rumors_page(html: str, team_name: str) -> list[dict]:
    """Parse a Transfermarkt rumors (/geruechte) page → list of rumor dicts.

    Columns per row: Player, Nat., Age, Club (current club), Market value,
    Most recent source (a dated forum-thread link), Assessment (often '-').
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.select_one("table.items")
    if table is None:
        return []
    rows: list[dict] = []
    for tr in table.select("tbody tr"):
        name_link = tr.select_one("td.hauptlink a")
        if not name_link:
            continue
        player = name_link.get_text(strip=True)
        if not player:
            continue
        # TM renders a spacer/detail sub-row per player that also carries a
        # hauptlink; it has no age cell. Skip it to avoid duplicate all-NaN rows.
        has_age = any(re.match(r"^\d{1,2}$", td.get_text(strip=True)) for td in tr.find_all("td"))
        if not has_age:
            continue
        rumor: dict = {"team": team_name, "player_name": player}

        # Age — first standalone 1-2 digit cell
        for td in tr.find_all("td"):
            t = td.get_text(strip=True)
            if re.match(r"^\d{1,2}$", t):
                rumor["age"] = int(t)
                break

        # Current club (an image/link with a /verein/ href, title = club name)
        club_link = tr.select_one("td.zentriert a[href*='/verein/'] img")
        if club_link and club_link.get("alt"):
            rumor["current_club"] = club_link["alt"].strip()

        # Market value: a /marktwertverlauf/ link cell
        mv_cell = tr.select_one("td.rechts a[href*='/marktwertverlauf/']")
        if mv_cell:
            mv_text = mv_cell.get_text(strip=True)
            rumor["market_value_text"] = mv_text
            rumor["market_value_eur"] = _parse_market_value(mv_text)

        # Most-recent-source: dated forum link (freshness + traceability)
        for a in tr.select("td.zentriert a[href*='/thread/']"):
            date_txt = a.get_text(strip=True)
            if re.match(r"\d{2}/\d{2}/\d{4}", date_txt):
                rumor["source_date"] = date_txt
                rumor["source_url"] = a.get("href")
                break

        rows.append(rumor)
    return rows


def _parse_transfers_page(html: str, team_name: str) -> tuple[list[dict], list[dict]]:
    """Parse a Transfermarkt transfer page with both Arrivals and Departures tables.

    Returns (arrivals, departures) as two lists of dicts.
    """
    soup = BeautifulSoup(html, "lxml")
    tables = soup.select("table.items")

    arrivals: list[dict] = []
    departures: list[dict] = []

    for table in tables:
        # Determine if this is arrivals or departures by checking preceding header
        prev_header = table.find_previous(["h2", "h3"])
        header_text = prev_header.get_text(strip=True).lower() if prev_header else ""

        if "arrival" in header_text or "zugäng" in header_text or "zugang" in header_text:
            direction = "in"
            target_list = arrivals
        elif "departure" in header_text or "abgäng" in header_text or "abgang" in header_text:
            direction = "out"
            target_list = departures
        else:
            # Skip unknown tables (e.g. transfer record summary)
            continue

        for row in table.select("tbody tr"):
            cells = row.find_all("td")
            if len(cells) < 4:
                continue

            transfer: dict = {"team": team_name, "transfer_type": direction}

            # Player name
            name_link = row.select_one("td.hauptlink a")
            if name_link:
                transfer["player_name"] = name_link.get_text(strip=True)
            else:
                continue

            # Position — the 2nd row of the inline name table holds the role
            # subtext ("Centre-Forward"); the 1st row is the name itself.
            position = None
            inline = row.select_one("table.inline-table")
            if inline:
                inline_rows = inline.select("tr")
                if len(inline_rows) >= 2:
                    pos_text = inline_rows[1].get_text(strip=True)
                    if pos_text:
                        position = pos_text
            transfer["position"] = position

            # Nationality — first flag image title is the player's nation (later
            # flags are the club's country); skip if absent.
            flag = row.select_one("img.flaggenrahmen")
            transfer["nationality"] = flag.get("title") if flag else None

            # Age
            for td in cells:
                text = td.get_text(strip=True)
                if re.match(r"^\d{1,2}$", text):
                    transfer["age"] = int(text)
                    break

            # From/To club — on the /plus/1 layout the club link is NOT inside
            # td.zentriert (the sibling parser's selector finds 0 here). Each real
            # transfer row carries the other club TWICE: a crest <img> (full name,
            # e.g. "Manchester United") and a text link (short "Man Utd"), both
            # pointing at the same /verein/ id. Verified 2026-07-14 on a live page:
            # the two always resolve to the same club, so grabbing the crest's
            # full-name title is unambiguous. Prefer the FIRST crest img whose link
            # is a /verein/ link; fall back to the first verein link's text.
            other_club = None
            for a in row.select("a[href*='/verein/']"):
                img = a.select_one("img[title], img[alt]")
                if img is not None:
                    other_club = img.get("title") or img.get("alt")
                    break
            if not other_club:
                link = row.select_one("a[href*='/verein/']")
                other_club = link.get_text(strip=True) or None if link is not None else None
            if other_club:
                if direction == "in":
                    transfer["from_club"] = other_club
                    transfer["to_club"] = team_name
                else:
                    transfer["from_club"] = team_name
                    transfer["to_club"] = other_club

            # Market value AND fee both render as td.rechts. On the /plus/1 layout
            # the FIRST td.rechts is the player's market value at the move and the
            # LAST is the transfer fee. The old code took the first (select_one) →
            # it silently stored MARKET VALUE as the fee whenever both were present
            # (e.g. Højlund fee €44m was recorded as his €60m value). Take the last
            # for the fee, keep the first as market_value_at_transfer.
            rechts = row.select("td.rechts")
            if rechts:
                if len(rechts) >= 2:
                    mv_text = rechts[0].get_text(strip=True)
                    transfer["market_value_at_transfer"] = _parse_market_value(mv_text)
                    fee_text = rechts[-1].get_text(strip=True)
                else:
                    # single value → it's the fee column; no separate MV shown
                    transfer["market_value_at_transfer"] = None
                    fee_text = rechts[0].get_text(strip=True)
                transfer["fee_text"] = fee_text
                transfer["fee_eur"] = _parse_market_value(fee_text)
                transfer["is_loan"] = "loan" in fee_text.lower()

            target_list.append(transfer)

    return arrivals, departures


def _parse_market_value(text: str) -> Optional[float]:
    """Parse Transfermarkt market value strings like '€25.00m', '€800k', 'free transfer'.

    Returns value in EUR or None.
    """
    if not text or text == "-" or "free" in text.lower():
        return 0.0

    # Handle "End of loan" entries: may or may not have a fee after the date
    if "end of loan" in text.lower():
        # Look for a fee like "€250k" at the end
        loan_fee = re.search(r"€([\d.]+)\s*(m|bn|k)", text, re.I)
        if loan_fee:
            val = float(loan_fee.group(1))
            unit = loan_fee.group(2).lower()
            if unit == "bn":
                return val * 1_000_000_000
            elif unit == "m":
                return val * 1_000_000
            elif unit == "k":
                return val * 1_000
            return val
        return None  # End of loan with no fee

    # Handle "Loan fee:€X" and "loan transfer"
    if "loan transfer" in text.lower():
        return None

    # Extract the part after the last € sign to avoid date contamination
    if "€" in text:
        fee_part = text.rsplit("€", 1)[-1].strip()
    else:
        fee_part = text.replace("£", "").strip()

    m = re.search(r"([\d.]+)\s*(m|bn|k)", fee_part, re.I)
    if m:
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "bn":
            return val * 1_000_000_000
        elif unit == "m":
            return val * 1_000_000
        elif unit == "k":
            return val * 1_000
        return val

    # Plain number
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


# ────────────────────────────────────────────────────────────────────────────
#  Manager history
# ────────────────────────────────────────────────────────────────────────────
# Who was in charge of a club on a given day, dated to the day, for every club
# of the record. config/managers.py reads the file; until 2026-12-05 it read a
# table typed into itself (wrong man on 639 team-matches, nobody on 591).
#
# Specimens verified 2026-12-05 (Udinese): a club's staff-history page is one
# `table.items`, seven cells a row, name in `td.hauptlink a`, appointed and
# end-of-post in cells 3 and 4 as dd/mm/yyyy, end blank while in post. The page
# lists caretakers with the managers: the caretaker-only view (`/personalie_id/10`)
# was fetched for all 45 clubs that day and each of its 80 rows was already on
# the default page, so it is not requested. The league's managers page names
# each club's current manager, one row a club, with the club's
# `/startseite/verein/<id>` link.


_COMPETITION_SLUGS = {"serie_a": "serie-a", "premier_league": "premier-league"}


def _parse_manager_history(html: str) -> list[dict]:
    """The tenures on one club's staff-history page, newest first as the page
    has them: ``manager``, ``start_date``, ``end_date`` (None while in post).
    A row with no appointment date cannot be placed in time and is left out."""
    table = BeautifulSoup(html, "lxml").select_one("table.items")
    body = table.find("tbody") if table is not None else None
    if body is None:
        return []
    tenures: list[dict] = []
    for tr in body.find_all("tr", recursive=False):
        cells = tr.find_all("td", recursive=False)
        name = tr.select_one("td.hauptlink a")
        if name is None or len(cells) < 4:
            continue
        start = _tm_date_iso(cells[2].get_text(strip=True))
        if not start:
            continue
        row = {
            "manager": name.get_text(strip=True),
            "start_date": start,
            "end_date": _tm_date_iso(cells[3].get_text(strip=True)),
        }
        if row not in tenures:  # two co-caretakers of one name are listed twice
            tenures.append(row)
    return tenures


def _parse_current_managers(html: str) -> dict[int, str]:
    """{verein id: manager} from the league's managers page."""
    table = BeautifulSoup(html, "lxml").select_one("table.items")
    body = table.find("tbody") if table is not None else None
    if body is None:
        return {}
    current: dict[int, str] = {}
    for tr in body.find_all("tr", recursive=False):
        name = tr.select_one("td.hauptlink a")
        club = tr.select_one("a[href*='/startseite/verein/']")
        m = re.search(r"/startseite/verein/(\d+)", club.get("href", "")) if club is not None else None
        if name is not None and m:
            current[int(m.group(1))] = name.get_text(strip=True)
    return current


def _manager_key(name: object) -> str:
    """Accent- and case-folded name: "Kosta Runjaić" and "Kosta Runjaic" are one man."""
    from config.managers import manager_name

    return manager_name(name).lower()


def refresh_manager_history(league: str = "serie_a", *, members: set[str] | None = None, full: bool = False,
                            delay: float = 4.0) -> dict:
    """Keep ``manager_history_{league}.parquet`` current. Returns what it did.

    It reads the league's managers page (one request) and then a club's own
    page only when there is a reason to:

    * the league's page names a manager the file does not have in post there;
    * the file has no rows for the club (so a missing file is rebuilt whole by
      the scheduled job, not left holding this season's twenty);
    * the club is one of this season's (``members``, from
      ``current_league_teams``; asked for when not given) and the league's page
      does not list it. That page is one row per club that HAS a manager, so a
      sacking with nobody appointed yet is a row that disappears: without this
      the sacked man stayed in post on file and the run confirmed it.

    ``full=True`` re-reads every club of the record (45 for Serie A, one page
    each): a re-take by hand.

    What is on disk is never made worse: a refusal stops the run with
    everything fetched so far saved; a page that parses to nothing, or (outside
    a re-take) to fewer tenures than the file holds for the club, leaves the
    club's rows alone; a page that cannot be fetched is skipped and the run
    goes on to the next club; an empty table is never written.

    Every run writes its summary beside the file (``config.managers
    .manager_history_status``); health_check reads ``confirmed_at`` from it, and
    that moves only on a run that left nothing open (``config.managers
    .MANAGER_OPEN_ENDS``):

    * ``missing``: a club of the record with no rows on file;
    * ``unparsed``: a club whose page gave nothing usable;
    * ``unread``: a club whose page could not be fetched;
    * ``unconfirmed``: a club whose own page and the league's page disagree
      about who is in post (the two are edited at different times): the
      league's page names a man the club's does not have, or lists nobody
      where the club's still has one;
    * ``unmapped``: a club on the league's page that is not in the team map;
    * ``unknown_members``: this season's clubs could not be read, so a club
      missing from the league's page could not be noticed.
    """
    from config import managers as _managers
    from scripts.utils.match_timing import now_utc

    teams = _get_league_teams(league)
    by_id = {cid: name for name, (_slug, cid) in teams.items()}
    path = _managers.manager_history_file(league)
    df = pd.read_parquet(path) if path.exists() else None
    summary: dict = {"fetched": [], "changed": [], "absent": [], "missing": [], "unparsed": [], "unread": [],
                     "unconfirmed": [], "unmapped": [], "unknown_members": False,
                     "rows": 0 if df is None else len(df), "blocked": False, "error": None, "confirmed": False}

    def on_file(team: str) -> int:
        return 0 if df is None or df.empty else int((df["team"] == team).sum())

    def in_post(team: str) -> set[str]:
        if df is None or df.empty:
            return set()
        rows = df[(df["team"] == team) & df["end_date"].isna()]
        return {_manager_key(m) for m in rows["manager"]}

    named: dict[str, str] = {}  # club -> the man the league's page has in post
    absent: set[str] = set()  # this season's clubs the league's page does not list
    try:
        current = _parse_current_managers(_get_page(
            f"{TM_BASE}/{_COMPETITION_SLUGS[league]}/trainer/pokalwettbewerb/{_COMPETITION_IDS[league]}"))
        if not current:
            summary["error"] = "the league's managers page parsed to no club (layout change?)"
            log.warning("Manager history: %s", summary["error"])
            if not full:
                return _record_manager_refresh(league, summary)
        else:
            summary["unmapped"] = sorted(f"verein {cid} ({manager})" for cid, manager in current.items()
                                         if cid not in by_id)
            named = {by_id[cid]: manager for cid, manager in current.items() if cid in by_id}
            if members is None:
                time.sleep(delay)
                members = current_league_teams(get_current_season(), league)
            if members is None:
                summary["unknown_members"] = True
                log.warning("Manager history: this season's clubs could not be read, so a club the league's page "
                            "does not list would go unnoticed; the run confirms nothing")
            else:
                absent = set(members) - set(named)
                summary["absent"] = sorted(absent)
        wanted = sorted(teams) if full else sorted(
            {team for team, manager in named.items() if _manager_key(manager) not in in_post(team)}
            | {team for team in teams if not on_file(team)}
            | absent)
        if wanted:
            time.sleep(delay)
        for i, team in enumerate(wanted):
            slug, cid = teams[team]
            try:
                tenures = _parse_manager_history(_get_page(f"{TM_BASE}/{slug}/mitarbeiterhistorie/verein/{cid}"))
            except requests.RequestException as e:  # not a refusal: this club's page only
                summary["unread"].append(team)
                log.warning("Manager history: %s's page could not be fetched (%s: %s); its rows on file are kept",
                            team, type(e).__name__, e)
                time.sleep(delay)
                continue
            time.sleep(delay)
            summary["fetched"].append(team)
            held = on_file(team)
            if not tenures or (not full and len(tenures) < held):
                summary["unparsed"].append(team)
                log.warning("Manager history: %s's page parsed to %d tenure(s) where the file holds %d; "
                            "its rows on file are kept", team, len(tenures), held)
                continue
            before = in_post(team)
            stamp = now_utc().isoformat(timespec="seconds")
            df = _replace_club_rows(df, [{"team": team, **t, "tm_club_id": cid, "source": "transfermarkt",
                                          "fetched_at": stamp} for t in tenures], team)
            _write_cache(path, df)
            if in_post(team) != before:
                summary["changed"].append(team)
            if team in named and _manager_key(named[team]) not in in_post(team):
                summary["unconfirmed"].append(team)
                log.warning("Manager history: the league's page has %s at %s, the club's own page does not yet",
                            named[team], team)
            elif team in absent and in_post(team):
                summary["unconfirmed"].append(team)
                log.warning("Manager history: the league's page lists nobody at %s, the club's own page still has "
                            "somebody in post", team)
            if len(wanted) > 10 and (i + 1) % 10 == 0:
                log.info("Manager history: %d/%d clubs", i + 1, len(wanted))
    except TransfermarktBlocked as e:
        summary["blocked"], summary["error"] = True, str(e)
        log.warning("Manager history: Transfermarkt refused (%s); %d club(s) fetched before it", e, len(summary["fetched"]))
    except requests.RequestException as e:  # the league's page itself
        summary["error"] = f"the league's managers page could not be read ({type(e).__name__}: {e})"
        log.warning("Manager history: %s", summary["error"])
    summary["rows"] = 0 if df is None else len(df)
    summary["missing"] = sorted(team for team in teams if not on_file(team))
    summary["confirmed"] = (not summary["blocked"] and not summary["error"] and path.exists()
                            and not _managers.manager_open_ends(summary))
    return _record_manager_refresh(league, summary)


def _record_manager_refresh(league: str, summary: dict) -> dict:
    """Write the run's summary beside the history; ``confirmed_at`` is this
    run's time when it confirmed the file, else the last time one did."""
    from config import managers as _managers
    from config.settings import atomic_write_json
    from scripts.utils.match_timing import now_utc

    now = now_utc().isoformat(timespec="seconds")
    last = _managers.manager_history_status(league).get("confirmed_at")
    status = {**summary, "checked_at": now, "confirmed_at": now if summary["confirmed"] else last}
    try:
        atomic_write_json(_managers.manager_history_status_file(league), status)
    except OSError as e:
        log.warning("Manager history: the refresh status could not be written (%s)", e)
    return summary
