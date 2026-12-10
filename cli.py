"""CLI entry point for the Serie A pipeline.

The commands a person runs by hand. Everything scheduled goes through launchd
(``config/launchd/``); the daily ingest of the match record is
``python -m scripts.data.build_espn_record --refresh``.
"""

import logging

import click

from storage.paths import ensure_dirs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("seriea")


@click.group()
def main():
    """Serie A pipeline: the data on file, the feature frame, the served models."""
    ensure_dirs()


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@main.command()
@click.option("--season", default=None, help="A finished season, e.g. 2024-2025 (default: the one being played)")
def fetch_odds(season: str | None):
    """The season's results-and-prices file from football-data.co.uk.

    The season being played is asked for again when the copy on disk is old; a
    finished season is read from disk and downloaded only when it is missing.
    """
    from config.settings import get_current_season
    from scraper.odds import download_odds, refresh_season_file

    if season is None or season == get_current_season():
        report = refresh_season_file()
        click.echo(f"{report['season']}: {report['status']} ({report.get('rows_after')} matches on file)"
                   + (f" [{report['error']}]" if report.get("error") else ""))
        return
    df = download_odds(season)
    click.echo(f"{season}: {len(df)} matches on file")


@main.command()
def fetch_weather():
    """Fetch the measured weather of every played match not on file yet (Open-Meteo)."""
    import pandas as pd

    from scraper.weather import fetch_weather_for_matches
    from storage.paths import parsed_path

    matches_path = parsed_path("matches")
    if not matches_path.exists():
        log.error(
            "matches.parquet not found. It is produced by `python cli.py import-historical` and filled by "
            "`python -m scripts.data.build_espn_record --refresh`."
        )
        return

    matches = pd.read_parquet(matches_path)
    log.info("Fetching weather for %d matches", len(matches))
    weather = fetch_weather_for_matches(matches)
    log.info("Weather data: %d rows x %d columns", len(weather), len(weather.columns))


@main.command()
@click.option("--season", default=None, help="Season to scrape (default: the one the transfer market is working on)")
def fetch_transfers(season: str | None):
    """Scrape squad values and transfers from Transfermarkt."""
    from config.settings import transfer_season
    from scraper.transfermarkt import scrape_prior_season_squads, scrape_squad_market_values, scrape_transfers

    # The scheduled job's own default: from 1 June the season about to start.
    season = season or transfer_season()
    log.info("Scraping market values for %s", season)
    mv = scrape_squad_market_values(season)
    log.info("Market values: %d players", len(mv))
    prior = scrape_prior_season_squads(season)
    log.info("Prior-season squads of clubs new to the league: %d players", len(prior))

    log.info("Scraping transfers for %s", season)
    tr = scrape_transfers(season)
    log.info("Transfers: %d records", len(tr))


@main.command()
def import_historical():
    """Start the match table from football-data.co.uk's results (Serie A, 2005-06 on).

    Only for a folder with no match table, or one missing whole seasons: a
    match already on file is never touched. The ESPN record fills the rest
    (`python -m scripts.data.build_espn_record --refresh`).
    """
    from scraper.historical import import_all_historical

    report = import_all_historical()
    click.echo(f"Match table: {report['rows']} rows ({report['added']} added, "
               f"{report['on_file']} were on file) from {report['seasons']} seasons")
    for season, why in report["unreadable"].items():
        click.echo(f"  {season}: not imported ({why})")


@main.command()
def features():
    """Build the feature frame from the match record (about 40 s, every season)."""
    from features.build import build_features

    df = build_features()
    log.info("Feature table: %d rows x %d columns", len(df), len(df.columns))


@main.command()
def status():
    """The match record's tables and the feature frame: rows, columns, last written."""
    from datetime import datetime

    import pyarrow.parquet as pq

    from config.settings import DEFAULT_LEAGUE
    from scripts.data.build_espn_record import MATCHES_PATH, PLAYER_DIR_PATH, TABLES
    from storage.paths import features_path

    files = {
        "matches": MATCHES_PATH,
        **{name: path for name, (path, _) in TABLES.items()},
        "player profiles": PLAYER_DIR_PATH,
        "features": features_path(DEFAULT_LEAGUE),
    }
    for name, path in files.items():
        if not path.exists():
            click.echo(f"  {name}: no file at {path}")
            continue
        try:
            meta = pq.ParquetFile(path).metadata
        except (OSError, ValueError) as exc:
            click.echo(f"  {name}: {path} cannot be read ({type(exc).__name__}: {exc})")
            continue
        written = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        click.echo(f"  {name}: {meta.num_rows} rows x {meta.num_columns} columns, written {written}")


# ---------------------------------------------------------------------------
# The served models
# ---------------------------------------------------------------------------


@main.group()
def ml():
    """The served models: the matchweek retrain, a rollback, the retrain log.

    How the models are doing is `python scripts/diagnostics/print_model_status.py`.
    """


@ml.command()
@click.option("--check", is_flag=True, help="Say whether a retrain is due; train nothing")
@click.option("--force", is_flag=True, help="Retrain now, whatever the matchweek")
@click.option("--dry-run", is_flag=True,
              help="Train and gate; release nothing, leave the matchweek open. Not read-only: the frame is "
                   "rebuilt and replayed, the O/U candidates are kept under over_under/candidate/ and the "
                   "retrain log gets lines marked 'dry run'.")
def retrain(check: bool, force: bool, dry_run: bool):
    """The matchweek retrain: the 1X2 model, the xG regressors and the O/U models, each through its own gate."""
    from scripts.pipeline.weekly_retrain import (
        MATCHES_PER_MATCHWEEK,
        auto_retrain,
        get_matchweek_status,
        verdict_line,
    )

    if check:
        status = get_matchweek_status()
        if "error" in status:
            click.echo(f"Error: {status['error']}")
            return
        click.echo(f"Completed matchweeks: {status['completed_matchweeks']} ({status['total_matches']} matches)")
        if status["matches_in_progress"]:
            click.echo(f"MW {status['completed_matchweeks'] + 1} in progress: "
                        f"{status['matches_in_progress']}/{MATCHES_PER_MATCHWEEK} played")
        click.echo(f"Last retrained: MW {status['last_retrained_matchweek']}")
        click.echo(f"Needs retrain: {'YES' if status['needs_retrain'] else 'NO'}")
        return

    # One entry point, the scheduled job's own: the frame rebuild, the copy of
    # the models on file, the three gated trainers, the prediction refresh and
    # the record of the matchweek cannot diverge between the two.
    click.echo("Checking matchweek status...")
    result = auto_retrain(dry_run=dry_run, force=force)
    if result.get("action") == "skipped":
        click.echo(f"Skipped: {result.get('reason')}")
        return

    click.echo(f"\nRetrain: {verdict_line(result)}")
    if result.get("matchweek"):
        click.echo(f"Matchweek: {result['matchweek']}")
    for name, model in (result.get("models") or {}).items():
        why = model.get("error") or model.get("reason")
        if why:
            click.echo(f"  {name}: {why}")
    if result.get("predictions_refreshed_for"):
        click.echo(f"Predictions refreshed for: {', '.join(result['predictions_refreshed_for'])}")


@ml.command()
@click.option("--version", default=None, help="Kept copy to restore (default: the last one a retrain made)")
def rollback(version: str | None):
    """Put back the copy of the models kept before a retrain."""
    from scripts.pipeline.weekly_retrain import rollback as do_rollback

    success = do_rollback(version)
    if success:
        click.echo("Rollback complete.")
    else:
        click.echo("Rollback failed.")


@ml.command()
def retrain_history():
    """The retrain log: one line per trainer verdict and per run."""
    from scripts.pipeline.weekly_retrain import print_history

    print_history()


if __name__ == "__main__":
    # Allow running as a script from the seriea_pipeline directory
    main()
