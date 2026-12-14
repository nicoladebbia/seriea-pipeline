"""The priced-row record: every row the pick engine priced at T-30, kept and graded.

Until 2026-12-14 ``picks.build_picks`` built about 600 rows a match, priced some
250 of them, journaled the headline and a handful of in-band angles on paper,
and forgot the rest: hundreds of priced player rows a round were shown once and
never graded. Nobody could say how often a row the engine called +6% landed, at
which tier, for a starter or a substitute, on a confirmed eleven or a predicted
one. The pick journal held 200 rows after three months, 28 of them on the
busiest prop market, against a promotion bar of 50 settled per market.

This is not a second scanner and not a record of bets. It prices nothing: it
keeps the pick engine's OWN annotated rows (``build_picks`` hands over the
objects the line and the paper journal read), and it stakes nothing: the record
of bets is the journal, and what promotes a market is the paper journal's
settled record against ``market_promotion.PROMOTION_BAR``. What this adds is the
measurement behind that: the whole priced slate, graded by the pick journal's
own grader (``picks.SettlingRun``), so "what could be bet on" has a hit rate, a
calibration against the price and a return per pre-declared policy.

The table (``PRICED_ROWS_PATH``), one row per fixture and price key:

- ``record`` (the T-30 build, fixtures inside the journal window with their
  kickoff ahead): a later run before kickoff REPLACES a fixture's rows and keeps
  each key's FIRST price and time (``first_odds`` / ``first_priced_at``), so a
  line's movement can be read once a match has several captures. A key the
  newest run no longer prices is kept, dated and marked ``superseded``: it is in
  no count of the report (a run that read half the prices would otherwise wipe
  a match's rows). A started match is frozen: no run rewrites it.
- ``grade_pending`` (the settlement job, beside ``picks.settle_picks``): status,
  what it was graded on, and the closing price when a capture later than the
  row's own exists. What cannot be graded yet stays pending and is counted once.
- ``report``: a pure function of the table. Hit rate against the model's and the
  price's probability, and the return of three policies at one unit a row, with
  the FIXTURE as the unit of every z: the rows of one match share one match.

One writer per step, one file lock, and a table that cannot be read is never
written over (``PricedRowsUnreadable``).
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import math
from datetime import UTC, datetime
from statistics import mean, pstdev
from typing import Any

from config.settings import DATA_DIR

log = logging.getLogger(__name__)

PRICED_ROWS_PATH = DATA_DIR / "betting" / "priced_rows.parquet"
REPORT_PATH = DATA_DIR / "betting" / "priced_rows_report.json"
_LOCK_NAME = ".priced_rows.lock"

# A row says which model made its number when it carries one of these keys. No
# row does today (2026-12-14). A player row the learned model priced
# (``basis`` "model") is stamped with the fit in use (``_fit_in_use``); every
# other row's stamp is blank until its model stamps its rows.
MODEL_STAMP_KEYS = ("model_stamp", "model_version", "trained_at")
PLAYER_MODEL_BASIS = "model"

GRADED = ("won", "lost", "push", "void")

# name -> kind. The kinds are the parquet's own types; a blank is a null, never 0.
COLUMNS: dict[str, str] = {
    # the fixture
    "row_key": "str",
    "fixture_id": "str",  # "{date}_{home}_{away}", the id the grader looks a match up by
    "match": "str",
    "date": "str",
    "kickoff_utc": "str",
    "league": "str",
    "home_team": "str",
    "away_team": "str",
    # the bet, as the model row names it
    "group": "str",
    "bet_type": "str",
    "selection": "str",
    "side": "str",
    "line": "float",
    "player": "str",
    "team": "str",
    "family": "str",  # picks.outcome_family: the lines of one count are one outcome
    # the key it was priced under (the feed's own spelling of the player)
    "market": "str",
    "price_selection": "str",
    "price_point": "float",
    "price_player": "str",
    # the model's number, as the row carried it
    "model_prob": "float",
    "push_prob": "float",
    "tier": "str",
    "skill": "float",
    "source": "str",
    "basis": "str",
    "role": "str",
    "lineup": "str",
    "start_pct": "float",
    "start_prob": "float",
    "thin_history": "bool",
    "model_stamp": "str",
    # the price
    "odds": "float",
    "book": "str",
    "n_books": "int",
    "avg_odds": "float",
    "other_odds": "float",
    "fair_prob": "float",
    "edge_pct": "float",
    "rank": "int",
    "in_band": "bool",
    "overconfident": "bool",
    "longshot": "bool",
    "thin": "bool",
    "priced_at": "str",
    "price_source": "str",
    "takeable": "bool",
    "why_not_takeable": "str",
    # the captures
    "first_odds": "float",
    "first_priced_at": "str",
    "first_recorded_at": "str",
    "recorded_at": "str",
    "n_captures": "int",
    "superseded": "bool",
    # the grade
    "status": "str",
    "actual": "str",
    "result_score": "str",
    "graded_at": "str",
    "closing_odds": "float",
    "closing_priced_at": "str",
    "closing_checked_at": "str",
}
_REQUIRED = ("row_key", "fixture_id", "kickoff_utc", "status")

# The policies the report scores, declared before any row was graded. One unit
# a row at the row's last recorded price.
POLICIES: dict[str, str] = {
    "edge_ge_0": "every priced row with an edge of zero or more",
    "in_band": "every row inside the pick engine's band",
    "in_band_takeable": "every in-band row at a price a bet could have been taken at",
}

_EPS = 1e-6


class PricedRowsUnreadable(ValueError):
    """The table is on disk and cannot be used: damaged, or not this table.
    A writer that meets it writes nothing."""


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _table_lock():
    """One writer at a time. The lock sits beside the table it guards and is
    resolved at call time (a test points the table at its own folder)."""
    lock_path = PRICED_ROWS_PATH.parent / _LOCK_NAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


def _arrow_schema():
    import pyarrow as pa

    kinds = {"str": pa.string(), "float": pa.float64(), "int": pa.int64(), "bool": pa.bool_()}
    return pa.schema([(name, kinds[kind]) for name, kind in COLUMNS.items()])


def _read():
    """The table as an Arrow table of exactly ``COLUMNS`` (empty when no row has
    been recorded yet). Raises ``PricedRowsUnreadable`` for a file that is there
    and cannot be used: "nothing recorded" and "could not read it" are two
    answers, and only the first may be written over."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = _arrow_schema()
    if not PRICED_ROWS_PATH.exists():
        return schema.empty_table()
    try:
        table = pq.read_table(PRICED_ROWS_PATH)
    except Exception as e:  # noqa: BLE001 - whatever stops the read, the answer is the same
        raise PricedRowsUnreadable(f"{PRICED_ROWS_PATH.name} cannot be read ({type(e).__name__}: {e})") from e
    missing = [c for c in _REQUIRED if c not in table.column_names]
    if missing:
        raise PricedRowsUnreadable(f"{PRICED_ROWS_PATH.name} has no {', '.join(missing)} column")
    try:
        # a column added to COLUMNS after the file was written is blank in its rows
        columns = [
            table[f.name].cast(f.type) if f.name in table.column_names else pa.nulls(table.num_rows, f.type)
            for f in schema
        ]
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as e:
        raise PricedRowsUnreadable(f"{PRICED_ROWS_PATH.name} holds a column of another type ({e})") from e
    return pa.Table.from_arrays(columns, schema=schema)


def load_table():
    """The table as a frame (every column of ``COLUMNS``; empty when nothing has
    been recorded). Raises ``PricedRowsUnreadable`` like ``_read``."""
    return _read().to_pandas()


def read_table() -> tuple[Any, str | None]:
    """For a page: (frame, None), (None, None) when nothing has been recorded
    yet, or (None, why) for a table that cannot be read."""
    if not PRICED_ROWS_PATH.exists():
        return None, None
    try:
        return load_table(), None
    except PricedRowsUnreadable as e:
        return None, str(e)


def _blank(v: Any) -> bool:
    return v is None or v != v


def _typed(name: str, v: Any) -> Any:
    if _blank(v):
        return None
    kind = COLUMNS[name]
    if kind == "str":
        return str(v)
    if kind == "bool":
        return bool(v)
    return int(v) if kind == "int" else float(v)


def _records(df) -> list[dict]:
    """A frame's rows as dicts of plain values: a null is None (a float column
    of a frame holds NaN), an int is an int."""
    return [{name: _typed(name, row.get(name)) for name in COLUMNS} for row in df.to_dict("records")]


def _write(untouched, records: list[dict]) -> None:
    """Replace the table with ``untouched`` (an Arrow table of rows this writer
    did not change) plus ``records``. Its own temp file, then a rename: a reader
    never meets half a table, and two writers never share a temp name."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from config.settings import unique_tmp_path

    schema = _arrow_schema()
    changed = pa.Table.from_pylist(
        [{name: _typed(name, r.get(name)) for name in COLUMNS} for r in records], schema=schema
    )
    table = pa.concat_tables([untouched, changed]).sort_by(
        [("kickoff_utc", "ascending"), ("fixture_id", "ascending"), ("rank", "ascending")]
    )
    PRICED_ROWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = unique_tmp_path(PRICED_ROWS_PATH)
    try:
        pq.write_table(table, tmp)
        tmp.replace(PRICED_ROWS_PATH)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _split_rows(table, column: str, values: list[str]):
    """(the rows whose ``column`` is one of ``values`` as dicts, the rest as a table)."""
    import pyarrow as pa
    import pyarrow.compute as pc

    mask = pc.is_in(table[column], value_set=pa.array(values, type=pa.string()))
    return table.filter(mask).to_pylist(), table.filter(pc.invert(mask))


# ---------------------------------------------------------------------------
# One row
# ---------------------------------------------------------------------------
_THREE_WAY = ("home", "draw", "away")
_HT_FT = tuple(f"{a}/{b}" for a in "HDA" for b in "HDA")


def market_sides(key: tuple) -> list[tuple] | None:
    """Every outcome of the market a price key belongs to, the key included, or
    None when the feed's outcomes do not split the market into parts that add
    up to one (the three double chances overlap; the listed exact scores are
    some of the scores)."""
    market, sel, point, player = key
    if sel in ("over", "under"):
        return [(market, s, point, player) for s in ("over", "under")]
    if sel in ("yes", "no"):
        return [(market, s, point, player) for s in ("yes", "no")]
    if market in ("h2h", "h2h_h1"):
        return [(market, s, None, None) for s in _THREE_WAY]
    if market == "draw_no_bet":
        return [(market, s, None, None) for s in ("home", "away")]
    if market == "spreads" and point is not None and sel in ("home", "away"):
        return [key, (market, "away" if sel == "home" else "home", -point, None)]
    if market == "halftime_fulltime":
        return [(market, s, None, None) for s in _HT_FT]
    return None


def fair_price(book: dict[tuple, dict], key: tuple) -> tuple[float | None, float | None]:
    """(the other side's best price, the de-vigged probability of this side).

    The probability needs every outcome of the market priced: the sides' average
    prices (the best ones when a side has no average) go through the project's
    power de-vig (``inplay.devig``). None for a one-sided market: a player's
    "Over 1.5 shots" and "to score" are quoted with no other side, and a margin
    nobody can see is not taken off by a guess. Where part of the market is a
    refund (a whole Asian line, draw no bet) it is the probability of winning
    among the outcomes that are decided. The other side's price is given for a
    two-way market only."""
    from scripts.betting.inplay import devig

    sides = market_sides(key)
    if not sides or any(s not in book for s in sides):
        return None, None
    other = float(book[next(s for s in sides if s != key)]["odds"]) if len(sides) == 2 else None
    which = "avg" if all(book[s].get("avg") for s in sides) else "odds"
    fair = devig({s: float(book[s][which]) for s in sides})
    return other, (float(fair[key]) if len(fair) == len(sides) else None)


def fixture_id_of(match: str, date: str) -> str:
    """The canonical id the grader looks a match up by: its day and its clubs."""
    home, _, away = (match or "").partition(" vs ")
    return f"{str(date)[:10]}_{home}_{away}"


def _fit_in_use() -> str | None:
    """``trained_at`` of the player model in use: the fit that prices a fixture
    (``player_model.model_for``), read from the pointer the gates are held to
    (``player_predictions.floors_gates``). None with no fit on file. A record
    of rows is of the fit that made them: a market's graded rows are not one
    record across two fits."""
    from scripts.betting import player_model

    stamp = (player_model.read_pointer().get("current") or {}).get("trained_at")
    return str(stamp) if stamp else None


def _row(
    fixture: dict, row: dict, rank: int, feed: dict[str, list[str]], now: datetime, fit: str | None = None
) -> dict | None:
    """One annotated pick-engine row in the table's shape, or None for a row
    whose key cannot be rebuilt (it would have no price either). ``fit``: the
    player model in use, the stamp of a player row that model priced."""
    from scripts.betting import picks
    from scripts.betting.betting_unified import price_is_takeable

    key = picks.price_key_for_row(row)
    book_key = picks.book_key_for_row(row, feed)
    if key is None or book_key is None or row.get("odds") is None:
        return None
    book = fixture.get("book") or {}
    entry = book.get(book_key) or {}
    market, sel, point, player = key
    parts = picks.side_and_line(market, row.get("selection"))
    other, fair = fair_price(book, book_key)
    takeable, why = price_is_takeable(str(row.get("priced_at") or ""), now, str(row.get("price_source") or ""))
    fixture_id = fixture_id_of(fixture["match"], fixture["date"])
    stamp = next((str(row[k]) for k in MODEL_STAMP_KEYS if row.get(k)), None)
    if stamp is None and row.get("player") and row.get("basis") == PLAYER_MODEL_BASIS:
        stamp = fit
    return {
        "row_key": "|".join([fixture_id, market, str(sel), "" if point is None else f"{point:g}", player or ""]),
        "fixture_id": fixture_id,
        "match": fixture["match"],
        "date": str(fixture["date"])[:10],
        "kickoff_utc": fixture["kickoff"].astimezone(UTC).isoformat(),
        "league": fixture.get("league"),
        "home_team": fixture.get("home_team"),
        "away_team": fixture.get("away_team"),
        "group": row.get("group"),
        "bet_type": row.get("bet_type"),
        "selection": row.get("selection"),
        "side": parts[0] if parts else None,
        "line": parts[1] if parts else None,
        "player": row.get("player"),
        "team": row.get("team"),
        "family": "|".join(str(p) for p in picks.outcome_family(market, row.get("selection"), row.get("player"))),
        "market": market,
        "price_selection": str(book_key[1]),
        "price_point": book_key[2],
        "price_player": book_key[3],
        "model_prob": None if row.get("probability_pct") is None else float(row["probability_pct"]) / 100.0,
        "push_prob": None if row.get("push_pct") is None else float(row["push_pct"]) / 100.0,
        "tier": row.get("tier"),
        "skill": row.get("skill"),
        "source": row.get("source"),
        "basis": row.get("basis"),
        "role": row.get("role"),
        "lineup": row.get("lineup"),
        "start_pct": row.get("start_pct"),
        "start_prob": row.get("start_prob"),
        # the model's own flag: scored among men with a short record (its tier is that gate's)
        "thin_history": None if row.get("thin_history") is None else bool(row["thin_history"]),
        "model_stamp": stamp,
        "odds": row.get("odds"),
        "book": row.get("book"),
        "n_books": row.get("n_books"),
        "avg_odds": entry.get("avg"),
        "other_odds": other,
        "fair_prob": fair,
        "edge_pct": row.get("edge_pct"),
        "rank": rank,
        "in_band": row.get("in_band"),
        "overconfident": row.get("overconfident"),
        "longshot": row.get("longshot"),
        "thin": row.get("thin"),
        "priced_at": row.get("priced_at"),
        "price_source": row.get("price_source"),
        "takeable": takeable,
        "why_not_takeable": why or None,
        "first_odds": row.get("odds"),
        "first_priced_at": row.get("priced_at"),
        "first_recorded_at": now.isoformat(),
        "recorded_at": now.isoformat(),
        "n_captures": 1,
        "superseded": False,
        "status": "pending",
    }


def _rows_of(fixture: dict, now: datetime) -> list[dict]:
    """The fixture's priced rows in the table's shape, one per key (the
    best-ranked when two model rows meet one price)."""
    from scripts.betting import picks

    feed = picks._feed_players(fixture.get("book") or {})
    fit = _fit_in_use()
    out: dict[str, dict] = {}
    for rank, row in enumerate(fixture.get("rows") or []):
        built = _row(fixture, row, rank, feed, now, fit)
        if built is not None:
            out.setdefault(built["row_key"], built)
    return list(out.values())


def _at(value: Any) -> datetime | None:
    from scripts.utils.match_timing import to_utc

    return to_utc(value)


# ---------------------------------------------------------------------------
# Record (the T-30 build)
# ---------------------------------------------------------------------------
def record(fixtures: list[dict], *, now: datetime | None = None) -> dict:
    """Keep the priced rows of the fixtures a T-30 build is journaling.

    ``fixtures``: one dict per fixture as ``picks.build_picks`` makes it:
    ``match``, ``date``, ``kickoff`` (aware), ``league``, ``home_team``,
    ``away_team``, ``rows`` (the ranked, annotated rows) and ``book`` (the price
    book they were priced from). Returns what was done, for the slate file.

    A fixture whose kickoff has passed (the one on file or the one handed in) or
    that holds a graded row is frozen. Raises ``PricedRowsUnreadable`` and
    writes nothing when the table on disk cannot be read."""
    now = now or datetime.now(UTC)
    summary: dict[str, Any] = {
        "at": now.isoformat(),
        "fixtures": 0,
        "rows": 0,
        "new": 0,
        "repriced": 0,
        "superseded": 0,
        "frozen": [],
    }
    incoming: dict[str, list[dict]] = {}
    for fixture in fixtures:
        kickoff = fixture.get("kickoff")
        if kickoff is None or kickoff <= now:
            summary["frozen"].append(fixture.get("match"))
            continue
        rows = _rows_of(fixture, now)
        if rows:  # a run that priced nothing for a match replaces nothing
            incoming[rows[0]["fixture_id"]] = rows
    if not incoming:
        return summary
    with _table_lock():
        mine, others = _split_rows(_read(), "fixture_id", list(incoming))
        kept: list[dict] = []
        on_file: dict[str, dict[str, dict]] = {}
        for old in mine:
            on_file.setdefault(old["fixture_id"], {})[old["row_key"]] = old
        for fixture_id, rows in incoming.items():
            old_rows = on_file.get(fixture_id, {})
            if _started(old_rows.values(), now):
                summary["frozen"].append(rows[0]["match"])
                kept.extend(old_rows.values())
                continue
            for row in rows:
                was = old_rows.pop(row["row_key"], None)
                if was is None:
                    summary["new"] += 1
                    continue
                # the key's FIRST price and time stay; everything else is this run's
                row.update({k: was[k] for k in ("first_odds", "first_priced_at", "first_recorded_at")})
                another_capture = row["priced_at"] != was["priced_at"]
                row["n_captures"] = int(was["n_captures"] or 1) + (1 if another_capture else 0)
                if another_capture and row["odds"] != was["odds"]:
                    summary["repriced"] += 1
            for was in old_rows.values():  # this run priced no such row: kept, out of every count
                summary["superseded"] += 0 if was["superseded"] else 1
                was["superseded"] = True
            kept.extend(rows)
            kept.extend(old_rows.values())
            summary["fixtures"] += 1
            summary["rows"] += len(rows)
        if summary["fixtures"]:
            _write(others, kept)
    log.info(
        "Priced rows: %d rows of %d fixtures kept (%d new, %d repriced, %d no longer priced), %d frozen",
        summary["rows"],
        summary["fixtures"],
        summary["new"],
        summary["repriced"],
        summary["superseded"],
        len(summary["frozen"]),
    )
    return summary


def _started(rows, now: datetime) -> bool:
    """Has the match these rows are of kicked off, or been graded? Then no run
    rewrites them. A kickoff nobody can read is taken as passed."""
    for row in rows:
        kickoff = _at(row.get("kickoff_utc"))
        if kickoff is None or kickoff <= now or row.get("status") != "pending":
            return True
    return False


# ---------------------------------------------------------------------------
# Grade (the settlement job)
# ---------------------------------------------------------------------------
def _as_bet(row: dict) -> dict:
    """A row in the shape the pick journal's grader reads."""
    return {
        "match": row["match"],
        "date": row["date"],
        "league": row["league"],
        "market": row["market"],
        "selection": row["selection"],
        "extra": {"player": row["player"], "side": row["side"], "line": row["line"]},
    }


def _kept_result(row: dict) -> dict | None:
    """The full-time score an earlier pass kept on this row, as a result of the
    row's own day, or None. It goes to the grader for this row alone: put among
    the run's results (keyed by the two clubs) it would be read for the same
    pairing's rows of another season."""
    home_goals, dash, away_goals = str(row.get("result_score") or "").partition("-")
    if not (dash and home_goals.isdigit() and away_goals.isdigit()):
        return None
    return {"home_score": int(home_goals), "away_score": int(away_goals), "day": row["date"]}


def _closing(row: dict, book: dict[tuple, dict]) -> tuple[float | None, str | None]:
    """The last price before kickoff, when a capture later than the row's own
    exists: the feed's, read at the first settling pass after kickoff (the price
    files are the next round's a day later), else the row's own last price when
    it was recorded at more than one capture. (None, None) for a row priced
    once: its only price is its entry, and no movement is claimed."""
    mine, kickoff = _at(row.get("priced_at")), _at(row.get("kickoff_utc"))
    entry = book.get((row["market"], row["price_selection"], row["price_point"], row["price_player"]))
    theirs = _at((entry or {}).get("priced_at"))
    if entry and theirs and mine and kickoff and mine < theirs <= kickoff and float(entry["odds"]) > 1.0:
        return float(entry["odds"]), theirs.isoformat()
    if (row.get("n_captures") or 1) > 1:
        return row.get("odds"), row.get("priced_at")
    return None, None


def grade_pending(results: dict[str, dict] | None = None, *, now: datetime | None = None) -> dict:
    """Grade the pending rows of matches that have kicked off, with the pick
    journal's grader (``picks.SettlingRun``: full-time markets from the results,
    first-half markets from the goal timeline or ESPN, a player's from his row
    in the player table, a man who never entered void). A row that cannot be
    graded yet stays pending and is counted, once, in the summary. Rewrites the
    report when a row was graded. Raises ``PricedRowsUnreadable`` for a table
    that cannot be read.

    A full-time score a pass has read is kept on the row it could not grade
    yet (``result_score``): the settlement is handed the results of the last
    three days, and a half-time / full-time row can wait longer than that for
    the goal timeline. A later pass grades it on the score kept."""
    from scripts.betting import picks
    from scripts.betting.bet_journal import result_is_for_bet

    now = now or datetime.now(UTC)
    summary = {"due": 0, "graded": 0, "won": 0, "lost": 0, "push": 0, "void": 0, "ungradable": 0, "closing_prices": 0}
    if not PRICED_ROWS_PATH.exists():
        return summary
    pending, _rest = _split_rows(_read(), "status", ["pending"])
    due = [r for r in pending if (_at(r["kickoff_utc"]) or now) <= now]
    summary["due"] = len(due)
    if not due:
        return summary
    results = results or {}
    # the verdicts first, with no lock held: a first-half score may be asked of ESPN
    run = picks.SettlingRun(results)
    books: dict[str, dict[tuple, dict]] = {}
    changes: dict[str, dict] = {}
    for row in due:
        change: dict[str, Any] = {}
        if row["closing_checked_at"] is None:
            if row["fixture_id"] not in books:
                books[row["fixture_id"]] = picks.match_price_book(row["match"], row["league"] or "serie_a")
            closing, closing_at = _closing(row, books[row["fixture_id"]])
            change.update(
                {"closing_odds": closing, "closing_priced_at": closing_at, "closing_checked_at": now.isoformat()}
            )
        verdict = run.graded(_as_bet(row), kept=_kept_result(row))
        if verdict is None:
            summary["ungradable"] += 1
            res = results.get(row["match"])
            if row["result_score"] is None and res and res.get("home_score") is not None:
                if result_is_for_bet(res, row["date"]):
                    change["result_score"] = f"{int(res['home_score'])}-{int(res['away_score'])}"
        else:
            change.update(
                {
                    "status": verdict["outcome"],
                    "actual": verdict["actual"],
                    "result_score": verdict["score"],
                    "graded_at": now.isoformat(),
                }
            )
        if change:
            changes[row["row_key"]] = change
    if changes:
        with _table_lock():
            records, others = _split_rows(_read(), "row_key", list(changes))
            for row in records:
                change = changes[row["row_key"]]
                if row["status"] != "pending":  # another pass graded it while this one was asking
                    continue
                if row["closing_checked_at"] is not None:  # ... or read the close first: its answer stands
                    change = {k: v for k, v in change.items() if not k.startswith("closing_")}
                elif change.get("closing_odds") is not None:
                    summary["closing_prices"] += 1
                row.update(change)
                if change.get("status"):
                    summary["graded"] += 1
                    summary[change["status"]] += 1
            _write(others, records)
    if summary["graded"]:
        write_report(now=now)
    log.info(
        "Priced rows settle: %(graded)d graded (%(won)d W, %(lost)d L, %(push)d P, %(void)d V), "
        "%(ungradable)d not gradable yet, %(closing_prices)d closing prices",
        summary,
    )
    return summary


# ---------------------------------------------------------------------------
# What the health check asks (health_check.check_priced_rows)
# ---------------------------------------------------------------------------
def events_priced_on_file() -> list[dict]:
    """The Serie A events the per-event price file holds a bookmaker for:
    ``{match, kickoff}``, the kickoff the feed's own. These are the fixtures a
    T-30 run had prices to record."""
    from scripts.betting import picks

    store = picks._read(picks.PICK_MARKETS_RAW, {}) or {}
    if (store.get("league") or "serie_a") != "serie_a":
        return []
    out = []
    for event in (store.get("events") or {}).values():
        kickoff = _at(event.get("commence"))
        if kickoff is not None and event.get("bookmakers"):
            out.append({"match": f"{event.get('home')} vs {event.get('away')}", "kickoff": kickoff})
    return out


def holds_fixture(table, match: str, kickoff: datetime) -> bool:
    """Is a row of this fixture on file? Its clubs AND its day: the same two
    clubs meet again next season."""
    if table is None or table.empty:
        return False
    for stored in table.loc[table["match"] == match, "kickoff_utc"].unique():
        at = _at(stored)
        if at is not None and abs((at - kickoff).total_seconds()) <= 86400:
            return True
    return False


def overdue_player_rows(table, now: datetime, *, older_than_h: float, newer_than_days: float) -> dict:
    """The pending player rows of matches that kicked off between
    ``newer_than_days`` and ``older_than_h`` ago, asked of the grader as the
    settlement would ask: ``gradable`` could be graded now (the player table
    holds the man's row, or both squads' rows without him) and are still
    pending, which is a settlement step that is not running; ``waiting`` cannot
    be graded yet. ``matches`` names the fixtures of the gradable ones."""
    from scripts.betting import picks

    out: dict[str, Any] = {"gradable": 0, "waiting": 0, "matches": []}
    if table is None or table.empty:
        return out
    live = table[(table["status"] == "pending") & (table["superseded"] != True) & table["player"].notna()]  # noqa: E712
    run = picks.SettlingRun()
    for row in _records(live):
        kickoff = _at(row["kickoff_utc"])
        if kickoff is None:
            continue
        age_h = (now - kickoff).total_seconds() / 3600.0
        if not older_than_h <= age_h <= newer_than_days * 24.0:
            continue
        if run.graded(_as_bet(row)) is None:
            out["waiting"] += 1
            continue
        out["gradable"] += 1
        if row["match"] not in out["matches"]:
            out["matches"].append(row["match"])
    return out


# ---------------------------------------------------------------------------
# The report (a pure function of the table)
# ---------------------------------------------------------------------------
def _r(value: Any, digits: int) -> float | None:
    return None if value is None or value != value else round(float(value), digits)


def _fixture_sums(values, fixtures) -> list[float]:
    """The values added up per fixture: the unit of every z here."""
    return [float(v) for v in values.groupby(fixtures.astype(str)).sum().tolist()]


def _z(sums: list[float]) -> float | None:
    """z of the fixture sums (``market_promotion.z_of_clusters``, the gate's own
    formula); None when it cannot be taken (fewer than two fixtures, no spread)."""
    from scripts.betting.market_promotion import z_of_clusters

    if len(sums) < 2 or pstdev(sums) == 0:
        return None
    return round(z_of_clusters(sums), 2)


def _prepared(table):
    """The graded rows that are in the counts (not superseded), with the
    quantities every block reads."""
    import numpy as np
    import pandas as pd

    g = table[(table["superseded"] != True) & table["status"].isin(list(GRADED))].copy()  # noqa: E712
    odds = pd.to_numeric(g["odds"], errors="coerce")
    push = pd.to_numeric(g["push_prob"], errors="coerce").fillna(0.0)
    # of the outcomes that are decided: a refund is neither a hit nor a miss
    g["_p"] = (pd.to_numeric(g["model_prob"], errors="coerce") / (1.0 - push)).clip(_EPS, 1 - _EPS)
    g["_y"] = (g["status"] == "won").astype(float)
    g["_decided"] = g["status"].isin(["won", "lost"])
    g["_settled"] = g["status"].isin(["won", "lost", "push"])
    g["_profit"] = np.where(g["status"] == "won", odds - 1.0, np.where(g["status"] == "lost", -1.0, 0.0))
    g["_odds"] = odds
    g["_fair"] = pd.to_numeric(g["fair_prob"], errors="coerce").clip(_EPS, 1 - _EPS)
    g["_implied"] = (1.0 / pd.to_numeric(g["avg_odds"], errors="coerce").fillna(odds)).clip(_EPS, 1 - _EPS)
    g["_edge"] = pd.to_numeric(g["edge_pct"], errors="coerce")
    g["_in_band"] = g["in_band"] == True  # noqa: E712
    g["_takeable"] = g["takeable"] == True  # noqa: E712
    g["_family"] = g["fixture_id"].astype(str) + "|" + g["family"].astype(str)
    return g


def _versus(d, price_col: str) -> dict | None:
    """The model against a probability read off the price, on the same decided
    rows. A negative z: the model's loss is the lower one."""
    import numpy as np

    d = d[d[price_col].notna()]
    if d.empty:
        return None
    y, p, q = d["_y"], d["_p"], d[price_col]
    brier_p, brier_q = (p - y) ** 2, (q - y) ** 2
    ll_p = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll_q = -(y * np.log(q) + (1 - y) * np.log(1 - q))
    return {
        "rows": int(len(d)),
        "fixtures": int(d["fixture_id"].nunique()),
        "hit_rate": _r(y.mean(), 4),
        "mean_model_prob": _r(p.mean(), 4),
        "mean_price_prob": _r(q.mean(), 4),
        "brier_model": _r(brier_p.mean(), 4),
        "brier_price": _r(brier_q.mean(), 4),
        "brier_z": _z(_fixture_sums(brier_p - brier_q, d["fixture_id"])),
        "logloss_model": _r(ll_p.mean(), 4),
        "logloss_price": _r(ll_q.mean(), 4),
        "logloss_z": _z(_fixture_sums(ll_p - ll_q, d["fixture_id"])),
    }


def _policy(s) -> dict:
    """One unit on every row of ``s`` (settled rows: a push returns the stake, a
    void is not a bet). ROI per row; its standard error and z from the profit
    summed PER FIXTURE: the rows of a match are won and lost by one match, and
    the lines of one player's count (``families``) by one count."""
    n = int(len(s))
    out: dict[str, Any] = {
        "rows": n,
        "fixtures": int(s["fixture_id"].nunique()),
        "families": int(s["_family"].nunique()),
        "won": int((s["status"] == "won").sum()),
        "push": int((s["status"] == "push").sum()),
        "mean_odds": _r(s["_odds"].mean(), 3) if n else None,
        "profit_units": None,
        "roi_pct": None,
        "se_pp": None,
        "z": None,
        "z_per_row": None,
    }
    if not n:
        return out
    sums = _fixture_sums(s["_profit"], s["fixture_id"])
    per_row = [float(v) for v in s["_profit"].tolist()]
    spread = pstdev(sums) if len(sums) > 1 else None
    row_spread = pstdev(per_row) if n > 1 else 0.0
    out.update(
        {
            "profit_units": round(sum(per_row), 2),
            "roi_pct": round(100.0 * sum(per_row) / n, 1),
            # the fixture sums' spread carried to the per-row mean: roi / se = z
            "se_pp": round(100.0 * spread * math.sqrt(len(sums)) / n, 1) if spread is not None else None,
            "z": _z(sums),
            "z_per_row": round(mean(per_row) / (row_spread / math.sqrt(n)), 2) if row_spread > 0 else None,
            "note": f"{n} rows are {out['families']} outcome families on {out['fixtures']} fixtures",
        }
    )
    return out


def _reliability(d) -> list[dict]:
    """Model probability decile -> how often it landed (decided rows)."""
    if d.empty:
        return []
    bins = (d["_p"] * 10).astype(int).clip(0, 9)
    out = []
    for b, sub in d.groupby(bins):
        out.append(
            {
                "from": round(int(b) / 10, 1),
                "to": round((int(b) + 1) / 10, 1),
                "rows": int(len(sub)),
                "fixtures": int(sub["fixture_id"].nunique()),
                "mean_model_prob": _r(sub["_p"].mean(), 4),
                "hit_rate": _r(sub["_y"].mean(), 4),
            }
        )
    return out


def _block(g, *, reliability: bool = False) -> dict:
    # a row with no model probability on it (none is written today) is counted
    # in the outcomes and the policies and is in no probability score
    d = g[g["_decided"] & g["_p"].notna()]
    settled = g[g["_settled"]]
    out: dict[str, Any] = {
        "rows": int(len(g)),
        "fixtures": int(g["fixture_id"].nunique()),
        "families": int(g["_family"].nunique()),
        "won": int((g["status"] == "won").sum()),
        "lost": int((g["status"] == "lost").sum()),
        "push": int((g["status"] == "push").sum()),
        "void": int((g["status"] == "void").sum()),
        "hit_rate": _r(d["_y"].mean(), 4) if len(d) else None,
        "mean_model_prob": _r(d["_p"].mean(), 4) if len(d) else None,
        # against the de-vigged price, where the feed prices every side
        "vs_fair_price": _versus(d, "_fair"),
        # against 1 / price with the book's margin left in: the only price
        # probability a one-sided market has, and it overstates the event
        "vs_raw_price": _versus(d, "_implied"),
        "policies": {
            "edge_ge_0": _policy(settled[settled["_edge"] >= 0]),
            "in_band": _policy(settled[settled["_in_band"]]),
            "in_band_takeable": _policy(settled[settled["_in_band"] & settled["_takeable"]]),
        },
    }
    if reliability:
        out["reliability"] = _reliability(d)
    return out


def _split(g, column: str) -> dict[str, dict]:
    return {str(value): _block(sub) for value, sub in g.groupby(column, dropna=True) if len(sub)}


def report(table=None, *, now: datetime | None = None) -> dict:
    """What the graded rows say, from the table alone (``table``: the frame of
    ``load_table``; read from disk when not given).

    Per market, and per market by tier, role, line-up basis and the fit that
    made the number (``by_fit``: a player row's ``model_stamp``): the hit rate
    beside the model's and the price's probability, Brier and log-loss of the
    model against the price on the same rows, and the three ``POLICIES`` at one
    unit a row. Every z has the fixture as its unit. A superseded row and a
    pending one are in no number; a void is counted and stakes nothing."""
    now = now or datetime.now(UTC)
    if table is None:
        table = load_table()
    live = table[table["superseded"] != True]  # noqa: E712
    g = _prepared(table)
    players = g[g["player"].notna()]
    graded_at = [v for v in table["graded_at"].tolist() if not _blank(v)]
    recorded_at = [v for v in table["recorded_at"].tolist() if not _blank(v)]
    markets = {}
    for market, sub in g.groupby("market"):
        markets[str(market)] = {
            "all": _block(sub, reliability=True),
            "by_tier": _split(sub, "tier"),
            "by_role": _split(sub, "role"),
            "by_lineup": _split(sub, "lineup"),
            "by_fit": _split(sub, "model_stamp"),
        }
    return {
        "generated_at": now.isoformat(),
        "table": {
            "rows": int(len(live)),
            "fixtures": int(live["fixture_id"].nunique()),
            "graded": int(len(g)),
            "fixtures_graded": int(g["fixture_id"].nunique()),
            "pending": int((live["status"] == "pending").sum()),
            "superseded": int(len(table) - len(live)),
            "first_recorded_at": min(recorded_at) if recorded_at else None,
            "last_recorded_at": max(recorded_at) if recorded_at else None,
            "last_graded_at": max(graded_at) if graded_at else None,
        },
        "policies": dict(POLICIES),
        "all": _block(g, reliability=True),
        "players": _block(players, reliability=True),
        "markets": markets,
    }


def write_report(*, now: datetime | None = None) -> dict:
    """The report of the table on disk, written to ``REPORT_PATH``."""
    from config.settings import atomic_write_json

    rep = report(now=now)
    atomic_write_json(REPORT_PATH, rep)
    return rep


# ---------------------------------------------------------------------------
# The board (the Money page and Telegram /props read this one function)
# ---------------------------------------------------------------------------
_CACHE: dict[tuple, tuple] = {}

OPEN_FIELDS = (
    "match",
    "kickoff_utc",
    "player",
    "team",
    "bet_type",
    "selection",
    "market",
    "model_prob",
    "odds",
    "book",
    "n_books",
    "edge_pct",
    "in_band",
    "longshot",
    "overconfident",
    "tier",
    "skill",
    "role",
    "lineup",
    "start_prob",
    "priced_at",
    "price_source",
    "first_odds",
    "first_priced_at",
    "n_captures",
)


def _table_and_report() -> tuple[Any, dict | None, str | None]:
    """(table, its report, problem), the report kept per version of the file: a
    page asks every minute and the table changes at a T-30 run or a settlement."""
    if not PRICED_ROWS_PATH.exists():
        return None, None, None
    stat = PRICED_ROWS_PATH.stat()
    key = (str(PRICED_ROWS_PATH), stat.st_mtime_ns, stat.st_size)
    if key not in _CACHE:
        table, problem = read_table()
        if problem:
            return None, None, problem
        _CACHE.clear()
        _CACHE[key] = (table, report(table))
    table, rep = _CACHE[key]
    return table, rep, None


def open_rows(table, now: datetime, *, players_only: bool = True) -> list[dict]:
    """The rows of fixtures still to play with a positive edge, best first by
    the pick engine's own order (``picks.rank_key``). Whether the price can
    still be taken is asked now, not read from the row: a price recorded two
    hours ago has aged since."""
    from scripts.betting import picks
    from scripts.betting.betting_unified import price_is_takeable

    live = table[(table["status"] == "pending") & (table["superseded"] != True)]  # noqa: E712
    if players_only:
        live = live[live["player"].notna()]
    out = []
    for row in _records(live):
        kickoff = _at(row["kickoff_utc"])
        if kickoff is None or kickoff <= now or row["edge_pct"] is None or row["edge_pct"] <= 0:
            continue
        takeable, why = price_is_takeable(str(row["priced_at"] or ""), now, str(row["price_source"] or ""))
        view = {k: row[k] for k in OPEN_FIELDS}
        view.update(
            {
                "fair_odds": round(1.0 / row["model_prob"], 2) if row["model_prob"] else None,
                "takeable": takeable,
                "why_not_takeable": why or None,
                "_rank": picks.rank_key(
                    {
                        "overconfident": bool(row["overconfident"]),
                        "longshot": bool(row["longshot"]),
                        "in_band": bool(row["in_band"]),
                        "tier": row["tier"],
                        "thin": bool(row["thin"]),
                        "edge_pct": row["edge_pct"],
                    }
                ),
            }
        )
        out.append(view)
    out.sort(key=lambda v: v["_rank"])
    for view in out:
        del view["_rank"]
    return out


def board(
    now: datetime | None = None, *, promo_markets: dict[str, dict] | None = None, hide: tuple[str, ...] = ()
) -> dict:
    """What a person reads: the player rows open now, then every market's graded
    record beside its paper journal's record against the promotion bar.

    ``promo_markets``: the promotion state's ``markets`` (read from
    ``market_promotion.load_state`` when not given; a page that already holds
    the state hands it in). ``hide``: market keys left out (the Money page shows
    no 1X2), counted in ``hidden``. Nothing here is written."""
    from scripts.betting import picks
    from scripts.betting.market_promotion import MARKET_NAMES_IT, PROMOTION_BAR, load_state

    now = now or datetime.now(UTC)
    out: dict[str, Any] = {
        "problem": None,
        "window_h": picks.PICK_JOURNAL_WINDOW_H,
        "bar": dict(PROMOTION_BAR),
        "policies": dict(POLICIES),
        "table": None,
        "open": [],
        "markets": [],
        "players": None,
        "hidden": 0,
    }
    table, rep, problem = _table_and_report()
    if problem:
        out.update({"problem": problem, "open": None, "markets": None})
        return out
    if table is None or rep is None:
        return out
    if promo_markets is None:
        promo_markets = load_state().get("markets") or {}
    markets = []
    for key, blocks in rep["markets"].items():
        if key in hide:
            out["hidden"] += 1
            continue
        gate = promo_markets.get(key) or {}
        paper = gate.get("paper") or {}
        markets.append(
            {
                "key": key,
                "name": MARKET_NAMES_IT.get(key, key),
                "player_market": key.startswith("player_"),
                # the paper journal's settled record, the one the bar reads
                "gate": {
                    "status": gate.get("status"),
                    "distance": gate.get("distance"),
                    "n": paper.get("n"),
                    "n_fixtures": paper.get("n_fixtures"),
                    "roi_pct": paper.get("roi_pct") if paper.get("n") else None,
                    "z": paper.get("z") if paper.get("n") else None,
                    "z_per_bet": paper.get("z_per_bet") if paper.get("n") else None,
                }
                if gate
                else None,
                "record": blocks["all"],
                "by_tier": blocks["by_tier"],
                "by_role": blocks["by_role"],
                "by_lineup": blocks["by_lineup"],
            }
        )
    markets.sort(key=lambda m: (not m["player_market"], -m["record"]["rows"], m["key"]))
    out.update(
        {
            "table": rep["table"],
            "open": [r for r in open_rows(table, now) if r["market"] not in hide],
            "markets": markets,
            "players": rep["players"],
        }
    )
    return out


def _pct(x: float | None, digits: int = 0) -> str:
    return "-" if x is None else f"{100 * x:.{digits}f}%"


def board_card(b: dict | None = None, *, html: bool = True, top: int = 8) -> str:
    """The board as a compact text card (Telegram /props): the best open player
    rows, then each prop market's graded rows and its paper record against the
    bar. Italian, like the /record card it sits beside."""
    from html import escape

    b = b if b is not None else board()
    bold = ("<b>", "</b>") if html else ("", "")
    it = ("<i>", "</i>") if html else ("", "")

    def esc(s: Any) -> str:
        return escape(str(s)) if html else str(s)

    if b.get("problem"):
        return f"{bold[0]}Props{bold[1]}\nLa tabella delle righe prezzate non si legge: {esc(b['problem'])}"
    lines = [f"{bold[0]}Props{bold[1]} · ogni riga prezzata, carta"]
    rows = b.get("open") or []
    if rows:
        lines.append(f"{bold[0]}Aperte ora{bold[1]} ({len(rows)} con margine positivo)")
        for r in rows[:top]:
            xi = {"confirmed": "XI ufficiale", "predicted": "XI prevista", "recent": "ultima XI"}.get(
                r.get("lineup") or "", ""
            )
            price = f"@{r['odds']:.2f} {esc(r.get('book') or '')}".strip()
            flag = "" if r.get("takeable") else " · prezzo non prendibile"
            band = "" if r.get("in_band") else " · fuori banda"
            lines.append(
                f"• {esc(r.get('player'))} · {esc(r.get('bet_type'))} {esc(r.get('selection'))} {price} · "
                f"noi {_pct(r.get('model_prob'))} · {r['edge_pct']:+.1f}% · [{esc(r.get('tier') or '-')}]"
                f"{' · ' + xi if xi else ''}{band}{flag}"
            )
        if len(rows) > top:
            lines.append(f"{it[0]}… e altre {len(rows) - top}{it[1]}")
    else:
        lines.append(
            f"{it[0]}Nessuna riga aperta: i prezzi dei giocatori si registrano nelle ultime "
            f"{b['window_h']:g} ore prima del calcio d'inizio.{it[1]}"
        )
    props = [m for m in (b.get("markets") or []) if m["player_market"]]
    if props:
        bar = b["bar"]
        lines.append(
            f"{bold[0]}Record{bold[1]} · soglia {bar['min_settled']} carta, ROI > 0, z ≥ {bar['min_z']:.1f} per partita"
        )
    for m in props:
        rec, pol = m["record"], m["record"]["policies"]["in_band"]
        roi = "-" if pol["roi_pct"] is None else f"{pol['roi_pct']:+.1f}%"
        if pol["se_pp"] is not None:
            roi += f" ± {pol['se_pp']:.1f}"
        z = "" if pol["z"] is None else f" (z {pol['z']:+.2f})"
        gate = m.get("gate") or {}
        paper = f"carta {esc(gate['distance'])}" if gate.get("distance") else "carta: nessuna liquidata"
        lines.append(
            f"📝 {bold[0]}{esc(m['name'])}{bold[1]} {rec['rows']} righe / {rec['fixtures']} partite · "
            f"centrate {_pct(rec['hit_rate'])} (modello {_pct(rec['mean_model_prob'])}) · "
            f"in banda {pol['rows']}: ROI {roi}{z} · {it[0]}{paper}{it[1]}"
        )
    if not props:
        lines.append(f"{it[0]}Nessuna riga di un giocatore ancora liquidata.{it[1]}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--grade", action="store_true", help="grade pending rows from the tables on disk (no results dict)")
    ap.add_argument("--report", action="store_true", help="rewrite and print the report")
    a = ap.parse_args()
    if a.grade:
        print(json.dumps(grade_pending(), indent=1))
    elif a.report:
        print(json.dumps(write_report(), indent=1, default=str))
    else:
        print(board_card(html=False))
