"""Unified Bet Journal — single source of truth for all bets.

Stores bets from placement through settlement in a single JSON file
at data/betting/bet_journal.json. Replaces the fragmented 5-file system.

Schema per bet:
    bet_id, match, date, market, selection,
    model_prob, sharp_implied_prob, edge_pct,
    odds, bookmaker, avg_odds, pinnacle_odds,
    stake, confidence, factors,
    status (pending/won/lost/push/void),
    result_score, profit,
    closing_odds, clv_pct,
    placed_at, settled_at

Usage:
    python scripts/bet_journal.py pending       # List pending bets
    python scripts/bet_journal.py settled       # List settled bets
    python scripts/bet_journal.py stats         # P&L summary
    python scripts/bet_journal.py report        # Full weekly report
    python scripts/bet_journal.py settle        # Fetch results + auto-settle
"""

import contextlib
import fcntl
import inspect
import json
import logging
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Dict, List

from config.settings import atomic_write_json
from scripts.utils.match_timing import now_local, now_utc, to_utc

log = logging.getLogger(__name__)

# Canonical settled statuses. On-disk data uses "voided" (past tense); we
# accept "void" as a legacy alias on write and canonicalize to "voided".
_SETTLED_STATUSES = ("won", "lost", "push", "voided")
_VALID_SETTLE_INPUTS = ("won", "lost", "push", "void", "voided")


def _canon_settle_status(s: str) -> str:
    """Normalize 'void' -> 'voided' so the journal has one spelling on disk."""
    return "voided" if s == "void" else s


# Resolve paths relative to project root
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent.parent
DATA_DIR = _PROJECT_ROOT / "data"
JOURNAL_PATH = DATA_DIR / "betting" / "bet_journal.json"
# PAPER track: a gated league's candidates are journaled here with flat
# stakes so it can earn its deployment bar (50+ settled, CLV+) without a
# cent of real exposure. Deliberately a SEPARATE file: bankroll.json,
# history.json, risk state and every ROI/drift monitor derive from
# JOURNAL_PATH only, so paper entries can never contaminate real P&L.
PAPER_JOURNAL_PATH = DATA_DIR / "betting" / "paper_journal.json"


# =============================================================================
# FILE LOCKING — prevents race conditions between pipeline and auto_settle
# =============================================================================

_JOURNAL_LOCK_NAME = ".journal.lock"


def _journal_lock_path(journal_path: Path | None = None) -> Path:
    """The lock sits NEXT TO the journal it guards, resolved at call time.

    It used to be one constant under data/betting/, so a caller that pointed
    the journal somewhere else (every test does) still opened -- and so
    rewrote -- the live `.journal.lock`: 40 tests touched it in one suite run.
    Every real journal (bet, paper, picks, in-play) lives in data/betting/, so
    in production this is still the single `data/betting/.journal.lock` and
    the four of them keep sharing it.
    """
    return (journal_path or JOURNAL_PATH).parent / _JOURNAL_LOCK_NAME


def _with_journal_lock(func):
    """Decorator: acquire advisory file lock before journal read/write.

    The lock follows the wrapped function's own `journal_path` argument when
    it takes one (positional or keyword), else the default journal.
    """
    params = list(inspect.signature(func).parameters)
    path_idx = params.index("journal_path") if "journal_path" in params else None

    @wraps(func)
    def wrapper(*args, **kwargs):
        journal_path = kwargs.get("journal_path")
        if journal_path is None and path_idx is not None and len(args) > path_idx:
            journal_path = args[path_idx]
        with journal_lock(journal_path):
            return func(*args, **kwargs)

    return wrapper


@contextlib.contextmanager
def journal_lock(journal_path: Path | None = None):
    """Context-manager form of the journal lock. Use from external modules
    (e.g. scripts.betting.ledger) that need to hold the lock across multiple
    journal reads/writes without per-function-decorator granularity. Pass the
    journal being guarded when it is not this module's JOURNAL_PATH.
    """
    lock_path = _journal_lock_path(journal_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


# =============================================================================
# JOURNAL I/O
# =============================================================================


def _check_journal_shape(data) -> None:
    """ValueError for a file that parses and is not a journal.

    Every reader walks ``journal["bets"].values()`` and asks each row for its
    fields. A hand edit that leaves ``"bets": []`` or a row of ``null`` is as
    damaged as one that leaves a comma out, and until 2026-12-07 it was not
    marked: the readers raised AttributeError one by one (the live loop lost
    every poll to it, and sent its cards again at each), and a writer that
    got past them would have saved over it."""
    if not isinstance(data, dict):
        raise ValueError(f"holds a {type(data).__name__}, not a journal")
    bets = data.get("bets", {})
    if not isinstance(bets, dict):
        raise ValueError(f"its bets are a {type(bets).__name__}, not rows keyed by bet id")
    odd = next((key for key, row in bets.items() if not isinstance(row, dict)), None)
    if odd is not None:
        raise ValueError(f"bet {odd!r} is a {type(bets[odd]).__name__}, not a row")
    if not isinstance(data.get("metadata", {}), dict):
        raise ValueError(f"its metadata is a {type(data['metadata']).__name__}")


def _load_journal(journal_path: Path | None = None) -> Dict:
    """Load the journal file. Returns dict with 'metadata' and 'bets' keys.

    No file is an empty journal. A file that is on disk and cannot be parsed,
    or parses into something that is not a journal (_check_journal_shape),
    is an empty journal too, for a reader, with a WARNING, and it is MARKED
    (``metadata.unreadable``): _save_journal refuses a marked journal. Without
    the mark the next add_bet read "no bets", added its one and saved: the
    damaged file, every settled bet in it, replaced by a journal of one row
    (a hand edit that leaves a comma out is enough to damage it)."""
    journal_path = journal_path or JOURNAL_PATH
    fresh: Dict = {
        "metadata": {
            "created_at": now_utc().isoformat(),
            "version": 1,
        },
        "bets": {},
    }
    if not journal_path.exists():
        return fresh
    try:
        with open(journal_path) as f:
            data = json.load(f)
        _check_journal_shape(data)
    except (ValueError, OSError) as e:
        log.warning("Failed to load journal %s: %s", journal_path.name, e)
        fresh["metadata"]["unreadable"] = f"{journal_path.name}: {type(e).__name__}: {e}"
        return fresh
    # Ensure required structure
    if "bets" not in data:
        data["bets"] = {}
    if "metadata" not in data:
        data["metadata"] = {}
    return data


class JournalUnreadable(ValueError):
    """The journal file is on disk and cannot be parsed."""


def _load_journal_strict(journal_path: Path | None = None) -> Dict:
    """The journal, or JournalUnreadable for a file that cannot be parsed.

    For a reader that would DROP or REPLACE something on "no bets": the live
    loop cut ``bet_tracking`` to the rows a journal bet stood behind, and a
    damaged journal answered "no bets" like an empty one, so every row on
    /live went with it (2026-12-07)."""
    journal = _load_journal(journal_path)
    unreadable = (journal.get("metadata") or {}).get("unreadable")
    if unreadable:
        raise JournalUnreadable(f"the journal on disk could not be read ({unreadable})")
    return journal


def _save_journal(journal: Dict, journal_path: Path | None = None):
    """Save journal to disk atomically. Refuses a journal that was handed out
    for a file that could not be read (see _load_journal)."""
    journal_path = journal_path or JOURNAL_PATH
    unreadable = (journal.get("metadata") or {}).get("unreadable")
    if unreadable:
        raise JournalUnreadable(f"the journal on disk could not be read ({unreadable}); it is not written over")
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    journal["metadata"]["updated_at"] = now_utc().isoformat()
    journal["metadata"]["total_bets"] = len(journal["bets"])

    atomic_write_json(journal_path, journal, indent=2, default=str)


def get_clv_lookup() -> Dict[str, float]:
    """Build a CLV lookup table by market type.

    Returns dict mapping market_type → average CLV%.
    Used to gate bets: if a market type has historically negative CLV,
    we're betting into adverse moves and should block.

    Markets with <5 settled bets return None (insufficient data).
    """
    journal = _load_journal()
    from collections import defaultdict

    market_clvs: Dict[str, list] = defaultdict(list)

    for bet in journal["bets"].values():
        if bet.get("status") not in ("won", "lost", "push"):
            continue
        clv = bet.get("clv_pct")
        if clv is None:
            continue
        market = (bet.get("market") or "unknown").upper()
        # Normalize market names
        if market in ("H2H", "MONEYLINE"):
            market = "1X2"
        market_clvs[market].append(clv)

    result = {}
    for market, clvs in market_clvs.items():
        if len(clvs) >= 5:
            result[market] = round(sum(clvs) / len(clvs), 2)
        # else: insufficient data, don't include

    return result


# Ordered by sharpness. BOTH ends of the movement subtraction pick the
# highest-preference book PRESENT, never the first one in list order — the entry
# price and the closing price are read from two different code paths, and if they
# disagree on which book to quote the movement number is silently never computed.
SHARP_BOOK_PREFERENCE = ("Pinnacle", "Pinnacle Sports", "BetCRIS", "CRIS", "Matchbook")
SHARP_CLOSING_BOOKS = set(SHARP_BOOK_PREFERENCE)
SHARP_BOOKMAKERS = SHARP_CLOSING_BOOKS  # the name clv_capture has always used


def preferred_sharp(names) -> str | None:
    """The sharpest book among `names`, or None."""
    present = set(names or ())
    return next((b for b in SHARP_BOOK_PREFERENCE if b in present), None)


def movement_pair(bet: Dict) -> tuple:
    """(entry_price, closing_price) when BOTH came from the same sharp book.

    `pinnacle_odds` is not a usable entry price for this: on an O/U alternate
    line the scanner never finds a named sharp book (the synthesized totals
    entry carries a fabricated one) and falls back to the market MEAN, which it
    then stores under that name. Measured 2026-09-08, Pinnacle vs the same-instant
    mean runs -0.55pp on 8 of 9 lines — an order of magnitude above the movement
    it would be read as. So the movement leg requires a NAMED entry book, and it
    must be the same book that quoted the close.
    """
    close_book = closing_book(bet)
    if not close_book or (bet.get("entry_sharp_book") or "") != close_book:
        return None, None
    entry, closing = bet.get("entry_sharp_odds"), bet.get("closing_odds")
    if not entry or entry <= 1.0 or not closing or closing <= 1.0:
        return None, None
    return entry, closing


def closing_book(bet: Dict) -> str | None:
    """The book whose price is stored in `closing_odds`, when it is a sharp one.

    `clv_capture` tags its source `"...[Pinnacle]"`; a market mean is tagged
    `[market_mean]` and a summary-field fallback carries no tag at all. Both of
    those are a DIFFERENT reference from the sharp quote taken at entry, so they
    are not eligible for a movement number. Rows captured before the tag existed
    return None and are ineligible too — fail closed.
    """
    src = bet.get("closing_source") or ""
    if src.endswith("]") and "[" in src:
        book = src[src.rindex("[") + 1 : -1]
        return book if book in SHARP_CLOSING_BOOKS else None
    return None


def _compute_clv(bet: Dict) -> None:
    """Compute the closing-line numbers for a settled bet.

    Two DIFFERENT quantities, deliberately in two fields — they were one field
    until 2026-09-08 and the mix made the ladder's quality leg meaningless:

    `clv_pct` — beat-the-close: our price against the closing price, as a
    percentage return. Requires `closing_odds`. This is the number `/record`
    shows and the one bettors mean by CLV. It contains the same-moment book
    spread (we take best-of-N, the close is one sharp book), so on this journal
    it runs ~+2.1% almost deterministically: 0 of 86 O/U rows negative.

    `clv_move_pct` — how the SHARP line moved between our entry and the close,
    in percentage points of implied probability, same book at both ends. This is
    the half that carries information about the SELECTION rather than about our
    shopping, and the only half with real negative mass (12/48 and 8/38). It is
    what the incumbent stake ladder reads.

    `entry_edge_vs_sharp_pct` — no closing line exists, so this is not CLV at
    all: it is the entry edge against Pinnacle, restated. It used to be written
    into `clv_pct` and counted as closing-line value.
    """
    placed_odds = bet.get("odds")
    if not placed_odds or placed_odds <= 1.0:
        return

    placed_implied = 1.0 / placed_odds
    closing_odds = bet.get("closing_odds")

    if closing_odds and closing_odds > 1.0:
        bet["clv_pct"] = round(((placed_odds / closing_odds) - 1.0) * 100, 2)
        entry_sharp, closing = movement_pair(bet)
        if entry_sharp:
            bet["clv_move_pct"] = round((1.0 / closing - 1.0 / entry_sharp) * 100, 2)
        return

    # No closing line. What we have is the entry edge against the sharp price —
    # an entry-time quantity with no information about how the line moved.
    sharp_prob = bet.get("sharp_implied_prob")
    if sharp_prob and sharp_prob > 0:
        bet["entry_edge_vs_sharp_pct"] = round((sharp_prob - placed_implied) * 100, 2)
        return


@_with_journal_lock
def backfill_clv() -> Dict:
    """Backfill CLV for all settled bets that have the required data.

    Returns dict with counts of bets updated.
    """
    journal = _load_journal()
    updated = 0

    for bet_id, bet in journal["bets"].items():
        if bet.get("status") not in ("won", "lost", "push"):
            continue
        before = (bet.get("clv_pct"), bet.get("clv_move_pct"), bet.get("entry_edge_vs_sharp_pct"))
        relocated = False
        if bet.get("clv_pct") is not None and not bet.get("closing_odds"):
            # Written by the old rule, which put the entry-vs-sharp edge into
            # clv_pct and called it closing-line value. Move the STORED value to
            # its own name rather than recomputing: the quantity is unchanged,
            # only its name was wrong, and the inputs may have moved since.
            bet["entry_edge_vs_sharp_pct"] = bet.pop("clv_pct")
            relocated = True
        if bet.get("clv_pct") is None and not relocated:
            _compute_clv(bet)
        elif bet.get("clv_move_pct") is None:
            # clv_pct already stands (a displayed metric — not rewritten here);
            # fill only the movement half, which never existed before.
            entry_sharp, closing = movement_pair(bet)
            if entry_sharp:
                bet["clv_move_pct"] = round((1.0 / closing - 1.0 / entry_sharp) * 100, 2)
        if (bet.get("clv_pct"), bet.get("clv_move_pct"), bet.get("entry_edge_vs_sharp_pct")) != before:
            updated += 1

    if updated > 0:
        _save_journal(journal)
        log.info("Backfilled CLV for %d settled bets", updated)

    return {
        "updated": updated,
        "total_settled": sum(1 for b in journal["bets"].values() if b.get("status") in ("won", "lost", "push")),
    }


def _generate_bet_id(date: str, match: str, market: str, selection: str) -> str:
    """Generate deterministic bet_id for deduplication.

    Normalizes market names so h2h/H2H/1X2/moneyline all produce the same ID.
    """
    m = market.strip().upper()
    if m in ("H2H", "1X2", "MONEYLINE"):
        m = "h2h"  # Canonical: always lowercase h2h
    elif "TOTALS" in m or "O/U" in m:
        # Preserve line info (e.g., "O/U 2.5" → "OU_2.5")
        m = market.strip().upper().replace(" ", "_").replace("/", "")
    else:
        m = market.strip().upper().replace(" ", "_").replace("/", "")
    parts = [
        date.strip(),
        match.strip().replace(" ", "_"),
        m,
        selection.strip().upper().replace(" ", "_"),
    ]
    return "_".join(parts)


# =============================================================================
# CRUD OPERATIONS
# =============================================================================

MAX_EDGE_PCT = 12.0  # Defense-in-depth: reject bets above this edge regardless of caller

# =============================================================================
# MODEL VERSION STAMPING — auto-tags every new bet with the deployed model
# =============================================================================

_MODEL_VERSION_CACHE: Dict = {"mtime": None, "data": None}
_DEPLOYMENT_STATE_PATH = DATA_DIR / "models" / "deployment_state.json"
_GIT_SHA_CACHE: str | None = None


def _get_git_sha() -> str | None:
    """Current HEAD short SHA. Cached per-process. None if not a git repo / git missing."""
    global _GIT_SHA_CACHE
    if _GIT_SHA_CACHE is not None:
        return _GIT_SHA_CACHE or None
    try:
        import subprocess

        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(_PROJECT_ROOT),
                stderr=subprocess.DEVNULL,
                timeout=2,
            )
            .decode()
            .strip()
        )
        _GIT_SHA_CACHE = sha
        return sha
    except Exception:
        _GIT_SHA_CACHE = ""  # sentinel = "tried, failed"
        return None


def _get_model_snapshot() -> Dict:
    """Read deployment_state.json and return (model_version, deployed_at, model_accuracy).

    Cached per-process; re-read if the file's mtime changes (so a retrain between
    two add_bet calls in a long-running process picks up the new version).
    """
    if not _DEPLOYMENT_STATE_PATH.exists():
        return {"model_version": "unknown", "model_deployed_at": None, "model_accuracy": None}
    try:
        mtime = _DEPLOYMENT_STATE_PATH.stat().st_mtime
    except OSError:
        return {"model_version": "unknown", "model_deployed_at": None, "model_accuracy": None}

    if _MODEL_VERSION_CACHE["mtime"] == mtime and _MODEL_VERSION_CACHE["data"] is not None:
        return _MODEL_VERSION_CACHE["data"]

    try:
        with open(_DEPLOYMENT_STATE_PATH) as f:
            ds = json.load(f)
    except Exception as e:
        log.debug("deployment_state.json unreadable: %s", e)
        return {"model_version": "unknown", "model_deployed_at": None, "model_accuracy": None}

    snapshot = {
        "model_version": ds.get("model_version") or "unknown",
        "model_deployed_at": ds.get("deployed_at"),
        "model_accuracy": (ds.get("metrics") or {}).get("accuracy"),
    }
    _MODEL_VERSION_CACHE["mtime"] = mtime
    _MODEL_VERSION_CACHE["data"] = snapshot
    return snapshot


def _stamp_model_version(entry: Dict) -> None:
    """Stamp the bet entry with model_version, model_deployed_at, model_accuracy, git_sha.

    Idempotent: if the entry already has these fields (e.g. a caller pre-set them),
    they're preserved. Only missing fields are filled.
    """
    snapshot = _get_model_snapshot()
    entry.setdefault("model_version", snapshot["model_version"])
    entry.setdefault("model_deployed_at", snapshot["model_deployed_at"])
    entry.setdefault("model_accuracy_at_placement", snapshot["model_accuracy"])
    sha = _get_git_sha()
    if sha:
        entry.setdefault("git_sha", sha)


def ticketed_risk_scale(
    date: str, match: str, market: str, selection: str, journal_path: Path | None = None
) -> float | None:
    """The risk gates' cut a PENDING row of this bet was ticketed at; None when
    no pending row is on file, or it carries none (written before 2026-12-06,
    or at a stake a person typed).

    A bet on the journal was ticketed and somebody may have placed it: a cut
    that began or ended since does not halve or double it. Every writer of
    real money that may meet its own earlier row asks here.

    A read, like get_pending_bets: the journal is replaced whole by a rename,
    so it takes no lock (and can be asked by a caller that holds it)."""
    row = (_load_journal(journal_path).get("bets") or {}).get(_generate_bet_id(date, match, market, selection))
    if not isinstance(row, dict) or row.get("status") != "pending" or row.get("risk_scale") is None:
        return None
    return float(row["risk_scale"])


@_with_journal_lock
def add_bet(bet_data: Dict, journal_path: Path | None = None, *, dedup_by_market: bool = False) -> str:
    """Add a bet to the journal. Returns bet_id.

    Deduplicates by bet_id. If a bet with the same ID already exists
    and is pending, updates odds/stake. If settled, skips.

    Enforces edge cap as defense-in-depth — no bet with edge > MAX_EDGE_PCT
    can enter the journal regardless of which pathway produced it.

    Required fields: match, date, market, selection, odds, stake

    `dedup_by_market`: the same-match+selection guard below exists for the
    real engine, whose market NAMES drift ("O/U_Over" vs "Over/Under") while
    the selection is the key. The picks journal has canonical market keys and
    the SAME selection text across markets by design — "1" is both the
    full-time and the first-half home win, "Dimarco Over 0.5" is shots and
    shots on target — so there the guard must also require the same market,
    or every second angle of a match is silently blocked as a duplicate.
    """
    edge = bet_data.get("edge_pct")
    if edge is not None and abs(edge) > MAX_EDGE_PCT:
        log.warning(
            "Rejected bet %s: edge %.1f%% exceeds cap %.1f%%",
            bet_data.get("match", "unknown"),
            edge,
            MAX_EDGE_PCT,
        )
        return ""

    if not bet_data.get("date"):
        bet_data["date"] = now_local().strftime("%Y-%m-%d")

    journal = _load_journal(journal_path)

    bet_id = _generate_bet_id(
        bet_data.get("date", ""),
        bet_data.get("match", ""),
        bet_data.get("market", ""),
        bet_data.get("selection", ""),
    )

    if bet_id in journal["bets"]:
        existing = journal["bets"][bet_id]
        if existing.get("status") != "pending":
            log.debug("Skipping settled bet %s", bet_id)
            return bet_id
    else:
        # Extra safety: check for same match+selection with different bet_id
        # (catches market name variants that produce different IDs).
        # Scoped to the SAME DATE: Serie A fixtures repeat every season, and
        # until 2026-09-05 a settled "Lazio vs Milan Over 1.5" from March
        # blocked the September one — the T-30 run logged "recorded 1 bets"
        # and the real journal stayed empty for the whole go-live.
        match_norm = bet_data.get("match", "").strip()
        sel_norm = bet_data.get("selection", "").strip().upper()
        market_norm = str(bet_data.get("market", "")).strip()
        date_norm = str(bet_data.get("date", ""))[:10]
        for existing_id, existing_bet in journal["bets"].items():
            if (
                existing_bet.get("match", "").strip() == match_norm
                and str(existing_bet.get("date", ""))[:10] == date_norm
                and existing_bet.get("selection", "").strip().upper() == sel_norm
                and (not dedup_by_market or str(existing_bet.get("market", "")).strip() == market_norm)
                and existing_bet.get("status") not in ("superseded",)
            ):
                log.warning("Duplicate blocked: %s %s already exists as %s", match_norm, sel_norm, existing_id)
                return existing_id

    if bet_id in journal["bets"]:
        existing = journal["bets"][bet_id]
        # Update pending bet with latest pipeline data.
        # Always update odds/stake from pipeline re-runs — staking config
        # changes (e.g., Kelly → proportional) must propagate to journal.
        for key in (
            "model_prob",
            "edge_pct",
            "avg_odds",
            "pinnacle_odds",
            "bookmaker",
            "confidence",
            "factors",
            "sharp_implied_prob",
            "pipeline_status",
            "league",
            "odds",
            "stake",
        ):
            if key in bet_data and bet_data[key] is not None:
                existing[key] = bet_data[key]
        # The sharp book's entry price is read off the same snapshot as the
        # price the bet is re-priced at: the pair is rewritten together, a
        # blank included (a stale sharp quote beside a fresh price would read
        # as a line that moved), with the time it was taken. A caller that
        # does not carry the field leaves the row's own alone.
        if "entry_sharp_odds" in bet_data:
            existing["entry_sharp_odds"] = bet_data.get("entry_sharp_odds")
            existing["entry_sharp_book"] = bet_data.get("entry_sharp_book") or ""
            existing["entry_priced_at"] = bet_data.get("placed_at") or now_utc().isoformat()
        existing["updated_at"] = now_utc().isoformat()
        log.debug("Updated pending bet %s", bet_id)
    else:
        # New bet entry
        entry = {
            "bet_id": bet_id,
            "match": bet_data.get("match", ""),
            "date": bet_data.get("date", ""),
            "league": bet_data.get("league", "serie_a"),
            "market": bet_data.get("market", ""),
            "selection": bet_data.get("selection", ""),
            "model_prob": bet_data.get("model_prob"),
            "sharp_implied_prob": bet_data.get("sharp_implied_prob"),
            "edge_pct": bet_data.get("edge_pct"),
            "odds": bet_data.get("odds"),
            "bookmaker": bet_data.get("bookmaker"),
            "avg_odds": bet_data.get("avg_odds"),
            "pinnacle_odds": bet_data.get("pinnacle_odds"),
            # the sharp book's own price at entry, and its name — CLV only, never
            # a pricing input; absent means no movement number, by design
            "entry_sharp_odds": bet_data.get("entry_sharp_odds"),
            "entry_sharp_book": bet_data.get("entry_sharp_book") or "",
            "stake": bet_data.get("stake"),
            # the risk gates' cut inside that stake when the bet was ticketed
            # (risk_controls.money_verdict). Written once: a later run does
            # not refresh it, and journal_real_bets keeps the row at this level
            "risk_scale": bet_data.get("risk_scale"),
            "confidence": bet_data.get("confidence"),
            "factors": bet_data.get("factors"),
            "status": "pending",
            "result_score": None,
            "profit": None,
            "closing_odds": None,
            "closing_source": None,
            "clv_pct": None,
            "clv_move_pct": None,
            "placed_at": bet_data.get("placed_at", now_utc().isoformat()),
            "settled_at": None,
            "pipeline_status": bet_data.get("pipeline_status"),
            # free-form context the grader needs (picks: player, side, line);
            # absent on real bets
            "extra": bet_data.get("extra"),
        }
        # Auto-tag model version so post-retrain audits can filter by model.
        _stamp_model_version(entry)
        journal["bets"][bet_id] = entry
        log.debug("Added new bet %s (model=%s)", bet_id, entry.get("model_version"))

    _save_journal(journal, journal_path)
    return bet_id


def get_pending_bets(
    match_date: str = None, include_superseded: bool = True, journal_path: Path | None = None,
    strict: bool = False,
) -> List[Dict]:
    """Get all unsettled bets, optionally filtered by match date.

    Args:
        match_date: Optional date filter (YYYY-MM-DD).
        include_superseded: If True, also return superseded bets (pipeline
            re-ran and generated different bets, but originals may have
            already been placed by the user).
        strict: raise JournalUnreadable for a journal that cannot be parsed
            (the default answers "no bets" with a WARNING).
    """
    journal = _load_journal_strict(journal_path) if strict else _load_journal(journal_path)
    settleable = {"pending", "superseded"} if include_superseded else {"pending"}
    pending = []
    for bet in journal["bets"].values():
        if bet.get("status") not in settleable:
            continue
        if match_date and bet.get("date") != match_date:
            continue
        pending.append(bet)
    return sorted(pending, key=lambda b: (b.get("date") or "", b.get("match") or ""))


def get_settled_bets(journal_path: Path | None = None, strict: bool = False) -> List[Dict]:
    """Get all settled bets (won/lost/push/void). ``strict``: raise
    JournalUnreadable for a journal that cannot be parsed."""
    journal = _load_journal_strict(journal_path) if strict else _load_journal(journal_path)
    settled = []
    for bet in journal["bets"].values():
        if bet.get("status") in _SETTLED_STATUSES:
            settled.append(bet)
    # `settled_at` may be None for legacy/manually-corrected entries —
    # `or ""` coalesces to a sortable empty string instead of raising
    # TypeError when sorting against str-typed entries.
    return sorted(settled, key=lambda b: b.get("settled_at") or "")


def result_is_for_bet(result: Dict, bet_date) -> bool:
    """Does this final belong to a bet dated ``bet_date``?

    Results are keyed "Home vs Away", and that pairing is played again every
    season: the day has to agree too. One day of slack, because a journal
    written in another timezone can date an evening kickoff a day off. A result
    or a bet with no readable day on it is taken as matching (shapes written
    before 2026-12-05 carry none).
    """
    day = str(result.get("day") or result.get("commence_time") or "")[:10]
    try:
        gap = abs((datetime.fromisoformat(day) - datetime.fromisoformat(str(bet_date or "")[:10])).days)
    except ValueError:
        return True
    return gap <= 1


def settle_paper_bets(results: Dict[str, Dict]) -> Dict:
    """Grade pending PAPER bets against fetched results and settle them in
    the paper journal. Flat-stake P&L; bankroll/history caches untouched.

    The paper journal only receives what run_paper_track() journals — O/U
    markets today — but 1X2 grading is included for when more markets earn
    enablement. An unknown market is left pending with a loud warning,
    never silently mis-graded (the priced path and the graded path must
    enumerate the same market set — 2026-08-31 lesson).
    """
    pending = get_pending_bets(journal_path=PAPER_JOURNAL_PATH)
    summary = {"settled": 0, "won": 0, "push": 0, "voided": 0, "pending": len(pending)}
    for bet in pending:
        match = bet.get("match", "")
        res = results.get(match)
        if res is None:
            for rk, rv in results.items():
                if rk == match.replace(" vs ", " - ") or rk.replace(" - ", " vs ") == match:
                    res = rv
                    break
        if res is None or not result_is_for_bet(res, bet.get("date")):
            continue

        status = (res.get("status") or "").lower()
        hs, as_ = res.get("home_score"), res.get("away_score")
        outcome = None
        score_str = None
        if status in ("postponed", "cancelled", "suspended", "walkover"):
            outcome = "void"
        elif hs is None or as_ is None:
            continue
        else:
            score_str = f"{int(hs)}-{int(as_)}"
            total = res.get("total_goals", hs + as_)
            m = (bet.get("market") or "").upper().strip()
            sel = (bet.get("selection") or "").upper().strip()
            if m.startswith("O/U") or m == "TOTALS":
                try:
                    line = float(sel.split()[-1])
                except (ValueError, IndexError):
                    line = 2.5
                if total == line:
                    outcome = "push"
                elif "OVER" in sel:
                    outcome = "won" if total > line else "lost"
                elif "UNDER" in sel:
                    outcome = "won" if total < line else "lost"
            elif m in ("1X2", "H2H"):
                if sel in ("HOME", "1"):
                    outcome = "won" if hs > as_ else "lost"
                elif sel in ("DRAW", "X"):
                    outcome = "won" if hs == as_ else "lost"
                elif sel in ("AWAY", "2"):
                    outcome = "won" if as_ > hs else "lost"
            if outcome is None:
                log.warning("Paper settle: unknown market %r on %s — left pending", bet.get("market"), match)
                continue

        stake = float(bet.get("stake") or 0)
        odds = float(bet.get("odds") or 0)
        if outcome == "won" and odds <= 1.0:
            log.warning(
                "Paper settle: bet %s has no usable odds (%r) — left pending", bet.get("bet_id"), bet.get("odds")
            )
            continue
        profit = {"won": round(stake * (odds - 1), 2), "lost": -stake}.get(outcome, 0.0)
        # Results dicts carry "commence_time" (results_fetcher.parse_scores),
        # never "kickoff_at" — same key the real settler reads.
        if settle_bet(
            bet.get("bet_id", ""),
            outcome,
            result_score=score_str,
            profit=profit,
            match_kickoff_at=res.get("commence_time") or None,
            journal_path=PAPER_JOURNAL_PATH,
        ):
            summary["settled"] += 1
            summary["pending"] -= 1
            if outcome == "won":
                summary["won"] += 1
            elif outcome == "push":
                summary["push"] += 1
            elif outcome == "void":
                summary["voided"] += 1
    if summary["settled"]:
        log.info(
            "Paper settle: %(settled)d settled (%(won)d W, %(push)d P, %(voided)d V), %(pending)d pending", summary
        )
    return summary


def get_paper_track_stats(league: str = None) -> Dict:
    """The gated-league deployment bar, measured: settled count, W/L, flat
    ROI, mean CLV — read from the paper journal only."""
    settled = get_settled_bets(journal_path=PAPER_JOURNAL_PATH)
    pending = get_pending_bets(journal_path=PAPER_JOURNAL_PATH, include_superseded=False)
    if league:
        settled = [b for b in settled if b.get("league") == league]
        pending = [b for b in pending if b.get("league") == league]
    wl = [b for b in settled if b.get("status") in ("won", "lost")]
    staked = sum(float(b.get("stake") or 0) for b in wl)
    profit = sum(float(b.get("profit") or 0) for b in settled)
    clvs = [float(b["clv_pct"]) for b in settled if b.get("clv_pct") is not None]
    return {
        "league": league or "all",
        "n_settled": len(settled),
        "n_won": sum(1 for b in wl if b["status"] == "won"),
        "n_lost": sum(1 for b in wl if b["status"] == "lost"),
        "n_pending": len(pending),
        "roi_pct": round(profit / staked * 100, 2) if staked else None,
        "profit": round(profit, 2),
        "mean_clv_pct": round(sum(clvs) / len(clvs), 2) if clvs else None,
        "n_clv": len(clvs),
    }


@_with_journal_lock
def settle_bet(
    bet_id: str,
    status: str,
    result_score: str = None,
    profit: float = None,
    match_kickoff_at: str | None = None,
    journal_path: Path | None = None,
    closing_odds: float | None = None,
) -> bool:
    """Mark a bet as won/lost/push/void.

    Args:
        bet_id: journal key
        status: won / lost / push / void
        result_score: "home-away" string, e.g. "2-1"
        profit: signed profit amount (negative on loss)
        match_kickoff_at: ISO kickoff timestamp from the match source.
            Stored as a separate field from `settled_at` — the latter is the
            audit timestamp of when our grader ran; the former is when the
            match kicked off (used for chronological sorting).

    Returns True if bet was found and updated, False otherwise.
    """
    if status not in _VALID_SETTLE_INPUTS:
        log.error("Invalid status: %s", status)
        return False
    status = _canon_settle_status(status)

    journal = _load_journal(journal_path)
    if bet_id not in journal["bets"]:
        log.warning("Bet %s not found in journal", bet_id)
        return False

    bet = journal["bets"][bet_id]
    # Superseded bets: allow settling ONLY if no replacement is already settled
    # (user may have placed the original bet before the pipeline superseded it).
    if bet.get("status") == "superseded":
        replacement_id = bet.get("superseded_by")
        if replacement_id:
            replacement = journal["bets"].get(replacement_id)
            if replacement is None:
                log.warning("Bet %s superseded_by %s but replacement not found in journal", bet_id, replacement_id)
                # Allow settling — replacement may have been deleted
            elif replacement.get("status") in _SETTLED_STATUSES:
                log.debug("Bet %s superseded by %s (already settled) — skipping", bet_id, replacement_id)
                return False
        elif not replacement_id:
            log.warning("Bet %s is superseded but has no superseded_by field", bet_id)
        # No replacement settled yet — allow settling the original
    elif bet.get("status") != "pending":
        log.debug("Bet %s cannot be settled (status=%s)", bet_id, bet.get("status"))
        return False

    bet["status"] = status
    bet["result_score"] = result_score
    bet["profit"] = profit
    bet["settled_at"] = now_utc().isoformat()
    if match_kickoff_at:
        bet["match_kickoff_at"] = match_kickoff_at
    if closing_odds and float(closing_odds) > 1.0 and not bet.get("closing_odds"):
        bet["closing_odds"] = float(closing_odds)  # the grader knows the last price; the journal did not

    # Compute CLV (Closing Line Value) from stored data
    # CLV = placed_implied_prob - sharp_implied_prob (positive = we got better odds than sharp market)
    _compute_clv(bet)

    _save_journal(journal, journal_path)
    log.info("Settled %s as %s (profit: %s, clv: %s%%)", bet_id, status, profit, bet.get("clv_pct"))
    return True


@_with_journal_lock
def repair_settlements(dry_run: bool = True) -> Dict:
    """Re-derive correct outcomes from stored result_score and fix wrong statuses.

    Some bets were incorrectly settled (e.g., marked 'lost' when they should be
    'won') due to a dedup collision in results_fetcher that prevented correction.
    This function re-computes the correct outcome for every settled bet that has
    a result_score, and fixes any mismatches.

    Args:
        dry_run: If True, only report what would change. If False, apply fixes.

    Returns:
        Dict with 'checked', 'wrong', 'fixed' counts and 'details' list.
    """
    journal = _load_journal()
    stats = {"checked": 0, "wrong": 0, "fixed": 0, "details": []}

    for bet_id, bet in journal["bets"].items():
        if bet.get("status") not in ("won", "lost", "push"):
            continue
        result_score = bet.get("result_score")
        if not result_score or "-" not in str(result_score):
            continue

        stats["checked"] += 1
        parts = str(result_score).split("-")
        try:
            home_score = int(parts[0].strip())
            away_score = int(parts[1].strip())
        except (ValueError, IndexError):
            continue

        selection = bet.get("selection", "")
        market = bet.get("market", "")
        sel_upper = selection.upper().strip()
        mkt_upper = market.upper().strip()
        total_goals = home_score + away_score
        btts = home_score > 0 and away_score > 0
        expected = "lost"  # default

        # 1X2
        if mkt_upper in ("H2H", "1X2"):
            if sel_upper in ("HOME", "1"):
                expected = "won" if home_score > away_score else "lost"
            elif sel_upper in ("DRAW", "X"):
                expected = "won" if home_score == away_score else "lost"
            elif sel_upper in ("AWAY", "2"):
                expected = "won" if away_score > home_score else "lost"

        # O/U
        elif mkt_upper.startswith("O/U") or mkt_upper == "TOTALS":
            if "OVER" in sel_upper:
                line = float(sel_upper.split()[-1]) if len(sel_upper.split()) > 1 else 2.5
                if total_goals > line:
                    expected = "won"
                elif total_goals == line:
                    expected = "push"
            elif "UNDER" in sel_upper:
                line = float(sel_upper.split()[-1]) if len(sel_upper.split()) > 1 else 2.5
                if total_goals < line:
                    expected = "won"
                elif total_goals == line:
                    expected = "push"

        # BTTS
        elif mkt_upper == "BTTS":
            if "YES" in sel_upper:
                expected = "won" if btts else "lost"
            else:
                expected = "won" if not btts else "lost"

        # DC
        elif mkt_upper == "DC":
            if "1X" in sel_upper or "HOME OR DRAW" in sel_upper:
                expected = "won" if home_score >= away_score else "lost"
            elif "X2" in sel_upper or "DRAW OR AWAY" in sel_upper:
                expected = "won" if away_score >= home_score else "lost"
            elif "12" in sel_upper or "HOME OR AWAY" in sel_upper:
                expected = "won" if home_score != away_score else "lost"

        # DNB
        elif mkt_upper == "DNB":
            if "HOME" in sel_upper:
                if home_score > away_score:
                    expected = "won"
                elif home_score == away_score:
                    expected = "push"
            elif "AWAY" in sel_upper:
                if away_score > home_score:
                    expected = "won"
                elif home_score == away_score:
                    expected = "push"

        # AH / Spreads
        elif mkt_upper.startswith("AH") or mkt_upper in ("SPREADS", "HANDICAP"):
            parts_sel = sel_upper.split()
            side = parts_sel[0] if parts_sel else ""
            line = 0.0
            if len(parts_sel) > 1:
                try:
                    line = float(parts_sel[-1])
                except ValueError:
                    line = 0.0
            goal_diff = home_score - away_score
            adjusted = (-goal_diff + line) if side == "AWAY" else (goal_diff + line)
            if adjusted > 0:
                expected = "won"
            elif adjusted == 0:
                expected = "push"

        current = bet.get("status")
        if current != expected:
            stats["wrong"] += 1
            detail = {
                "bet_id": bet_id,
                "match": bet.get("match"),
                "market": market,
                "selection": selection,
                "result_score": result_score,
                "was": current,
                "should_be": expected,
            }
            stats["details"].append(detail)

            if not dry_run:
                # Fix the status and recalculate profit
                odds = bet.get("odds", 1.0)
                stake = bet.get("stake", 0.0)
                if expected == "won":
                    profit = round(stake * (odds - 1), 2)
                elif expected == "push":
                    profit = 0.0
                else:
                    profit = round(-stake, 2)

                bet["status"] = expected
                bet["profit"] = profit
                bet["repaired_at"] = now_utc().isoformat()
                bet["repair_note"] = f"Was '{current}', fixed to '{expected}'"
                stats["fixed"] += 1

    if not dry_run and stats["fixed"] > 0:
        _save_journal(journal)
        log.info("Repaired %d/%d wrong settlements", stats["fixed"], stats["wrong"])

    return stats


@_with_journal_lock
def update_clv(bet_id: str, closing_odds: float, clv_pct: float = None, closing_source: str | None = None) -> bool:
    """Store the closing price for a bet and derive its CLV numbers.

    `closing_source` names where the price came from (`clv_capture` tags the
    book). Without it the movement number cannot be computed, because a mean of
    many books compared against a sharp entry quote is a change of reference,
    not a line that moved.
    """
    journal = _load_journal()
    if bet_id not in journal["bets"]:
        log.warning("Bet %s not found for CLV update", bet_id)
        return False

    bet = journal["bets"][bet_id]
    # A tagged price captured before kickoff is strictly better evidence than an
    # untagged one, so it stands. (The untagged writer was `clv_tracker`, which
    # read settlement-time snapshots by club names alone; deleted 2026-12-05.
    # `clv_capture` is the one caller left and it always names its source.)
    if bet.get("closing_odds") is not None and bet.get("closing_source") and not closing_source:
        log.debug("Keeping tagged closing price for %s over an untagged rewrite", bet_id)
        return True

    bet["closing_odds"] = closing_odds
    # The tag describes THIS price. A later capture that arrives without one
    # clears it, so a stale sharp tag can never vouch for a price it did not
    # come with — the three fields are rewritten together or not at all.
    bet["closing_source"] = closing_source

    if clv_pct is not None:
        bet["clv_pct"] = clv_pct
    elif bet.get("odds") and closing_odds and closing_odds > 1.0:
        bet["clv_pct"] = round(((bet["odds"] / closing_odds) - 1.0) * 100, 2)

    entry_sharp, closing = movement_pair(bet)
    if entry_sharp:
        bet["clv_move_pct"] = round((1.0 / closing - 1.0 / entry_sharp) * 100, 2)
    else:
        bet["clv_move_pct"] = None

    _save_journal(journal)
    return True


# =============================================================================
# STATISTICS
# =============================================================================


def get_journal_stats() -> Dict:
    """Aggregate P&L, ROI, CLV, by-market breakdown."""
    journal = _load_journal()
    bets = list(journal["bets"].values())

    if not bets:
        return {"total_bets": 0, "message": "No bets in journal"}

    pending = [b for b in bets if b.get("status") == "pending"]
    settled = [b for b in bets if b.get("status") in _SETTLED_STATUSES]
    won = [b for b in settled if b["status"] == "won"]
    lost = [b for b in settled if b["status"] == "lost"]
    pushes = [b for b in settled if b["status"] == "push"]

    total_staked = sum(b.get("stake", 0) or 0 for b in settled)
    total_profit = sum(b.get("profit", 0) or 0 for b in settled)
    roi = (total_profit / total_staked * 100) if total_staked > 0 else 0.0

    # CLV stats
    clv_bets = [b for b in bets if b.get("clv_pct") is not None]
    avg_clv = (sum(b["clv_pct"] for b in clv_bets) / len(clv_bets)) if clv_bets else 0.0
    positive_clv = sum(1 for b in clv_bets if b["clv_pct"] > 0)

    # By market
    by_market = {}
    for b in settled:
        m = b.get("market", "unknown")
        if m not in by_market:
            by_market[m] = {"bets": 0, "wins": 0, "losses": 0, "pushes": 0, "profit": 0.0, "staked": 0.0}
        by_market[m]["bets"] += 1
        by_market[m]["profit"] += b.get("profit", 0) or 0
        by_market[m]["staked"] += b.get("stake", 0) or 0
        if b["status"] == "won":
            by_market[m]["wins"] += 1
        elif b["status"] == "lost":
            by_market[m]["losses"] += 1
        elif b["status"] == "push":
            by_market[m]["pushes"] += 1

    # Bets contested or settled today -- the settlement card and day wrap
    # read this key (it was read for months before it existed; see 2026-08-28).
    _today = now_local().strftime("%Y-%m-%d")
    settled_today = [
        b
        for b in settled
        if (b.get("date") or "").startswith(_today) or (str(b.get("settled_at") or ""))[:10] == _today
    ]

    # Trailing W/L streak over decisive results (pushes/voids neither
    # break nor extend a streak). Consumed by the scheduler's post-settlement
    # loss-streak alert -- these keys were read there long before they existed.
    decisive = sorted(
        (b for b in settled if b["status"] in ("won", "lost")),
        key=lambda b: b.get("settled_at") or b.get("date") or "",
    )
    current_streak = 0
    streak_loss = 0.0
    recent_losses = []
    if decisive:
        last_status = decisive[-1]["status"]
        run = []
        for b in reversed(decisive):
            if b["status"] != last_status:
                break
            run.append(b)
        current_streak = len(run) if last_status == "won" else -len(run)
        if last_status == "lost":
            streak_loss = round(sum(b.get("stake", 0) or 0 for b in run), 2)
            recent_losses = list(reversed(run[:5]))  # most recent last

    return {
        "total_bets": len(bets),
        "pending": len(pending),
        "settled": len(settled),
        "won": len(won),
        "lost": len(lost),
        "pushes": len(pushes),
        "total_staked": round(total_staked, 2),
        "total_profit": round(total_profit, 2),
        "roi_pct": round(roi, 2),
        "clv_avg_pct": round(avg_clv, 2),
        "clv_positive": positive_clv,
        "clv_total": len(clv_bets),
        "by_market": by_market,
        "current_streak": current_streak,
        "streak_loss": streak_loss,
        "recent_losses": recent_losses,
        "settled_today": settled_today,
    }


# =============================================================================
# FILL TIER -- what was actually placed at the book (two-tier ledger)
# =============================================================================
# The journal row records what the ENGINE committed (model tier: stake, odds,
# edge -- never rewritten). These functions annotate the SAME row with what
# happened at the book. They never create rows, never touch stake/odds/status,
# and never alter settlement math -- verified-vs-journal comparisons are
# computed by readers (proof-of-edge card) from the annotations.

FILL_STATUSES = ("placed", "missed", "unverified")


@_with_journal_lock
def mark_bet_fill(bet_id: str, fill_status: str, filled_odds: float | None = None) -> dict:
    """Annotate an existing journal row with its real-world fill state.

    fill_status: "placed" (bet was placed at the book; filled_odds records the
    actual price, defaulting to the committed odds), "missed" (never placed),
    or "unverified" (kickoff passed with no confirmation -- set by the sweep).
    Re-marking is allowed (a mis-tap is corrected by tapping again), EXCEPT
    that the sweep's "unverified" never overwrites an explicit answer.
    """
    if fill_status not in FILL_STATUSES:
        return {"ok": False, "error": f"invalid fill_status: {fill_status}"}
    journal = _load_journal()
    bet = journal["bets"].get(bet_id)
    if bet is None:
        return {"ok": False, "error": f"no such bet: {bet_id}"}
    if fill_status == "unverified" and bet.get("fill_status") in ("placed", "missed"):
        return {"ok": True, "bet_id": bet_id, "fill_status": bet["fill_status"], "note": "explicit answer stands"}
    bet["fill_status"] = fill_status
    if fill_status == "placed":
        try:
            odds = float(filled_odds) if filled_odds else float(bet.get("odds") or 0)
        except (TypeError, ValueError):
            odds = float(bet.get("odds") or 0)
        if odds > 0:
            bet["filled_odds"] = round(odds, 2)
    else:
        bet.pop("filled_odds", None)
    bet["fill_updated_at"] = now_utc().isoformat()
    _save_journal(journal)
    log.info(
        "Fill recorded: %s -> %s%s",
        bet_id,
        fill_status,
        f" @ {bet.get('filled_odds')}" if bet.get("filled_odds") else "",
    )
    return {"ok": True, "bet_id": bet_id, "fill_status": fill_status, "filled_odds": bet.get("filled_odds")}


@_with_journal_lock
def sweep_unverified_fills(bet_ids) -> int:
    """After kickoff: any of these bets with no fill answer is flagged
    "unverified" -- it stays in the journal (model tier intact) but drops out
    of verified ROI/CLV. Explicit placed/missed answers are never overwritten.
    Returns the number of rows flagged.
    """
    journal = _load_journal()
    flagged = 0
    now = now_utc().isoformat()
    for bid in bet_ids or []:
        bet = journal["bets"].get(bid)
        if bet is None or bet.get("fill_status"):
            continue
        bet["fill_status"] = "unverified"
        bet["fill_updated_at"] = now
        flagged += 1
    if flagged:
        _save_journal(journal)
        log.info("Fill sweep: %d bet(s) flagged unverified", flagged)
    return flagged


# =============================================================================
# WEEKLY REPORT
# =============================================================================


def generate_report(days: int = 7) -> str:
    """Generate a comprehensive weekly report.

    Covers: bankroll change, record, by-market, by-confidence,
    by-edge-bucket, CLV summary.
    """
    journal = _load_journal()
    bets = list(journal["bets"].values())

    if not bets:
        return "No bets in journal."

    # Date range
    end_date = now_local().date()
    start_date = end_date - timedelta(days=days)
    end_str = end_date.strftime("%b %-d, %Y")
    start_str = start_date.strftime("%b %-d, %Y")

    # Split bets
    all_settled = [b for b in bets if b.get("status") in ("won", "lost", "push")]
    all_pending = [b for b in bets if b.get("status") == "pending"]

    # Period filter for settled bets
    period_settled = []
    for b in all_settled:
        sa = b.get("settled_at", "")
        if sa:
            try:
                settled_dt = to_utc(sa)
                settled_date = settled_dt.date() if settled_dt else None
                if settled_date and start_date <= settled_date <= end_date:
                    period_settled.append(b)
            except (ValueError, TypeError):
                pass

    # If no period settled, show all-time
    if not period_settled:
        period_settled = all_settled
        start_str = "All time"

    # Bankroll (from bankroll.json for accuracy)
    bankroll_path = DATA_DIR / "betting" / "bankroll.json"
    initial_balance = 1000.0
    current_balance = 1000.0
    if bankroll_path.exists():
        try:
            with open(bankroll_path) as f:
                br = json.load(f)
            initial_balance = br.get("initial_balance", 1000.0)
            current_balance = br.get("current_balance", 1000.0)
        except (json.JSONDecodeError, OSError):
            pass

    # Core stats
    wins = [b for b in period_settled if b["status"] == "won"]
    losses = [b for b in period_settled if b["status"] == "lost"]
    pushes = [b for b in period_settled if b["status"] == "push"]
    decided = len(wins) + len(losses)
    win_rate = (len(wins) / decided * 100) if decided > 0 else 0.0
    total_staked = sum(b.get("stake", 0) or 0 for b in period_settled)
    total_profit = sum(b.get("profit", 0) or 0 for b in period_settled)
    roi = (total_profit / total_staked * 100) if total_staked > 0 else 0.0
    net_change = current_balance - initial_balance
    net_pct = (net_change / initial_balance * 100) if initial_balance > 0 else 0.0

    lines = []
    lines.append(f"WEEKLY BETTING REPORT ({start_str} - {end_str})")
    lines.append("\u2501" * 50)
    lines.append("")
    lines.append(
        f"BANKROLL:  ${initial_balance:,.2f} \u2192 ${current_balance:,.2f} "
        f"({'+' if net_change >= 0 else ''}{net_change:,.2f}, "
        f"{'+' if net_pct >= 0 else ''}{net_pct:.1f}%)"
    )
    lines.append(f"RECORD:    {len(wins)}W-{len(losses)}L-{len(pushes)}P ({win_rate:.0f}% win rate)")
    lines.append(f"STAKED:    ${total_staked:,.2f} | ROI: {'+' if roi >= 0 else ''}{roi:.1f}%")
    lines.append(f"PENDING:   {len(all_pending)} bets")

    # By market
    lines.append("")
    lines.append("BY MARKET:")
    by_market = {}
    for b in period_settled:
        m = b.get("market", "unknown")
        if m not in by_market:
            by_market[m] = {"bets": 0, "wins": 0, "losses": 0, "pushes": 0, "profit": 0.0, "staked": 0.0}
        by_market[m]["bets"] += 1
        by_market[m]["profit"] += b.get("profit", 0) or 0
        by_market[m]["staked"] += b.get("stake", 0) or 0
        if b["status"] == "won":
            by_market[m]["wins"] += 1
        elif b["status"] == "lost":
            by_market[m]["losses"] += 1
        elif b["status"] == "push":
            by_market[m]["pushes"] += 1

    for m, s in sorted(by_market.items()):
        m_roi = (s["profit"] / s["staked"] * 100) if s["staked"] > 0 else 0.0
        rec = f"{s['wins']}W-{s['losses']}L"
        if s["pushes"]:
            rec += f"-{s['pushes']}P"
        lines.append(
            f"  {m:<12} {s['bets']} {'bet' if s['bets'] == 1 else 'bets':<5} "
            f"{rec:<10} {'+' if s['profit'] >= 0 else ''}${s['profit']:,.2f}  "
            f"{'+' if m_roi >= 0 else ''}{m_roi:.1f}% ROI"
        )

    # By confidence
    lines.append("")
    lines.append("BY CONFIDENCE:")
    by_conf = {}
    for b in period_settled:
        c = (b.get("confidence") or "UNKNOWN").upper()
        if c not in by_conf:
            by_conf[c] = {"bets": 0, "profit": 0.0, "staked": 0.0}
        by_conf[c]["bets"] += 1
        by_conf[c]["profit"] += b.get("profit", 0) or 0
        by_conf[c]["staked"] += b.get("stake", 0) or 0

    for c in ("ELITE", "HIGH", "STRONG", "MEDIUM-HIGH", "MEDIUM", "STANDARD", "UNKNOWN"):
        if c in by_conf:
            s = by_conf[c]
            c_roi = (s["profit"] / s["staked"] * 100) if s["staked"] > 0 else 0.0
            lines.append(
                f"  {c:<14} {s['bets']} {'bet' if s['bets'] == 1 else 'bets':<5} "
                f"{'+' if s['profit'] >= 0 else ''}${s['profit']:,.2f}  "
                f"{'+' if c_roi >= 0 else ''}{c_roi:.0f}% ROI"
            )

    # By edge bucket
    lines.append("")
    lines.append("BY EDGE BUCKET:")
    edge_buckets = {"0-10%": [], "10-20%": [], "20%+": []}
    for b in period_settled:
        edge = b.get("edge_pct") or 0
        if edge < 10:
            edge_buckets["0-10%"].append(b)
        elif edge < 20:
            edge_buckets["10-20%"].append(b)
        else:
            edge_buckets["20%+"].append(b)

    for bucket, bucket_bets in edge_buckets.items():
        n = len(bucket_bets)
        profit = sum(b.get("profit", 0) or 0 for b in bucket_bets)
        if n == 0:
            lines.append(f"  {bucket:<8} 0 bets")
        else:
            lines.append(
                f"  {bucket:<8} {n} {'bet' if n == 1 else 'bets':<5} {'+' if profit >= 0 else ''}${profit:,.2f}"
            )

    # CLV summary
    clv_bets = [b for b in bets if b.get("clv_pct") is not None]
    if clv_bets:
        avg_clv = sum(b["clv_pct"] for b in clv_bets) / len(clv_bets)
        positive = sum(1 for b in clv_bets if b["clv_pct"] > 0)
        lines.append("")
        flag = " [OK]" if avg_clv > 0 else " [!]"
        lines.append(f"CLV: {avg_clv:+.2f}% avg ({positive}/{len(clv_bets)} positive){flag}")

    return "\n".join(lines)


# =============================================================================
# CLI
# =============================================================================


def _print_bets_table(bets: List[Dict], title: str):
    """Print a table of bets."""
    print(f"\n{title} ({len(bets)} bets)")
    print("-" * 90)
    if not bets:
        print("  (none)")
        return

    print(f"  {'Date':<12} {'Match':<28} {'Market':<10} {'Selection':<18} {'Odds':>6} {'Stake':>7} {'Status':<6}")
    print(f"  {'-' * 12} {'-' * 28} {'-' * 10} {'-' * 18} {'-' * 6} {'-' * 7} {'-' * 6}")
    for b in bets:
        status = b.get("status", "?")
        profit_str = ""
        if status != "pending" and b.get("profit") is not None:
            profit_str = f" ({'+' if b['profit'] >= 0 else ''}{b['profit']:.2f})"
        odds_str = f"{b.get('odds', 0):.2f}" if b.get("odds") else "?"
        stake_str = f"${b.get('stake', 0):.0f}" if b.get("stake") else "?"
        print(
            f"  {b.get('date', '?'):<12} {b.get('match', '?'):<28} "
            f"{b.get('market', '?'):<10} {b.get('selection', '?'):<18} "
            f"{odds_str:>6} {stake_str:>7} {status:<6}{profit_str}"
        )


def main():
    import argparse
    import sys

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(description="Bet Journal")
    parser.add_argument(
        "command",
        nargs="?",
        default="stats",
        choices=["pending", "settled", "stats", "report", "settle"],
        help="Command to run",
    )
    parser.add_argument("--days", type=int, default=7, help="Days for report period (default: 7)")
    args = parser.parse_args()

    if args.command == "pending":
        bets = get_pending_bets()
        _print_bets_table(bets, "PENDING BETS")

    elif args.command == "settled":
        bets = get_settled_bets()
        _print_bets_table(bets, "SETTLED BETS")

    elif args.command == "stats":
        stats = get_journal_stats()
        print(f"\n{'=' * 50}")
        print("BET JOURNAL STATS")
        print(f"{'=' * 50}")
        print(f"  Total bets:    {stats.get('total_bets', 0)}")
        print(f"  Pending:       {stats.get('pending', 0)}")
        print(
            f"  Settled:       {stats.get('settled', 0)} "
            f"({stats.get('won', 0)}W-{stats.get('lost', 0)}L-"
            f"{stats.get('pushes', 0)}P)"
        )
        print(f"  Total staked:  ${stats.get('total_staked', 0):,.2f}")
        print(f"  Total profit:  ${stats.get('total_profit', 0):+,.2f}")
        print(f"  ROI:           {stats.get('roi_pct', 0):+.2f}%")
        if stats.get("clv_total"):
            print(
                f"  CLV:           {stats.get('clv_avg_pct', 0):+.2f}% avg "
                f"({stats.get('clv_positive', 0)}/{stats.get('clv_total', 0)} positive)"
            )

    elif args.command == "report":
        print(generate_report(days=args.days))

    elif args.command == "settle":
        print("\nFetching results and settling bets...")
        try:
            from scripts.data.results_fetcher import fetch_and_settle

            summary = fetch_and_settle()
            print(f"\nSettlement complete:")
            print(f"  Settled: {summary.get('settled', 0)}")
            print(f"  Won: {summary.get('won', 0)}")
            print(f"  Lost: {summary.get('lost', 0)}")
            print(f"  Push: {summary.get('push', 0)}")
            print(f"  Profit: ${summary.get('profit', 0):+,.2f}")
            print(f"  Balance: ${summary.get('new_balance', 0):,.2f}")
        except Exception as e:
            print(f"Settlement failed: {e}")
            sys.exit(1)


if __name__ == "__main__":
    main()
