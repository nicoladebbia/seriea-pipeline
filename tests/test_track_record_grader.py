"""The Track Record page grades through the canonical grader, per league.

It used to roll its own join — raw (un-normalised) team names, exact date
only, no league filter — so it graded a different set of matches than every
other page and blended Serie A with gated EPL into one base rate. Each test
here carries its TRUE POSITIVE: the old behaviour is computed alongside and
asserted to differ, so none of them can pass vacuously.
"""
import json

import pandas as pd
import pytest

import scripts.analysis.feedback_analyzer as fa
import web.app as W


def _seed(tmp_path, monkeypatch, rows):
    """Write a matches.parquet + predictions archive and point the grader at them.

    `rows`: dicts of home/away/hs/as_/league/date plus the archive side
    (arch_home/arch_away/arch_date default to the played values, so a test
    opts in to a name variant or a moved kickoff).
    """
    played, archive = [], {}
    for r in rows:
        hs, as_ = r["hs"], r["as_"]
        played.append({
            "match_date": r["date"], "home_team": r["home"], "away_team": r["away"],
            "home_score": hs, "away_score": as_,
            "result": "H" if hs > as_ else ("A" if as_ > hs else "D"),
            "league": r["league"],
        })
        probs = r.get("probs") or {"home": 0.5, "draw": 0.3, "away": 0.2}
        ah, aa = r.get("arch_home", r["home"]), r.get("arch_away", r["away"])
        archive[f"{ah} vs {aa}_{r.get('arch_date', r['date'])}"] = {
            "home_team": ah, "away_team": aa,
            "date": r.get("arch_date", r["date"]), "match": f"{ah} vs {aa}",
            "predicted_outcome": r.get("pick", max(probs, key=probs.get).upper()),
            "probabilities": probs, "confidence": max(probs.values()),
            "home_xg": r.get("hxg", 1.4), "away_xg": r.get("axg", 1.1),
        }
    mpath, apath = tmp_path / "matches.parquet", tmp_path / "archive.json"
    pd.DataFrame(played).to_parquet(mpath)
    apath.write_text(json.dumps(archive))
    monkeypatch.setattr(fa, "MATCHES_PATH", mpath)
    monkeypatch.setattr(fa, "ARCHIVE_PATH", apath)
    return mpath, apath


def _mk(rec, league, market):
    lg = next(x for x in rec["leagues"] if x["league"] == league)
    return next(m for m in lg["markets"] if m["market"] == market)


def _row(i, league="serie_a", **kw):
    """One played fixture with a distinct team pair (so the ±3-day window,
    which the grader applies per ordered pair, can never see two candidates)."""
    base = {"home": f"H{league[:2]}{i}", "away": f"A{league[:2]}{i}",
            "date": f"2026-03-{(i % 27) + 1:02d}", "league": league,
            "hs": 2, "as_": 0}
    base.update(kw)
    return base


# --------------------------------------------------------------------------
# 1. Leagues are graded apart, not blended
# --------------------------------------------------------------------------
def test_serie_a_and_epl_are_separate_records_not_one_blended_number(tmp_path, monkeypatch):
    rows = [_row(i, "serie_a") for i in range(12)] + [_row(i, "premier_league") for i in range(5)]
    _seed(tmp_path, monkeypatch, rows)
    rec = W._build_track_record()

    assert [lg["league"] for lg in rec["leagues"]] == ["serie_a", "premier_league"]
    assert _mk(rec, "serie_a", "1X2")["n"] == 12
    assert _mk(rec, "premier_league", "1X2")["n"] == 5
    # TRUE POSITIVE: the old page reported one market list over both leagues.
    assert all(m["n"] != len(rows) for lg in rec["leagues"] for m in lg["markets"])
    # Serie A leads — the production earner — and the back-compat top-level
    # keys are ONE league, never the blend.
    assert rec["default_league"] == "serie_a"
    assert rec["n_matches"] == 12
    sa = next(lg for lg in rec["leagues"] if lg["league"] == "serie_a")
    assert rec["markets"] == sa["markets"]


# --------------------------------------------------------------------------
# 2. The Double Chance base rate is the best DC pick available
# --------------------------------------------------------------------------
def test_double_chance_base_is_max_over_pickable_covers_not_the_tagged_max(tmp_path, monkeypatch):
    # 2 home / 4 draw / 6 away. Best fixed DC pick is X2 (draw+away) = 10/12.
    rows = ([_row(i, hs=2, as_=0) for i in range(2)]
            + [_row(10 + i, hs=1, as_=1) for i in range(4)]
            + [_row(20 + i, hs=0, as_=2) for i in range(6)])
    _seed(tmp_path, monkeypatch, rows)
    dc = _mk(W._build_track_record(), "serie_a", "Double Chance")

    assert dc["n"] == 12
    assert dc["base_rate"] == pytest.approx(10 / 12, abs=1e-4)
    # TRUE POSITIVE: the old rule tagged every draw to "1X", so its base was
    # max(H+D, A) = max(6, 6) — it would have credited 16.7pp of phantom edge.
    old_base = max(2 + 4, 6) / 12
    assert old_base == pytest.approx(0.5, abs=1e-4)
    assert dc["base_rate"] > old_base


def test_double_chance_base_is_unchanged_where_home_beats_away(tmp_path, monkeypatch):
    # The old rule was only wrong when aways outnumbered homes; pin that the
    # fix does not move the number in the case that was already right.
    rows = ([_row(i, hs=2, as_=0) for i in range(7)]
            + [_row(10 + i, hs=1, as_=1) for i in range(2)]
            + [_row(20 + i, hs=0, as_=2) for i in range(3)])
    _seed(tmp_path, monkeypatch, rows)
    dc = _mk(W._build_track_record(), "serie_a", "Double Chance")
    assert dc["base_rate"] == pytest.approx(max(7 + 2, 2 + 3) / 12, abs=1e-4)
    assert dc["base_rate"] == pytest.approx(max(7 + 2, 3) / 12, abs=1e-4)  # old == new here


# --------------------------------------------------------------------------
# 3. Normalised names and a moved kickoff still grade
# --------------------------------------------------------------------------
def test_a_name_variant_and_a_moved_kickoff_still_grade(tmp_path, monkeypatch):
    rows = [
        # archived as "Inter Milan"/"AC Milan"; played as "Inter"/"Milan"
        {"home": "Inter", "away": "Milan", "arch_home": "Inter Milan",
         "arch_away": "AC Milan", "date": "2026-03-01", "league": "serie_a",
         "hs": 2, "as_": 0},
        # kickoff moved two days after the prediction was archived
        {"home": "Roma", "away": "Lazio", "arch_date": "2026-03-05",
         "date": "2026-03-07", "league": "serie_a", "hs": 1, "as_": 1},
    ]
    _seed(tmp_path, monkeypatch, rows)
    rec = W._build_track_record()
    assert _mk(rec, "serie_a", "1X2")["n"] == 2

    # TRUE POSITIVE: the old exact-raw-name, exact-date key matched NEITHER.
    played = {f"{r['home']} vs {r['away']}_{r['date']}" for r in rows}
    archived = {f"{r.get('arch_home', r['home'])} vs {r.get('arch_away', r['away'])}"
                f"_{r.get('arch_date', r['date'])}" for r in rows}
    assert played & archived == set()


# --------------------------------------------------------------------------
# 4. The call is the archived pick, not argmax of the stored probabilities
# --------------------------------------------------------------------------
def test_the_graded_call_is_the_archived_pick_not_argmax(tmp_path, monkeypatch):
    # The real archive holds exactly this shape (Bologna v Udinese 2026-02-23):
    # stored DRAW while the rounded probabilities put home ahead by 0.004.
    probs = {"home": 0.402, "draw": 0.398, "away": 0.201}
    _seed(tmp_path, monkeypatch,
          [_row(0, hs=1, as_=1, pick="DRAW", probs=probs)])
    x = _mk(W._build_track_record(), "serie_a", "1X2")

    assert x["matches"][0]["pick"] == "DRAW"
    assert x["hits"] == 1          # the match WAS a draw
    # TRUE POSITIVE: argmax would have called HOME and scored this a miss.
    assert max(probs, key=probs.get).upper() == "HOME"


def test_an_archive_row_with_no_stored_pick_falls_back_to_argmax(tmp_path, monkeypatch):
    probs = {"home": 0.10, "draw": 0.20, "away": 0.70}
    _seed(tmp_path, monkeypatch, [_row(0, hs=0, as_=2, pick="", probs=probs)])
    x = _mk(W._build_track_record(), "serie_a", "1X2")
    assert x["matches"][0]["pick"] == "AWAY"
    assert x["hits"] == 1


# --------------------------------------------------------------------------
# 5. The xG-derived rows are named as what they are
# --------------------------------------------------------------------------
def test_the_poisson_rows_are_not_labelled_as_the_market_that_takes_money(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_row(i) for i in range(5)])
    lg = next(x for x in W._build_track_record()["leagues"] if x["league"] == "serie_a")
    by_est = {m["market"]: m["estimator"] for m in lg["markets"]}

    # TRUE POSITIVE: the page used to call these "O/U 2.5" and "BTTS" — the
    # names of the market that places real bets, for an estimator that does not.
    assert "O/U 2.5" not in by_est and "BTTS" not in by_est
    assert by_est["O/U 2.5 (Poisson from xG)"] == "poisson_xg"
    assert by_est["BTTS (Poisson from xG)"] == "poisson_xg"
    assert by_est["1X2"] == "ensemble" and by_est["Double Chance"] == "ensemble"
    for m in lg["markets"]:
        assert bool(m["note"]) == (m["estimator"] == "poisson_xg")


# --------------------------------------------------------------------------
# 6. A small league does not render as a trusted record
# --------------------------------------------------------------------------
def test_a_league_below_the_match_floor_is_not_trusted(tmp_path, monkeypatch):
    n_small = W._TR_MIN_N - 1
    rows = ([_row(i, "serie_a") for i in range(W._TR_MIN_N + 5)]
            + [_row(i, "premier_league") for i in range(n_small)])
    _seed(tmp_path, monkeypatch, rows)
    rec = W._build_track_record()

    assert all(m["trusted"] for m in
               next(lg for lg in rec["leagues"] if lg["league"] == "serie_a")["markets"])
    assert not any(m["trusted"] for m in
                   next(lg for lg in rec["leagues"] if lg["league"] == "premier_league")["markets"])
    # TRUE POSITIVE: at the old floor of 20 this sample cleared the badge.
    assert n_small >= 20


def test_hit_rate_se_shrinks_with_the_sample(tmp_path, monkeypatch):
    # Same 50% hit rate at two sample sizes: the SE has to say which is noise.
    def half(n, league):
        return ([_row(i, league, hs=2, as_=0) for i in range(n // 2)]
                + [_row(50 + i, league, hs=0, as_=2) for i in range(n // 2)])

    _seed(tmp_path, monkeypatch, half(80, "serie_a") + half(8, "premier_league"))
    rec = W._build_track_record()
    big = _mk(rec, "serie_a", "1X2")["hit_rate_se"]
    small = _mk(rec, "premier_league", "1X2")["hit_rate_se"]
    assert 0 < big < small


# --------------------------------------------------------------------------
# 7. The cache tracks BOTH of the grader's inputs
# --------------------------------------------------------------------------
def test_a_newly_graded_result_busts_the_cache_without_an_archive_write(tmp_path, monkeypatch):
    mpath, _apath = _seed(tmp_path, monkeypatch, [_row(i) for i in range(3)])
    calls = []
    monkeypatch.setattr(W, "_build_track_record",
                        lambda: calls.append(1) or {"leagues": [], "markets": []})
    monkeypatch.setattr(W, "_TRACKREC_CACHE", {"data": None, "key": ()})

    client = W.app.test_client()
    assert client.get("/api/track-record").status_code == 200
    client.get("/api/track-record")
    assert len(calls) == 1, "second identical request must be served from cache"

    # A match settles: matches.parquet moves, the archive does not.
    st = mpath.stat()
    import os
    os.utime(mpath, (st.st_atime + 120, st.st_mtime + 120))
    client.get("/api/track-record")
    # TRUE POSITIVE: keyed on the archive alone, this stayed at 1 — a graded
    # result stayed invisible until some unrelated archive write happened.
    assert len(calls) == 2


def test_every_emitted_market_has_a_base_rate_strategy(tmp_path, monkeypatch):
    """The market name is written in two places; if they ever drift, the base
    rate must blow up rather than quietly fall back to max(outcomes) — the
    formula that under-reported the Double Chance floor by 16.7pp.
    """
    _seed(tmp_path, monkeypatch, [_row(i) for i in range(4)])
    emitted = {m["market"] for lg in W._build_track_record()["leagues"]
               for m in lg["markets"]}
    assert emitted, "fixture produced no markets"
    assert emitted <= set(W._TR_STRATEGIES), emitted - set(W._TR_STRATEGIES)


def test_no_market_on_the_page_is_one_the_engine_actually_bets(tmp_path, monkeypatch):
    """The page grades the DISPLAY ensemble. Nothing on it takes real money.

    The badge used to read "not bet" on the two Poisson rows only, which said
    the other two DO carry stakes. They do not: the engine has 1X2 off since
    2026-04 and DC off since 2026-06. This pins the claim to the config, so a
    re-enabled market breaks the test instead of quietly making the page lie.
    """
    from scripts.betting.betting_unified import BettingConfig

    enabled = sorted(k for k, v in BettingConfig().market_rules.items()
                     if v.get("enabled"))
    assert enabled, "no enabled market at all — betting config did not load"
    assert W._tr_enabled_markets() == enabled

    _seed(tmp_path, monkeypatch, [_row(i) for i in range(4)])
    rec = W._build_track_record()
    assert rec["bet_markets"] == enabled

    on_page = {m["market"] for lg in rec["leagues"] for m in lg["markets"]}
    # TRUE POSITIVE: the O/U row would collide if it were still called
    # "O/U 2.5" — that name IS a prefix of the enabled "O/U_Over" family.
    assert any(n.startswith("O/U") for n in on_page)
    for bet in enabled:
        stem = bet.split("_")[0].lower()
        clashes = {n for n in on_page if n.lower().startswith(stem)}
        assert all("Poisson" in n for n in clashes), (
            f"{bet} is bet for real and {clashes} on the page shares its name "
            f"without saying it is a different estimator")


def test_standard_error_is_never_zero_on_a_market_that_never_hit(tmp_path, monkeypatch):
    """+/-0.0pp on a 3-match sample is the opposite of what the field is for."""
    import numpy as np

    # Four matches, every 1X2 call wrong: home always picked, away always won.
    rows = [_row(i, probs={"home": 0.6, "draw": 0.25, "away": 0.15}, hs=0, as_=2)
            for i in range(4)]
    _seed(tmp_path, monkeypatch, rows)
    m = _mk(W._build_track_record(), "serie_a", W._TR_1X2)

    assert m["hits"] == 0 and m["n"] == 4
    old = float(np.sqrt(max(m["hit_rate"] * (1 - m["hit_rate"]), 0.0) / m["n"]))
    assert old == 0.0                      # TRUE POSITIVE: the old formula
    assert m["hit_rate_se"] > 0.05

    # ...and it still agrees with the plain SE where the plain SE is sane.
    assert abs(W._tr_se(100, 179) - float(np.sqrt(0.5587 * 0.4413 / 179))) < 0.001


def test_an_archive_with_no_probabilities_returns_empty_not_a_500(tmp_path, monkeypatch):
    """Rows that all get skipped left `leagues` empty and `leagues[0]` raised."""
    _seed(tmp_path, monkeypatch, [_row(i) for i in range(3)])
    arch = json.loads(fa.ARCHIVE_PATH.read_text())
    for v in arch.values():
        v.pop("probabilities")
    fa.ARCHIVE_PATH.write_text(json.dumps(arch))

    rows = fa.match_predictions_to_results(league=None)
    assert len(rows) == 3          # TRUE POSITIVE: the grader still joins them,
    rec = W._build_track_record()  # so the skip happens inside the builder
    assert rec["leagues"] == [] and rec["n_matches"] == 0
    assert rec["default_league"] == ""


# --- A table the grader cannot use is not "nothing played yet" ---------------
#
# Twice the Track Record said "no archived prediction joined a result" over a
# table full of played matches: 141 rows with a score and no `result`
# (2026-09-07), then a rebuilt table with no `result` column at all
# (2026-12-05). The grade is the score; the grader reads nothing else.


def test_a_played_match_is_graded_whatever_the_result_column_says(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_row(i) for i in range(3)])
    table = pd.read_parquet(fa.MATCHES_PATH)
    assert len(fa.match_predictions_to_results(league=None)) == 3

    table.assign(result=None).to_parquet(fa.MATCHES_PATH, index=False)  # the September shape
    assert table.assign(result=None)["result"].notna().sum() == 0       # TRUE POSITIVE: the old filter kept none
    assert len(fa.match_predictions_to_results(league=None)) == 3

    table.drop(columns=["result"]).to_parquet(fa.MATCHES_PATH, index=False)  # the December shape
    assert len(fa.match_predictions_to_results(league=None)) == 3
    assert W._build_track_record()["n_matches"] == 3


def test_a_table_the_grader_cannot_read_is_named_not_reported_as_an_empty_record(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_row(i) for i in range(3)])
    table = pd.read_parquet(fa.MATCHES_PATH)

    table.drop(columns=["league"]).to_parquet(fa.MATCHES_PATH, index=False)
    with pytest.raises(fa.GradingUnavailable, match="no league column"):
        fa.match_predictions_to_results(league=None)
    record = W._build_track_record()
    assert record["n_matches"] == 0 and "no league column" in record["source"]
    assert "no archived prediction joined a result" not in record["source"]

    fa.MATCHES_PATH.unlink()
    with pytest.raises(fa.GradingUnavailable, match="missing"):
        fa.match_predictions_to_results(league=None)

    fa.MATCHES_PATH.write_bytes(b"not a parquet file")
    with pytest.raises(fa.GradingUnavailable, match="cannot be read"):
        fa.match_predictions_to_results(league=None)


def test_nothing_archived_or_nothing_played_is_still_an_empty_record(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, [_row(i) for i in range(3)])
    table = pd.read_parquet(fa.MATCHES_PATH)
    table.assign(home_score=None, away_score=None).to_parquet(fa.MATCHES_PATH, index=False)
    assert fa.match_predictions_to_results(league=None) == []
    assert W._build_track_record()["source"] == "no archived prediction joined a result"

    fa.ARCHIVE_PATH.write_text("{}")
    fa.MATCHES_PATH.unlink()  # no archive: the table is never opened
    assert fa.match_predictions_to_results(league=None) == []



# ---------------------------------------------------------------------------
# The archive holds the forecast a match was served with AT KICKOFF
# ---------------------------------------------------------------------------
# Until 2026-12-05 the first forecast ever archived for a match was kept and
# every later one dropped: predictions look two rounds ahead, so the record
# graded the number of up to two weeks before the match, and the day the
# served 1X2 changed, sixteen fixtures stayed archived as the old number.

from datetime import UTC, datetime, timedelta  # noqa: E402

KICKOFF = datetime(2026, 12, 13, 14, 0, tzinfo=UTC)


def _serve(tmp_path, monkeypatch, home_prob, made, *, date="2026-12-13", commence="2026-12-13T14:00:00Z",
           home="Inter", away="Torino"):
    """Write a predictions.json of one fixture, with the header the engine
    writes: when it was made is the file's own `generated_at`."""
    monkeypatch.setattr(fa, "PREDICTIONS_PATH", tmp_path / "predictions.json")
    monkeypatch.setattr(fa, "ARCHIVE_PATH", tmp_path / "archive.json")
    row = {
        "match": f"{home} vs {away}", "home_team": home, "away_team": away, "date": date,
        "predicted_outcome": "HOME", "confidence": home_prob,
        "probabilities": {"home": home_prob, "draw": 0.1, "away": round(0.9 - home_prob, 3)},
        "weights_applied": {"ml": 1.0}, "one_x_two_source": "model",
    }
    if commence:
        row["commence_time"] = commence
    payload = {"generated_at": made.isoformat(), "league": "serie_a", "predictions": [row]}
    (tmp_path / "predictions.json").write_text(json.dumps(payload))
    return payload


def _archived(tmp_path):
    return json.loads((tmp_path / "archive.json").read_text())


def test_the_archive_holds_the_last_forecast_made_before_kickoff_and_freezes_there(tmp_path, monkeypatch):
    week_before, eve, after = KICKOFF - timedelta(days=8), KICKOFF - timedelta(hours=1), KICKOFF + timedelta(minutes=5)

    _serve(tmp_path, monkeypatch, 0.66, week_before)
    assert fa.archive_predictions(now=week_before) == 1
    _serve(tmp_path, monkeypatch, 0.84, eve)                 # the round in between was played
    assert fa.archive_predictions(now=eve) == 1
    row = _archived(tmp_path)["Inter vs Torino_2026-12-13"]
    assert row["probabilities"]["home"] == 0.84              # first-wins kept 0.66 here
    assert row["made_at"] == eve.isoformat()
    assert row["first_archived_at"] == week_before.isoformat()

    _serve(tmp_path, monkeypatch, 0.97, after)               # a run with the match under way
    assert fa.archive_predictions(now=after) == 0
    assert _archived(tmp_path)["Inter vs Torino_2026-12-13"]["probabilities"]["home"] == 0.84


def test_the_t30_forecast_is_the_one_kept_whichever_run_archives_it_and_when(tmp_path, monkeypatch):
    """The order the runs really happen in. For half a day the archive was
    called BEFORE each run wrote, with the call's time as the clock, and the
    T-30 run did not call it at all: the row held Saturday evening's 60%,
    stamped Sunday 07:00, and the 70% served at kickoff was never kept."""
    evening, morning = KICKOFF - timedelta(hours=18), KICKOFF - timedelta(hours=7)
    t30, late = KICKOFF - timedelta(minutes=30), KICKOFF + timedelta(hours=2)
    key = "Inter vs Torino_2026-12-13"

    # the engine archives the file it has just written
    assert fa.archive_predictions(now=evening, served=_serve(tmp_path, monkeypatch, 0.60, evening)) == 1
    assert fa.archive_predictions(now=morning, served=_serve(tmp_path, monkeypatch, 0.65, morning)) == 1
    assert fa.archive_predictions(now=t30, served=_serve(tmp_path, monkeypatch, 0.70, t30)) == 1
    row = _archived(tmp_path)[key]
    assert row["probabilities"]["home"] == 0.70 and row["made_at"] == t30.isoformat()

    # the same file again writes nothing; the first row's stamp survives
    assert fa.archive_predictions(now=t30 + timedelta(minutes=5)) == 0
    assert _archived(tmp_path)[key]["first_archived_at"] == evening.isoformat()

    # a file made with the match under way is never taken, by either route
    played = _serve(tmp_path, monkeypatch, 0.99, late)
    assert fa.archive_predictions(now=late, served=played) == 0 and fa.archive_predictions(now=late) == 0
    assert _archived(tmp_path)[key]["probabilities"]["home"] == 0.70


def test_a_forecast_made_before_kickoff_is_kept_even_when_nobody_archives_it_until_after(tmp_path, monkeypatch):
    """Keyed on when the forecast was MADE, not on when this was called: a
    T-30 file whose archive call failed is still the kickoff forecast for the
    next caller, until a later file replaces it on disk."""
    t30, late = KICKOFF - timedelta(minutes=30), KICKOFF + timedelta(hours=3)
    _serve(tmp_path, monkeypatch, 0.70, t30)
    assert fa.archive_predictions(now=late) == 1
    row = _archived(tmp_path)["Inter vs Torino_2026-12-13"]
    assert row["probabilities"]["home"] == 0.70
    assert row["made_at"] == t30.isoformat() and row["archived_at"] == late.isoformat()


def test_a_row_from_before_rows_said_when_they_were_made_is_replaced_only_by_a_later_file(tmp_path, monkeypatch):
    """Such a row was copied from the file current at its `archived_at`: a
    file made at or before that moment is that same file, a later one is new."""
    copied = KICKOFF - timedelta(days=2)
    _serve(tmp_path, monkeypatch, 0.55, copied - timedelta(hours=3))
    old_row = {"match": "Inter vs Torino", "home_team": "Inter", "away_team": "Torino", "date": "2026-12-13",
               "commence_time": "2026-12-13T14:00:00Z", "probabilities": {"home": 0.55},
               "archived_at": copied.isoformat(), "first_archived_at": copied.isoformat()}
    (tmp_path / "archive.json").write_text(json.dumps({"Inter vs Torino_2026-12-13": old_row}))
    assert fa.archive_predictions(now=copied + timedelta(hours=1)) == 0
    assert "made_at" not in _archived(tmp_path)["Inter vs Torino_2026-12-13"]

    _serve(tmp_path, monkeypatch, 0.62, copied + timedelta(hours=6))
    assert fa.archive_predictions(now=copied + timedelta(hours=6)) == 1
    row = _archived(tmp_path)["Inter vs Torino_2026-12-13"]
    assert row["probabilities"]["home"] == 0.62 and row["first_archived_at"] == copied.isoformat()


def test_a_file_that_does_not_say_when_it_was_made_is_as_old_as_its_last_write(tmp_path, monkeypatch):
    import os

    payload = _serve(tmp_path, monkeypatch, 0.9, KICKOFF)
    del payload["generated_at"]
    (tmp_path / "predictions.json").write_text(json.dumps(payload))
    after = (KICKOFF + timedelta(minutes=10)).timestamp()
    os.utime(tmp_path / "predictions.json", (after, after))
    assert fa.archive_predictions(now=KICKOFF + timedelta(hours=1)) == 0        # written with the match on
    before = (KICKOFF - timedelta(hours=2)).timestamp()
    os.utime(tmp_path / "predictions.json", (before, before))
    assert fa.archive_predictions(now=KICKOFF + timedelta(hours=1)) == 1
    assert _archived(tmp_path)["Inter vs Torino_2026-12-13"]["made_at"] == (KICKOFF - timedelta(hours=2)).isoformat()


def test_a_forecast_first_made_after_kickoff_is_never_archived(tmp_path, monkeypatch):
    _serve(tmp_path, monkeypatch, 0.9, KICKOFF + timedelta(minutes=1))
    assert fa.archive_predictions(now=KICKOFF + timedelta(minutes=1)) == 0
    assert fa.archive_predictions(now=KICKOFF - timedelta(days=1)) == 0     # whatever the caller's clock says
    assert not (tmp_path / "archive.json").exists()


def test_a_fixture_moved_to_another_day_keeps_one_row(tmp_path, monkeypatch):
    """The grader joins within +-3 days: two rows of one match would be graded twice."""
    first, second = KICKOFF - timedelta(days=6), KICKOFF - timedelta(days=2)
    _serve(tmp_path, monkeypatch, 0.6, first)
    fa.archive_predictions(now=first)
    _serve(tmp_path, monkeypatch, 0.7, second, date="2026-12-14", commence="2026-12-14T19:45:00Z")
    assert fa.archive_predictions(now=second) == 1
    archive = _archived(tmp_path)
    assert list(archive) == ["Inter vs Torino_2026-12-14"]
    assert archive["Inter vs Torino_2026-12-14"]["first_archived_at"] == first.isoformat()
    # another pair on the old date is not this fixture and is left alone
    _serve(tmp_path, monkeypatch, 0.5, second, home="Milan", away="Parma")
    fa.archive_predictions(now=second)
    assert sorted(_archived(tmp_path)) == ["Inter vs Torino_2026-12-14", "Milan vs Parma_2026-12-13"]


def test_a_row_with_no_kickoff_time_is_taken_once_and_never_after_its_day(tmp_path, monkeypatch):
    """Nothing says whether such a match has started: the row on file stands."""
    _serve(tmp_path, monkeypatch, 0.6, KICKOFF - timedelta(days=3), commence=None)
    assert fa.archive_predictions(now=KICKOFF - timedelta(days=3)) == 1
    _serve(tmp_path, monkeypatch, 0.8, KICKOFF - timedelta(days=1), commence=None)
    assert fa.archive_predictions(now=KICKOFF - timedelta(days=1)) == 0
    assert _archived(tmp_path)["Inter vs Torino_2026-12-13"]["probabilities"]["home"] == 0.6

    _serve(tmp_path, monkeypatch, 0.8, KICKOFF, commence=None, home="Lazio", away="Roma", date="2026-12-10")
    assert fa.archive_predictions(now=KICKOFF) == 0          # made after its day: post-hoc or nothing
    assert "Lazio vs Roma_2026-12-10" not in _archived(tmp_path)


def test_the_grader_reads_the_row_the_archive_froze(tmp_path, monkeypatch):
    """End to end: what Track Record grades is the kickoff forecast, not the first."""
    _serve(tmp_path, monkeypatch, 0.30, KICKOFF - timedelta(days=8))   # early: the pick would be AWAY
    fa.archive_predictions(now=KICKOFF - timedelta(days=8))
    _serve(tmp_path, monkeypatch, 0.84, KICKOFF - timedelta(hours=1))
    fa.archive_predictions(now=KICKOFF - timedelta(hours=1))
    mpath = tmp_path / "matches.parquet"
    pd.DataFrame([{"match_date": "2026-12-13", "home_team": "Inter", "away_team": "Torino",
                   "home_score": 2, "away_score": 0, "league": "serie_a"}]).to_parquet(mpath)
    monkeypatch.setattr(fa, "MATCHES_PATH", mpath)
    (graded,) = fa.match_predictions_to_results()
    assert graded["probabilities"]["home"] == 0.84 and graded["actual_outcome"] == "HOME"
