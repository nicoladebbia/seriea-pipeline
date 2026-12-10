"""Tests for the net-squad-delta transfer feature (features/transfer_impact_analysis).

Locks the two subtle behaviors that make this feature correct:
  1. Materiality weighting — end-of-loan RETURNS count at a reduced weight; paid,
     free and fresh loan moves count at full weight.
  2. Loan-return double-count guard — a player who returns from loan AND also
     leaves the same window is counted only on the departure side.

Uses synthetic parquets in a tmp dir so the test never depends on live scrapes.
"""

from __future__ import annotations

import pandas as pd
import pytest

from features.transfer_impact_analysis import (
    _loan_to_permanent_outs,
    _transfer_materiality,
    add_squad_value_features,
    add_transfer_activity_features,
    add_transfer_impact_features,
    compute_january_window_features,
    compute_net_squad_delta,
    preseason_player_values,
)


def test_materiality_classification() -> None:
    assert _transfer_materiality("End of loan30/06/2026", False)[0] == "loan_return"
    assert _transfer_materiality("End of loan30/06/2026", False)[1] == pytest.approx(0.3)
    assert _transfer_materiality("loan transfer", True) == ("loan_move", 1.0)
    assert _transfer_materiality("€42.75m", False) == ("paid", 1.0)
    assert _transfer_materiality("free transfer", False) == ("free", 1.0)
    assert _transfer_materiality("-", False) == ("free", 1.0)


def _write_transfers(tmp_path, rows) -> None:
    d = tmp_path / "external" / "transfermarkt"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(d / "transfers_2026_2027.parquet", index=False)


def test_loan_return_discounted(tmp_path) -> None:
    # One paid arrival, one end-of-loan return (should count at 0.3x), no departures.
    _write_transfers(tmp_path, [
        {"team": "TestFC", "transfer_type": "in", "player_name": "Paid Signing",
         "age": 25, "fee_text": "€20.00m", "fee_eur": 20e6, "is_loan": False},
        {"team": "TestFC", "transfer_type": "in", "player_name": "Loan Returnee",
         "age": 24, "fee_text": "End of loan30/06/2026", "fee_eur": None, "is_loan": True},
    ])
    d = compute_net_squad_delta(season="2026-2027", tm_dir=tmp_path / "external" / "transfermarkt")
    club = d["testfc"]
    # arrivals_weight = w(paid)*1.0 + w(returnee)*0.3; both unknown players use the
    # 0.15 floor, so 0.15 + 0.15*0.3 = 0.195. Departures 0 → net positive & small.
    assert club["material_in"] == 2
    assert club["material_out"] == 0
    assert club["arrivals_weight"] == pytest.approx(0.15 + 0.15 * 0.3, abs=1e-6)
    assert club["net_squad_delta"] > 0


def test_loan_return_and_leaves_counted_once(tmp_path) -> None:
    # A player returns from loan AND is sold the same window → only the OUT counts.
    _write_transfers(tmp_path, [
        {"team": "TestFC", "transfer_type": "in", "player_name": "Churn Player",
         "age": 23, "fee_text": "End of loan30/06/2026", "fee_eur": None, "is_loan": True},
        {"team": "TestFC", "transfer_type": "out", "player_name": "Churn Player",
         "age": 23, "fee_text": "€5.00m", "fee_eur": 5e6, "is_loan": False},
    ])
    d = compute_net_squad_delta(season="2026-2027", tm_dir=tmp_path / "external" / "transfermarkt")
    club = d["testfc"]
    # The loan-return IN is skipped (player also has an OUT) → 0 arrivals counted.
    assert club["material_in"] == 0
    assert club["arrivals_weight"] == pytest.approx(0.0)
    assert club["material_out"] == 1
    assert club["net_squad_delta"] < 0  # only the departure remains


def test_missing_parquet_returns_empty(tmp_path) -> None:
    assert compute_net_squad_delta(
        season="2099-2100", tm_dir=tmp_path / "external" / "transfermarkt"
    ) == {}


def test_winter_window_excluded_leak_guard(tmp_path) -> None:
    # A summer paid arrival and a WINTER paid arrival for the same club. The
    # net delta is a PRE-SEASON quantity: the winter row must NOT count (a January
    # signing must not retroactively inflate that season's August matches).
    _write_transfers(tmp_path, [
        {"team": "TestFC", "transfer_type": "in", "player_name": "Summer Signing",
         "age": 25, "fee_text": "€20.00m", "fee_eur": 20e6, "is_loan": False,
         "window": "summer"},
        {"team": "TestFC", "transfer_type": "in", "player_name": "January Signing",
         "age": 22, "fee_text": "€30.00m", "fee_eur": 30e6, "is_loan": False,
         "window": "winter"},
    ])
    d = compute_net_squad_delta(
        season="2026-2027", tm_dir=tmp_path / "external" / "transfermarkt"
    )
    club = d["testfc"]
    # Only the summer arrival is counted → material_in == 1, not 2.
    assert club["material_in"] == 1
    assert club["arrivals_weight"] == pytest.approx(0.15)  # unknown player floor


def test_untagged_legacy_file_keeps_all_rows(tmp_path) -> None:
    # A legacy file with NO window column must count all rows (exclude-winter is
    # written with a default so it never zeroes an untagged season).
    _write_transfers(tmp_path, [
        {"team": "TestFC", "transfer_type": "in", "player_name": "A",
         "age": 25, "fee_text": "€10.00m", "fee_eur": 10e6, "is_loan": False},
        {"team": "TestFC", "transfer_type": "in", "player_name": "B",
         "age": 24, "fee_text": "€10.00m", "fee_eur": 10e6, "is_loan": False},
    ])
    d = compute_net_squad_delta(
        season="2026-2027", tm_dir=tmp_path / "external" / "transfermarkt"
    )
    assert d["testfc"]["material_in"] == 2  # both kept, none dropped


def test_a_signing_is_weighed_at_his_value_on_the_day_not_after_his_season(tmp_path) -> None:
    # The season's own squad file prices a finished season at its END. A signee
    # worth 2m at the transfer who ends the year at 8m must weigh 0.2 (2 of the
    # 10m the dearest player was worth the season before), never 0.8.
    d = tmp_path / "external" / "transfermarkt"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"team": "TestFC", "transfer_type": "in", "player_name": "Signee", "age": 25,
         "market_value_at_transfer": 2e6, "fee_text": "€5.00m", "fee_eur": 5e6, "is_loan": False},
    ]).to_parquet(d / "transfers_2020_2021.parquet", index=False)
    pd.DataFrame([
        {"team": "Other", "player_name": "Other Player", "age": 27, "market_value_eur": 10e6},
    ]).to_parquet(d / "market_values_2019_2020.parquet", index=False)
    for later in ("2020_2021", "2025_2026"):  # the season's end, and a later one
        pd.DataFrame([
            {"team": "TestFC", "player_name": "Signee", "age": 26, "market_value_eur": 8e6},
            {"team": "Other", "player_name": "Other Player", "age": 28, "market_value_eur": 10e6},
        ]).to_parquet(d / f"market_values_{later}.parquet", index=False)

    res = compute_net_squad_delta(season="2020-2021", tm_dir=d)
    assert res["testfc"]["arrivals_weight"] == pytest.approx(0.2)
    assert res["testfc"]["material_in"] == 1


def test_a_move_with_no_value_on_its_row_takes_last_seasons(tmp_path) -> None:
    d = tmp_path / "external" / "transfermarkt"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"team": "TestFC", "transfer_type": "out", "player_name": "Leaver", "age": 28,
         "market_value_at_transfer": 0.0, "fee_text": "€5.00m", "fee_eur": 5e6, "is_loan": False},
    ]).to_parquet(d / "transfers_2020_2021.parquet", index=False)
    pd.DataFrame([
        {"team": "TestFC", "player_name": "Leaver", "age": 27, "market_value_eur": 4e6},
        {"team": "Other", "player_name": "Star", "age": 27, "market_value_eur": 10e6},
    ]).to_parquet(d / "market_values_2019_2020.parquet", index=False)
    res = compute_net_squad_delta(season="2020-2021", tm_dir=d)
    assert res["testfc"]["departures_weight"] == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# Loan-to-permanent double-count fix (bought-back loanee is NOT a departure)
# ---------------------------------------------------------------------------


def test_loan_to_permanent_out_identified() -> None:
    # "End of loan" OUT + a paid IN for the same player = phantom departure.
    tf = pd.DataFrame([
        {"team": "TestFC", "transfer_type": "in", "player_name": "Bought Loanee",
         "fee_text": "€44.00m", "is_loan": False},
        {"team": "TestFC", "transfer_type": "out", "player_name": "Bought Loanee",
         "fee_text": "End of loan30/06/2026", "is_loan": True},
        # a genuine sale (paid OUT, no IN) must NOT be flagged
        {"team": "TestFC", "transfer_type": "out", "player_name": "Real Sale",
         "fee_text": "€10.00m", "is_loan": False},
    ])
    phantom = _loan_to_permanent_outs(tf)
    assert "bought loanee" in phantom
    assert "real sale" not in phantom


def test_bought_back_loanee_not_counted_as_departure(tmp_path) -> None:
    # A player with an "End of loan" OUT AND a paid IN was KEPT — the OUT is
    # phantom and must not subtract from net_squad_delta. Net = arrival only.
    _write_transfers(tmp_path, [
        {"team": "TestFC", "transfer_type": "in", "player_name": "Bought Loanee",
         "age": 24, "fee_text": "€20.00m", "fee_eur": 20e6, "is_loan": False},
        {"team": "TestFC", "transfer_type": "out", "player_name": "Bought Loanee",
         "age": 24, "fee_text": "End of loan30/06/2026", "fee_eur": None, "is_loan": True},
    ])
    d = compute_net_squad_delta(season="2026-2027", tm_dir=tmp_path / "external" / "transfermarkt")
    club = d["testfc"]
    # arrival counted, phantom OUT dropped → net POSITIVE, zero departures
    assert club["material_in"] == 1
    assert club["material_out"] == 0
    assert club["departures_weight"] == pytest.approx(0.0)
    assert club["net_squad_delta"] > 0


# ---------------------------------------------------------------------------
# January (winter) window filter — the live-feature temporal-leak fix
# ---------------------------------------------------------------------------


def test_jan_features_winter_only() -> None:
    # jan_arrivals must count ONLY winter-window rows. A summer signing and a
    # winter signing → jan_arrivals == 1 (the winter one), not 2.
    tf = pd.DataFrame([
        {"team": "TestFC", "transfer_type": "in", "player_name": "Summer Buy",
         "fee_text": "€10.00m", "fee_eur": 10e6, "is_loan": False, "window": "summer"},
        {"team": "TestFC", "transfer_type": "in", "player_name": "Winter Buy",
         "fee_text": "€30.00m", "fee_eur": 30e6, "is_loan": False, "window": "winter"},
    ])
    r = compute_january_window_features("TestFC", tf)
    assert r["jan_arrivals"] == 1
    assert r["jan_spend"] == 30_000_000


def test_jan_features_untagged_file_is_leakfree_zero() -> None:
    # A file with NO window column (predates the backfill) must yield NO winter
    # signal — jan_arrivals == 0 — rather than re-leaking the whole season as
    # January (the old `else: assume all January` bug).
    tf = pd.DataFrame([
        {"team": "TestFC", "transfer_type": "in", "player_name": "A",
         "fee_text": "€10.00m", "fee_eur": 10e6, "is_loan": False},
        {"team": "TestFC", "transfer_type": "in", "player_name": "B",
         "fee_text": "€10.00m", "fee_eur": 10e6, "is_loan": False},
    ])
    r = compute_january_window_features("TestFC", tf)
    assert r["jan_arrivals"] == 0
    assert r["jan_spend"] == 0


def test_jan_disruption_drops_phantom_loan_out() -> None:
    # A bought-back loanee's winter "End of loan" OUT must not inflate
    # squad_disruption (he was kept). With only that phantom OUT → disruption 0.
    tf = pd.DataFrame([
        {"team": "TestFC", "transfer_type": "in", "player_name": "Bought Loanee",
         "fee_text": "€20.00m", "fee_eur": 20e6, "is_loan": False, "window": "winter",
         "minutes_played": 2000},
        {"team": "TestFC", "transfer_type": "out", "player_name": "Bought Loanee",
         "fee_text": "End of loan30/06/2026", "fee_eur": None, "is_loan": True,
         "window": "winter", "minutes_played": 2000},
    ])
    r = compute_january_window_features("TestFC", tf)
    assert r["squad_disruption"] == pytest.approx(0.0)


def test_importance_reads_minutes_from_a_record_that_carries_no_rating(tmp_path):
    """The ESPN record has minutes and no rating. Asking for the missing column
    failed the read for every season, and a departure was then weighted by fee alone."""
    import pandas as pd

    from features.transfer_impact_analysis import _player_importance_lookup

    rows = {"season": ["2025-2026"] * 3 + ["2024-2025"], "player_name": ["Lautaro Martínez", "Lautaro Martínez", "Luka Jović", "Old Boy"],
            "minutes": [90, 90, 45, 90]}
    path = tmp_path / "player_match_stats.parquet"
    pd.DataFrame(rows).to_parquet(path)
    assert _player_importance_lookup("2025-2026", path) == {"lautaro martinez": 1.0, "luka jovic": 0.25}

    # a file that does carry ratings keeps the blend it always had
    pd.DataFrame({**rows, "rating": [7.0, 8.0, 6.0, 7.0]}).to_parquet(path)
    blended = _player_importance_lookup("2025-2026", path)
    assert blended["lautaro martinez"] == 0.6 * 1.0 + 0.4 * 0.75 and blended["luka jovic"] == 0.6 * 0.25
    assert _player_importance_lookup("2019-2020", path) == {}


# ---------------------------------------------------------------------------
# What a match may know: values from before the season, moves once they happened
# ---------------------------------------------------------------------------


def _tm(tmp_path):
    d = tmp_path / "external" / "transfermarkt"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _squad(d, season, rows) -> None:
    pd.DataFrame(rows).to_parquet(d / f"market_values_{season}.parquet", index=False)


def _player(team, name, value, age=25, joined=None) -> dict:
    return {"team": team, "player_name": name, "age": age, "joined_date": joined, "market_value_eur": value}


def _matches(rows) -> pd.DataFrame:
    return pd.DataFrame(
        [{"season": s, "match_date": pd.Timestamp(day), "home_team": h, "away_team": a, "league": "serie_a"} for s, day, h, a in rows]
    )


def test_a_season_is_priced_from_the_one_before_never_from_its_own_file(tmp_path) -> None:
    """The 2022-23 page prices the breakout at 85m, his value after the title.
    In August he was worth what his transfer row says: 15m."""
    d = _tm(tmp_path)
    _squad(d, "2021_2022", [_player("Napoli", "Veteran", 20e6, age=29), _player("Roma", "Regular", 30e6, age=26)])
    _squad(d, "2022_2023", [
        _player("Napoli", "Veteran", 12e6, age=30),
        _player("Napoli", "Breakout", 85e6, age=22, joined="2022-07-01"),
        _player("Roma", "Regular", 5e6, age=27),
    ])
    pd.DataFrame([
        {"team": "Napoli", "transfer_type": "in", "player_name": "Breakout", "age": 21, "market_value_at_transfer": 15e6,
         "fee_text": "€13.30m", "fee_eur": 13.3e6, "is_loan": False, "window": "summer"},
    ]).to_parquet(d / "transfers_2022_2023.parquet", index=False)

    out = add_squad_value_features(_matches([("2022-2023", "2022-08-15", "Napoli", "Roma")]), tm_dir=d)
    row = out.iloc[0]
    assert row["home_squad_value"] == pytest.approx(20e6 + 15e6)
    assert row["home_max_player_value"] == pytest.approx(20e6)
    assert row["away_squad_value"] == pytest.approx(30e6)
    assert row["squad_value_diff"] == pytest.approx(5e6)
    assert row["squad_value_ratio"] == pytest.approx(35 / 30)
    assert row["home_squad_size"] == 2 and row["home_squad_avg_age"] == pytest.approx(26.0)

    basis = preseason_player_values(d).set_index(["season", "team", "player_key"])["basis"]
    assert basis[("2022-2023", "Napoli", "veteran")] == "prior_season"
    assert basis[("2022-2023", "Napoli", "breakout")] == "transfer"


def test_the_live_season_is_priced_like_a_finished_one(tmp_path) -> None:
    """The live season's file holds today's values. A served row must be built
    like a trained one, so it reads last season's end too."""
    d = _tm(tmp_path)
    _squad(d, "2025_2026", [_player("Inter", "A", 40e6), _player("Milan", "B", 20e6)])
    _squad(d, "2026_2027", [_player("Inter", "A", 70e6, age=26), _player("Milan", "B", 5e6, age=26)])
    out = add_squad_value_features(_matches([("2026-2027", "2026-12-06", "Inter", "Milan")]), tm_dir=d)
    assert out.iloc[0]["home_squad_value"] == pytest.approx(40e6)
    assert out.iloc[0]["away_squad_value"] == pytest.approx(20e6)


def test_a_player_counts_from_the_day_he_joined_and_a_winter_sale_stops_counting(tmp_path) -> None:
    d = _tm(tmp_path)
    _squad(d, "2021_2022", [_player("Juve", "Core", 50e6), _player("Juve", "Sold In January", 30e6), _player("Lazio", "L", 10e6)])
    _squad(d, "2022_2023", [
        _player("Juve", "Core", 50e6, age=26),
        _player("Juve", "Sold In January", 30e6, age=26),
        _player("Juve", "Late August", 9e6, age=24, joined="2022-08-30"),
        _player("Juve", "January Buy", 99e6, age=24),          # no joined date on his row
        _player("Lazio", "L", 10e6, age=26),
    ])
    pd.DataFrame([
        {"team": "Juve", "transfer_type": "in", "player_name": "Late August", "age": 24, "market_value_at_transfer": 8e6,
         "fee_text": "€8.00m", "fee_eur": 8e6, "is_loan": False, "window": "summer"},
        {"team": "Juve", "transfer_type": "in", "player_name": "January Buy", "age": 24, "market_value_at_transfer": 25e6,
         "fee_text": "€20.00m", "fee_eur": 20e6, "is_loan": False, "window": "winter"},
        {"team": "Juve", "transfer_type": "out", "player_name": "Sold In January", "age": 26, "market_value_at_transfer": 28e6,
         "fee_text": "€25.00m", "fee_eur": 25e6, "is_loan": False, "window": "winter"},
    ]).to_parquet(d / "transfers_2022_2023.parquet", index=False)

    out = add_squad_value_features(
        _matches([
            ("2022-2023", "2022-08-14", "Juve", "Lazio"),   # before the late signing
            ("2022-2023", "2022-09-10", "Juve", "Lazio"),   # after it
            ("2022-2023", "2023-01-20", "Juve", "Lazio"),   # window open: its moves are not known yet
            ("2022-2023", "2023-02-10", "Juve", "Lazio"),   # window closed
        ]),
        tm_dir=d,
    )
    assert list(out["home_squad_value"]) == pytest.approx([80e6, 88e6, 88e6, 50e6 + 8e6 + 25e6])
    assert list(out["home_squad_size"]) == [2, 3, 3, 3]


def test_a_namesake_a_generation_apart_is_not_the_same_player(tmp_path) -> None:
    d = _tm(tmp_path)
    _squad(d, "2021_2022", [_player("Parma", "Mario Rossi", 9e6, age=34), _player("Parma", "Keeper", 4e6, age=30)])
    _squad(d, "2022_2023", [_player("Parma", "Mario Rossi", 1e6, age=19), _player("Parma", "Keeper", 4e6, age=31),
                             _player("Parma", "Third", 1e6, age=20)])
    values = preseason_player_values(d)
    by_player = values[values["season"] == "2022-2023"].set_index("player_key")["value"]
    assert pd.isna(by_player["mario rossi"]) and by_player["keeper"] == pytest.approx(4e6)


def test_a_squad_mostly_without_a_known_value_is_blank_not_cheap(tmp_path) -> None:
    """A promoted club whose prior-season page is missing: three of four players
    unknown. The total of the one known player is not the squad's value."""
    d = _tm(tmp_path)
    _squad(d, "2021_2022", [_player("Inter", "Known", 5e6)])
    _squad(d, "2022_2023", [_player("Lecce", "Known", 5e6, age=26)] + [_player("Lecce", f"New {i}", 1e6) for i in range(3)])
    out = add_squad_value_features(_matches([("2022-2023", "2022-09-01", "Lecce", "Inter")]), tm_dir=d)
    assert pd.isna(out.iloc[0]["home_squad_value"]) and pd.isna(out.iloc[0]["squad_value_diff"])
    assert out.iloc[0]["home_squad_size"] == 4

    # ... and the page of the season it spent in the division below fills it
    pd.DataFrame([_player("Lecce", f"New {i}", 2e6, age=24) for i in range(3)]).to_parquet(
        d / "prior_season_squads_2022_2023.parquet", index=False
    )
    out = add_squad_value_features(_matches([("2022-2023", "2022-09-01", "Lecce", "Inter")]), tm_dir=d)
    assert out.iloc[0]["home_squad_value"] == pytest.approx(5e6 + 3 * 2e6)


def _winter_and_summer_file(d) -> None:
    pd.DataFrame([
        {"team": "Roma", "transfer_type": "in", "player_name": "Summer Buy", "fee_text": "€10.00m", "fee_eur": 10e6,
         "is_loan": False, "window": "summer"},
        {"team": "Roma", "transfer_type": "out", "player_name": "Summer Sale", "fee_text": "€4.00m", "fee_eur": 4e6,
         "is_loan": False, "window": "summer"},
        {"team": "Roma", "transfer_type": "in", "player_name": "Back From Loan", "fee_text": "End of loan30/06/2022", "fee_eur": None,
         "is_loan": True, "window": "summer"},
        {"team": "Roma", "transfer_type": "in", "player_name": "Winter Buy", "fee_text": "€30.00m", "fee_eur": 30e6,
         "is_loan": False, "window": "winter"},
        {"team": "Roma", "transfer_type": "out", "player_name": "Winter Sale", "fee_text": "€6.00m", "fee_eur": 6e6,
         "is_loan": False, "window": "winter"},
    ]).to_parquet(d / "transfers_2022_2023.parquet", index=False)


def test_the_winter_window_exists_only_once_it_has_closed(tmp_path) -> None:
    """jan_* sat on every match of the season: a September match knew how many
    players would arrive and leave in January."""
    d = _tm(tmp_path)
    _winter_and_summer_file(d)
    frame = _matches([
        ("2022-2023", "2022-09-10", "Roma", "Lecce"),
        ("2022-2023", "2023-01-28", "Lecce", "Roma"),
        ("2022-2023", "2023-02-04", "Roma", "Lecce"),
    ])
    out = add_transfer_impact_features(frame, tm_dir=d)
    assert list(out["home_jan_arrivals"]) == [0, 0, 1]
    assert list(out["away_jan_arrivals"]) == [0, 0, 0]
    assert list(out["home_jan_spend"]) == [0, 0, 30_000_000]
    assert list(out["home_squad_disruption"]) == pytest.approx([0.0, 0.0, 0.02])
    assert "home_signing_integration" not in out.columns

    activity = add_transfer_activity_features(frame, tm_dir=d)
    assert list(activity["home_transfer_spend"]) == pytest.approx([10e6, float("nan"), 40e6], nan_ok=True)
    assert list(activity["away_transfer_spend"]) == pytest.approx([float("nan"), 10e6, float("nan")], nan_ok=True)
    assert list(activity["home_net_spend"])[::2] == pytest.approx([6e6, 30e6])
    assert list(activity["home_transfers_in"])[::2] == [1, 2], "a player back from a loan is not an arrival"
    assert list(activity["home_transfers_out"])[::2] == [1, 2]


def test_a_row_reads_the_same_whether_or_not_later_seasons_are_on_disk(tmp_path) -> None:
    d = _tm(tmp_path)
    _squad(d, "2021_2022", [_player("Inter", "A", 40e6), _player("Milan", "B", 20e6)])
    _squad(d, "2022_2023", [_player("Inter", "A", 60e6, age=26), _player("Milan", "B", 10e6, age=26)])
    frame = _matches([("2022-2023", "2022-10-01", "Inter", "Milan")])
    before = add_squad_value_features(frame, tm_dir=d)
    _squad(d, "2023_2024", [_player("Inter", "A", 90e6, age=27), _player("Milan", "B", 1e6, age=27)])
    after = add_squad_value_features(frame, tm_dir=d)
    pd.testing.assert_frame_equal(before, after)
