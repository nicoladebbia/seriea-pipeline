"""best_pick_per_match — the advisory that ranks every match's best angle.

The advisory must (1) prefer credible in-band edges over out-of-band
mirages, (2) let noise-tier markets top a match only when nothing
validated has a price, (3) skip quarter/whole O/U lines the goals model
has no probability for, and (4) never crash the money path — it's pure.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.betting.betting_unified import best_pick_per_match


def _pred(match="A vs B", ph=0.5, pd=0.3, pa=0.2):
    return {"match": match, "date": "2026-09-05", "time": "18:00",
            "league": "serie_a",
            "probabilities": {"home": ph, "draw": pd, "away": pa}}


def test_in_band_edge_outranks_out_of_band_mirage():
    # Home: p=0.5 @ 2.10 -> +5% (in band). Away: p=0.2 @ 12.0 -> +140% (mirage).
    odds = {"A vs B": {"h2h": {"best_home": 2.10, "best_draw": 3.0,
                               "best_away": 12.0, "bookmakers_count": 20}}}
    picks = best_pick_per_match([_pred()], odds, [], {}, band=(2.0, 12.0))
    assert len(picks) == 1
    best = picks[0]["best"]
    assert best["selection"] == "Home" and best["in_band"]
    # the mirage is still visible in top3, flagged
    mirage = [c for c in picks[0]["top3"] if c["selection"] == "Away"]
    assert mirage and not mirage[0]["in_band"]


def test_noise_tier_only_tops_without_validated_price():
    # No h2h/totals at all; only a BTTS price + noise-tier model prob.
    extra = {"A vs B": {"btts": {"best_yes": 2.2, "best_no": 1.7,
                                 "bookmakers_count": 3}}}
    btts = [{"match": "A vs B", "btts_yes": 0.55, "btts_no": 0.45}]
    picks = best_pick_per_match([_pred()], {}, [], extra, btts)
    assert picks[0]["best"]["tier"] == "noise"
    # ...but with any validated candidate present, noise never wins
    odds = {"A vs B": {"h2h": {"best_home": 2.05, "best_draw": 3.2,
                               "best_away": 5.0, "bookmakers_count": 10}}}
    picks2 = best_pick_per_match([_pred()], odds, [], extra, btts)
    assert picks2[0]["best"]["tier"] != "noise"


def test_ou_quarter_lines_skipped_half_lines_priced():
    gp = [{"match": "A vs B", "over_2_5": 0.55}]
    odds = {"A vs B": {"h2h": {}, "totals": [
        {"line": 2.5, "best_over": 1.95, "best_under": 1.95,
         "bookmakers_count": 5},
        {"line": 2.25, "best_over": 2.04, "best_under": 1.86,
         "bookmakers_count": 5},   # quarter line: no model prob -> skipped
        {"line": 3.0, "best_over": 2.4, "best_under": 1.6,
         "bookmakers_count": 5},   # whole line -> skipped
    ]}}
    picks = best_pick_per_match([_pred()], odds, gp, {})
    markets = {(c["market"], c["selection"]) for c in picks[0]["top3"]}
    assert ("O/U", "Over 2.5") in markets
    assert not any("2.25" in s or "3.0" in s for _, s in markets)


def test_thin_market_guard_and_missing_prob():
    # 1 bookmaker -> excluded; missing model prob -> excluded; no crash
    odds = {"A vs B": {"h2h": {"best_home": 3.0, "bookmakers_count": 1}}}
    picks = best_pick_per_match([_pred()], odds, [], {})
    assert picks == []  # nothing credible to say
    picks2 = best_pick_per_match([{"match": "A vs B", "probabilities": {}}],
                                 odds, [], {})
    assert picks2 == []


def test_every_match_on_the_slate_gets_a_row():
    preds = [_pred("A vs B"), _pred("C vs D", 0.4, 0.3, 0.3)]
    odds = {m: {"h2h": {"best_home": 2.2, "best_draw": 3.3, "best_away": 4.0,
                        "bookmakers_count": 8}} for m in ("A vs B", "C vs D")}
    picks = best_pick_per_match(preds, odds, [], {})
    assert {p["match"] for p in picks} == {"A vs B", "C vs D"}
    for p in picks:
        assert p["best"]["edge_pct"] == p["top3"][0]["edge_pct"]


# ── bot surface: /picks handler + AI budget gate ─────────────────────────


def test_handle_picks_renders_every_label_and_tolerates_missing(tmp_path, monkeypatch):
    """/picks reads data/upcoming/picks.json (scripts/betting/picks.py): one
    clean card per match, bets in plain Italian with the team names."""
    import json

    import scripts.pipeline.telegram_bot as tb

    monkeypatch.setattr(tb, "PROJECT_ROOT", tmp_path)
    assert "picks.json" in tb._handle_picks()
    up = tmp_path / "data" / "upcoming"
    up.mkdir(parents=True)
    doc = {"generated_at": "2026-09-05T12:00:00+00:00",
           "counts": {"VALUE": 1, "LEAN": 1, "NO_EDGE": 1},
           "picks": [
               {"match": "A vs B", "home_team": "Lazio", "away_team": "Milan", "date": "2026-09-05",
                "kickoff_utc": "2026-09-12T16:00:00+00:00", "label": "VALUE", "stage": "selected",
                "pick": {"bet_type": "O/U 1.5", "selection": "Over 1.5", "odds": 1.41, "edge_pct": 6.5,
                         "tier": "engine"},
                "lean": {"bet_type": "Doppia chance", "selection": "X2", "odds": 1.4, "edge_pct": 9.6, "tier": "B"},
                "reason": "r"},
               {"match": "C vs D", "home_team": "Genoa", "away_team": "Frosinone", "date": "2026-09-06",
                "label": "LEAN",
                "pick": {"bet_type": "1x2 finale", "selection": "1", "odds": 2.9, "edge_pct": 4.4, "tier": "A",
                         "engine_note": "engine rejected it: veto_factor:cold_home at +1.8% (band 7.0-10.0%)"},
                "alternatives": [{"bet_type": "Under/over", "selection": "Over 2.5", "odds": 1.9, "edge_pct": 2.0,
                                  "tier": "B"}],
                "exotic": [{"bet_type": "Assist giocatore", "player": "Federico Dimarco", "selection": "Sì",
                            "odds": 4.5, "edge_pct": 3.5, "tier": "C", "n_books": 1}],
                "reason": "r"},
               {"match": "E vs F", "home_team": "Como", "away_team": "Parma", "date": "2026-09-06",
                "label": "NO_EDGE", "pick": None,
                "most_probable": {"bet_type": "1x2 finale", "selection": "1", "odds": 1.5, "edge_pct": -4.0,
                                  "tier": "A"},
                "reason": "r"},
           ]}
    (up / "picks.json").write_text(json.dumps(doc))
    out = tb._handle_picks()
    assert "<b>LAZIO – MILAN</b> · sab 12/09 18:00" in out
    # the real bet is its own line, marked as such; a paper section follows
    assert "💰 <b>Over 1.5 gol @1.41 · +6.5%</b> <i>vera · in slip</i>" in out
    assert "📝 <i>carta €10 l'una · 1 · si scrivono a T-30</i>\n📝 <b>Milan o pareggio @1.40 · +9.6%</b>" in out
    # a match with no real bet says so, then lists its paper bets, all marked 📝
    assert "💰 <i>nessuna vera</i>\n📝 <i>carta €10 l'una · 3 · si scrivono a T-30</i>" in out
    assert "📝 <b>Genoa vince @2.90 · +4.4% ✓</b>" in out and "motore: veto fattori" in out
    assert "📝 Dimarco assist @4.50 · +3.5% ~ (1 book)" in out
    assert "📝 Over 2.5 gol @1.90 · +2.0%" in out
    assert "▫️" not in out and "🎲" not in out
    # no edge anywhere: no real, no paper, the most probable shown as a non-bet
    assert "💰 <i>nessuna vera</i>\n📝 <i>nessuna carta</i>\n➖ Como vince @1.50 · -4.0% ✓ <i>il più probabile" in out
    assert "💰 1 con puntata vera · 📝 4 scommesse carta su 2 partite" in out
    assert "carta €10" in out and "tasso base" in out          # the legend
    assert out.count("<b>Over") == 1 and out.count("<b>Genoa") == 1  # only the best bet is bold


def test_the_picks_card_says_when_its_paper_prices_cannot_be_taken():
    """With no Odds API key the slate is priced from the free fixtures file.
    The card shows those picks and says, once, that nobody could take the
    price: the verdict is the gate's own rule, asked again when the card is
    read, and the line is absent when every price is a fresh live capture."""
    from datetime import UTC, datetime

    import scripts.pipeline.telegram_bot as tb

    now = datetime(2026, 12, 5, 16, 30, tzinfo=UTC)
    live = {"bet_type": "1x2 finale", "selection": "1", "odds": 2.0, "edge_pct": 4.0,
            "price_source": "the-odds-api.com", "priced_at": "2026-12-05T16:05:00+00:00"}
    sample = dict(live, price_source="football-data.co.uk", priced_at="2026-12-04T14:39:27+00:00")
    assert tb._paper_price_note([live, dict(live)], now) == ""
    assert tb._paper_price_note([], now) == ""
    note = tb._paper_price_note([live, sample, dict(sample)], now)
    assert "2 di 3 quote carta non si possono prendere adesso" in note
    assert "campione pubblicato da football-data.co.uk" in note and "non conta per promuovere" in note
    # a live capture that has aged out, and a pick with no stamp at all: said too, with no source to blame
    stale = dict(live, priced_at="2026-12-05T09:00:00+00:00")
    bare = {"bet_type": "1x2 finale", "selection": "1", "odds": 2.0, "edge_pct": 4.0}
    assert "2 di 2" in tb._paper_price_note([stale, bare], now)
    assert "quota vecchia o senza orario" in tb._paper_price_note([stale, bare], now)
    # the same capture read half a day later is no longer one a bet can be taken at
    assert "1 di 1" in tb._paper_price_note([live], datetime(2026, 12, 6, 9, 0, tzinfo=UTC))


def test_ai_budget_gate_caps_and_rolls_over(tmp_path, monkeypatch):
    import json
    from datetime import date

    import scripts.pipeline.telegram_bot as tb

    f = tmp_path / "tg_ai_usage.json"
    monkeypatch.setattr(tb, "_AI_USAGE_FILE", f)
    monkeypatch.setattr(tb, "_AI_DAILY_CALLS", 2)
    assert tb._ai_budget_ok() and tb._ai_budget_ok()
    assert not tb._ai_budget_ok()          # third call blocked
    st = json.loads(f.read_text())
    assert st["calls"] == 2 and st["date"] == date.today().isoformat()
    # yesterday's counter resets
    f.write_text(json.dumps({"date": "2020-01-01", "calls": 99}))
    assert tb._ai_budget_ok()


def test_send_message_keeps_formatting_on_a_network_blip(monkeypatch):
    """2026-09-05: a connection reset on chunk 2 of /picks resent it without
    parse_mode and the phone showed literal <b> tags. A network error retries
    with the same params; only an HTTP 400 strips the markup."""
    import scripts.pipeline.telegram_bot as tb

    calls = []
    outcomes = iter(["network", "ok"])

    def fake_request(token, method, params=None, timeout=35):
        st = next(outcomes)
        tb._LAST_TG_STATUS = st
        calls.append(dict(params))
        return {"message_id": 1} if st == "ok" else None

    monkeypatch.setattr(tb, "_tg_request", fake_request)
    monkeypatch.setattr(tb.time, "sleep", lambda s: None)
    assert tb._tg_send_message("t", "c", "<b>x</b>") is True
    assert [c.get("parse_mode") for c in calls] == ["HTML", "HTML"]

    calls.clear()
    outcomes = iter(["http:400", "ok"])
    assert tb._tg_send_message("t", "c", "<b>x</b>") is True
    assert [c.get("parse_mode") for c in calls] == ["HTML", None]

    calls.clear()
    outcomes = iter(["network", "network"])
    assert tb._tg_send_message("t", "c", "<b>x</b>") is False
    assert len(calls) == 2 and all(c.get("parse_mode") == "HTML" for c in calls)


def test_handle_picks_never_lists_the_value_bet_or_the_lean_twice(tmp_path, monkeypatch):
    import json

    import scripts.pipeline.telegram_bot as tb

    monkeypatch.setattr(tb, "PROJECT_ROOT", tmp_path)
    up = tmp_path / "data" / "upcoming"
    up.mkdir(parents=True)
    x2 = {"bet_type": "Doppia chance", "selection": "X2", "odds": 1.4, "edge_pct": 9.6, "tier": "B",
          "probability_pct": 78.0, "implied_pct": 71.4, "n_books": 3}
    doc = {"generated_at": "2026-09-05T12:00:00+00:00", "counts": {"VALUE": 1, "LEAN": 0, "NO_EDGE": 0},
           "picks": [{"match": "Lazio vs Milan", "home_team": "Lazio", "away_team": "Milan", "date": "2026-09-12",
                      "label": "VALUE", "stage": "selected",
                      "pick": {"bet_type": "O/U 1.5", "selection": "Over 1.5", "odds": 1.41, "edge_pct": 6.5,
                               "tier": "engine", "probability_pct": 78.0},
                      "lean": x2,
                      "alternatives": [{"bet_type": "Under/over", "selection": "Over 1.5", "odds": 1.41,
                                        "edge_pct": 10.0, "tier": "B", "probability_pct": 78.0,
                                        "implied_pct": 70.9, "n_books": 3}, x2],
                      "reason": "r"}]}
    (up / "picks.json").write_text(json.dumps(doc))
    out = tb._handle_picks()
    assert out.count("@1.41") == 1 and out.count("@1.40") == 1
    assert not [ln for ln in out.splitlines() if ln.startswith("▫️")]



def test_handle_picks_one_bet_per_family_and_at_most_four_lines(tmp_path, monkeypatch):
    """Nicola, 2026-09-05: 3-4 bets per match, never two lines of the same
    stat for one player (Laurienté over 0.5 AND over 1.5 SoT), never two
    totals on the same side (Under 3.5 AND Under 4.5), never both winners
    (Udinese vince AND Lazio vince); shots say total or on target; no
    negative-edge filler line."""
    import json

    import scripts.pipeline.telegram_bot as tb

    monkeypatch.setattr(tb, "PROJECT_ROOT", tmp_path)
    up = tmp_path / "data" / "upcoming"
    up.mkdir(parents=True)

    def row(bt, sel, odds, edge, player=None, tier="B", lineup="predicted", start_pct=71.7):
        return {"bet_type": bt, "selection": sel, "odds": odds, "edge_pct": edge, "player": player, "tier": tier,
                "lineup": lineup if player else None, "start_pct": start_pct if player else None}

    doc = {"generated_at": "2026-09-05T12:00:00+00:00", "counts": {"VALUE": 0, "LEAN": 2, "NO_EDGE": 0},
           "picks": [
               {"match": "Bologna vs Sassuolo", "home_team": "Bologna", "away_team": "Sassuolo",
                "date": "2026-09-06", "label": "LEAN",
                "pick": row("Tiri in porta", "Over 1.5", 5.0, 10.5, "Armand Laurienté", "A", lineup="confirmed"),
                "alternatives": [row("Under/over", "Under 3.5", 1.49, 4.9), row("Under/over", "Under 4.5", 1.15, 3.2),
                                 row("1x2 finale", "1", 2.9, 4.4, None, "A"), row("Doppia chance", "X2", 1.5, 2.0),
                                 row("Goal", "No", 2.24, 6.8)],
                "exotic": [row("Tiri in porta", "Over 0.5", 1.83, 7.2, "Armand Laurienté", "A"),
                           row("Tiri totali del giocatore", "Over 0.5", 2.8, 3.0, "Nikola Drobnic", "A")],
                "exotic_fallback": row("Tiri totali del giocatore", "Over 0.5", 1.11, -4.7, "Antonio Raimondo", "A"),
                "reason": "r"},
           ]}
    (up / "picks.json").write_text(json.dumps(doc))
    out = tb._handle_picks()
    card = [ln for ln in out.splitlines() if ln[:1] in "💰📝▫️🎲➖" and "@" in ln]
    assert card == [
        "📝 <b>Laurienté over 1.5 tiri in porta @5.00 · +10.5% ✓</b>",   # official sheet: no XI marker
        "📝 Under 3.5 gol @1.49 · +4.9%",
        "📝 Bologna vince @2.90 · +4.4% ✓",
        "📝 Gol entrambe: no @2.24 · +6.8%",
    ]
    # 8 candidates are journaled (Laurienté SoT twice is one family on the card, two bets in the journal)
    assert "📝 <i>carta €10 l'una · 8 · si scrivono a T-30 · 4 altre</i>" in out
    assert "Raimondo" not in out and "Drobnic" not in out  # no filler, cap at 4 lines
    doc["picks"][0]["alternatives"] = []
    (up / "picks.json").write_text(json.dumps(doc))
    out = tb._handle_picks()
    # predicted XI: the card says so, with the predictor's start% (Pašalić was
    # listed off a predicted XI while not in the squad, 2026-09-05)
    assert "📝 Drobnic over 0.5 tiri totali @2.80 · +3.0% ✓ · XI prob. 72%" in out
    assert out.count("Laurienté") == 1 and "XI prob. = giocatore atteso" in out


def test_first_half_families_read_in_italian_and_dedup_with_the_ht_result():
    """2026-09-05: `Goal 1° tempo` and `Doppia chance 1° tempo` (simulator rows
    priced from the btts_h1 / double_chance_h1 feed) get plain wording, and a
    HT double chance is the same family as the HT 1x2 — one per card."""
    import scripts.pipeline.telegram_bot as tb

    assert tb._human_bet({"bet_type": "Goal 1° tempo", "selection": "No"}, "Roma", "Atalanta") == "1° tempo gol entrambe: no"
    assert tb._human_bet({"bet_type": "Doppia chance 1° tempo", "selection": "X2"}, "Roma", "Atalanta") == "1° tempo Atalanta o pari"
    assert tb._human_bet({"bet_type": "Doppia chance 1° tempo", "selection": "12"}, "Roma", "Atalanta") == "1° tempo non pari"
    assert tb._bet_family({"bet_type": "Doppia chance 1° tempo", "selection": "X2"}) == \
        tb._bet_family({"bet_type": "1° tempo 1x2", "selection": "2"})
    assert tb._bet_family({"bet_type": "Goal 1° tempo", "selection": "No"}) != \
        tb._bet_family({"bet_type": "Goal", "selection": "No"})
