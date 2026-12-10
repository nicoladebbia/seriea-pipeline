"""Tests for the fantacalcio round parser and the per-round scorer.

Every case here is a mistake that was actually made or actually possible against the live
page, not a restatement of the happy path:

  * `data-value="55"` is the site's senza-voto sentinel. A parser that reads it as a
    rating puts a 55-point voto into a team total.
  * "Player of the match" is a bonus COLUMN worth ZERO. Weighting it +1 was wrong for nine
    players a round and reconciled to exactly -1.
  * Cards are in the grade span's CLASS, not the bonus columns, so a bonus-only parser
    misses every booking silently.
  * The fantavoto must NOT be range-guarded -- guarding it discards double-figure hauls.
"""
import hashlib

import pytest

from scripts.fantacalcio.live_scores import parse
from scripts.fantacalcio.tracker import _modifier, _pick

TABLE = [(6.00, 1), (6.50, 3), (7.00, 6)]
OFFICE = [5.0, 4.5, 4.5]


def _row(slug, role, grade_cls, grade, fanta, bonuses=()):
    pills = (f'<div class="pill"><span class="player-grade {grade_cls}" '
             f'data-value="{grade}"></span>'
             f'<span class="player-fanta-grade" data-value="{fanta}"></span></div>') * 3
    bon = "".join(f'<span class="player-bonus cell" data-value="{v}" title="{t}"></span>'
                  for t, v in bonuses)
    return (f'<tr><td><div class="player-item cell">'
            f'<span class="role" data-value="{role}"></span>'
            f'<a class="player-name player-link" href="https://www.fantacalcio.it'
            f'/serie-a/squadre/inter/{slug}/999/2025-26"><span>X</span></a></div></td>'
            f'<td><div class="group">{pills}</div></td>'
            f'<td><div class="group">{bon}</div></td></tr>')


def test_sv_sentinel_is_not_a_rating():
    """55 must become sv. Reading it as 55.0 poisons the whole team total."""
    df = parse(_row("a", "c", "yellow-card", "55", "55"))
    assert len(df) == 1
    assert df.voto.iloc[0] is None or pytest.approx(0) != df.voto.iloc[0]
    assert not bool(df.played.iloc[0])
    assert df.fantavoto.iloc[0] is None


def test_player_of_the_match_is_worth_nothing():
    """Scamacca: voto 7, one goal, POTM. Published fantavoto is 10, not 11."""
    df = parse(_row("s", "a", "", "7", "10",
                    (("Gol segnati", "1"), ("Player of the match", "1"))))
    assert df.bonus.iloc[0] == pytest.approx(3.0)
    assert df.fantavoto.iloc[0] == pytest.approx(10.0)


def test_cards_come_from_the_grade_class_not_the_bonus_columns():
    df = parse(_row("m", "c", "yellow-card", "5,5", "5"))
    assert df.cards.iloc[0] == pytest.approx(-0.5)
    df = parse(_row("c", "d", "red-card", "4,5", "3,5"))
    assert df.cards.iloc[0] == pytest.approx(-1.0)


def test_fantavoto_is_not_range_guarded():
    """A 13.5 haul must survive. The [0,10] guard belongs to the voto alone."""
    df = parse(_row("h", "a", "", "8", "13,5", (("Gol segnati", "1"),)))
    assert df.fantavoto.iloc[0] == pytest.approx(13.5)


def test_modifier_bands_and_office_votes():
    assert _modifier(7.0, [7.0, 7.0, 7.0], TABLE, OFFICE) == 6
    assert _modifier(6.5, [6.5, 6.5, 6.5], TABLE, OFFICE) == 3
    assert _modifier(5.9, [5.9, 5.9, 5.9], TABLE, OFFICE) == 0
    assert _modifier(None, [7.0, 7.0, 7.0], TABLE, OFFICE) == 0
    # Two defenders: the third takes the 5.0 voto d'ufficio, pulling 7.0 down to 6.5.
    assert _modifier(7.0, [7.0, 7.0], TABLE, OFFICE) == 3


def _roster():
    out = []
    for role, n in (("P", 3), ("D", 8), ("C", 8), ("A", 6)):
        for i in range(n):
            out.append({"id": int(f"{ord(role)}{i:02d}"), "nome": f"{role}{i}",
                        "R": role, "team": "t", "paid": 1, "proj": 100 - i})
    return out


def _votes(roster, missing=()):
    return {p["id"]: {"voto": 6.5, "fantavoto": 6.5, "bonus": 0.0, "cards": 0.0}
            for p in roster if p["id"] not in missing}


def test_three_defender_module_forfeits_the_modifier():
    roster = _roster()
    got = _pick(roster, _votes(roster), TABLE, OFFICE, "actual")
    nd = int(got["module"].split("-")[0])
    assert (got["modifier"] > 0) == (nd >= 4)


def test_substitutions_are_capped_and_same_role():
    """Bench the top four defenders. At most three come back, and only defenders."""
    roster = _roster()
    missing = {p["id"] for p in roster if p["R"] == "D"}
    missing = set(sorted(missing)[:4])
    got = _pick(roster, _votes(roster, missing), TABLE, OFFICE, "proj")
    # Literal 3, deliberately not the module's MAX_SUBS: asserting against the constant
    # moves the goalposts with it, and a raised cap passes a test that imports it.
    assert len(got["subs"]) <= 3
    assert len(got["subs"]) == 3
    for s in got["subs"]:
        assert s["out"][0] == s["in"][0]      # same role letter
    assert len(got["xi"]) == 11


def test_unsubstituted_starter_scores_zero_not_none():
    """Every defender out and the bench exhausted: the XI is still 11 and still totals."""
    roster = _roster()
    missing = {p["id"] for p in roster if p["R"] == "D"}
    got = _pick(roster, _votes(roster, missing), TABLE, OFFICE, "proj")
    assert len(got["xi"]) == 11
    assert isinstance(got["total"], float)
    assert any(e["fantavoto"] is None for e in got["xi"])


def test_hindsight_is_never_below_settable():
    """The ceiling is a ceiling. If this inverts, the settable lineup is peeking."""
    roster = _roster()
    missing = {p["id"] for p in roster if p["R"] in "DC"}
    missing = set(sorted(missing)[:5])
    v = _votes(roster, missing)
    s = _pick(roster, v, TABLE, OFFICE, "proj")
    h = _pick(roster, v, TABLE, OFFICE, "actual")
    assert h["total"] >= s["total"] - 1e-9


# ---- XI advisor -----------------------------------------------------------
# The advisor's paid lesson is baked in as a true positive: on its first run it
# fielded Milan's 134-minute backup keeper over Svilar, because conditional levels
# tied and nothing weighted them by the chance of actually playing.

from scripts.fantacalcio.xi_advisor import HOME_ADJ, advise  # noqa: E402


def _sq(extra=None):
    """A minimal legal squad: 1P/4D/3C/3A across two teams, all certain starters."""
    ps = [
        {"id": 1, "nome": "GK", "R": "P", "team": "Roma", "level": 6.1, "voto": 6.2},
        *[{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "Roma",
           "level": 6.0, "voto": 6.1} for i in range(4)],
        *[{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "Lecce",
           "level": 6.3, "voto": 6.2} for i in range(3)],
        *[{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "Lecce",
           "level": 6.8, "voto": 6.3} for i in range(3)],
    ]
    return ps + (extra or [])


FIX = {"Roma": {"opp": "Lecce", "home": 1, "ts": None},
       "Lecce": {"opp": "Roma", "home": 0, "ts": None}}
ELO = {"Roma": 1500.0, "Lecce": 1400.0}


def test_backup_keeper_cannot_outrank_the_starter():
    """The regression that shipped: backup exp HIGHER, p_play 20x lower -> bench.

    Precondition asserted first (rejection-test rule): without the p_play weighting
    the backup's conditional exp really is the larger number, so a ranking on exp
    alone would field him.
    """
    backup = {"id": 99, "nome": "Backup", "R": "P", "team": "Lecce",
              "level": 6.6, "voto": 6.3, "p_play": 0.04}
    squad = _sq([backup])
    for p in squad:
        p.setdefault("p_play", 0.9)
    adv = advise(squad, FIX, ELO, {})
    b = next(x for x in adv["bench"] + adv["xi"] if x["nome"] == "Backup")
    gk = next(x for x in adv["xi"] + adv["bench"] if x["nome"] == "GK")
    assert b["exp"] > gk["exp"]          # the trap is real: conditional exp says backup
    assert gk in adv["xi"] and b in adv["bench"]   # p_play overrules it


def test_injured_player_is_unavailable_not_fielded():
    squad = _sq()
    adv = advise(squad, FIX, ELO, {30: "knee — out until ~2027-01-01"})
    names = [x["nome"] for x in adv["xi"]]
    assert "A0" not in names
    u = next(x for x in adv["unavailable"] if x["nome"] == "A0")
    assert "knee" in u["inj"]


def test_home_and_elo_lift_expected_voto():
    """Fixture terms must point the right way: home > away, stronger > weaker."""
    squad = _sq()
    home = advise(squad, FIX, ELO, {})
    away_fix = {"Roma": {"opp": "Lecce", "home": 0, "ts": None},
                "Lecce": {"opp": "Roma", "home": 1, "ts": None}}
    away = advise(squad, away_fix, ELO, {})
    gk_h = next(x for x in home["xi"] if x["R"] == "P")
    gk_a = next(x for x in away["xi"] if x["R"] == "P")
    assert gk_h["exp"] - gk_a["exp"] == pytest.approx(HOME_ADJ["P"], abs=0.011)
    flat = advise(squad, FIX, {"Roma": 1400.0, "Lecce": 1400.0}, {})
    gk_f = next(x for x in flat["xi"] if x["R"] == "P")
    assert gk_h["exp"] > gk_f["exp"]     # +100 Elo edge is worth something


def test_no_fixture_means_unavailable():
    squad = _sq([{"id": 98, "nome": "Ghost", "R": "A", "team": "Genoa",
                  "level": 9.9, "voto": 9.9}])
    adv = advise(squad, FIX, ELO, {})
    g = next(x for x in adv["unavailable"] if x["nome"] == "Ghost")
    assert g["why"] == "no fixture this round"
    assert all(x["nome"] != "Ghost" for x in adv["xi"])


def test_rows_without_p_play_are_certain_starters():
    """Back-compat: callers that never model titolarita get pure conditional ranking."""
    adv = advise(_sq(), FIX, ELO, {})
    assert all(x["p_play"] == 1.0 for x in adv["xi"])
    gk_pp = next(x["p_play"] for x in adv["xi"] if x["R"] == "P")
    assert adv["total"] == pytest.approx(
        sum(x["exp"] for x in adv["xi"]) + adv["modifier"]
        + adv["p_cs"] * gk_pp, abs=0.15)


# ---- bench structure ------------------------------------------------------
# League rule (Nicola 2026-09-02): the bench is 9 ORDERED slots — 1P, 3D, 3C,
# 2A — and auto-subs promote within the role group. A flat exp_slot sort (the
# pre-fix behaviour) puts the best striker first, which is the wrong entry order.


def _full_squad():
    """25-man legal roster: 3P/8D/8C/6A, exp gradients inside each role."""
    def mk(i, n, r, t, lv):
        return {"id": i, "nome": n, "R": r, "team": t,
                "level": lv, "voto": 6.0, "p_play": 0.9}
    ps = [mk(i, f"P{i}", "P", "Roma", 6.5 - i * 0.2) for i in range(3)]
    ds = [mk(10 + i, f"D{i}", "D", "Roma", 6.4 - i * 0.1) for i in range(8)]
    cs = [mk(20 + i, f"C{i}", "C", "Lecce", 6.5 - i * 0.1) for i in range(8)]
    # strikers level HIGH so a flat sort would front-load them on the bench
    as_ = [mk(30 + i, f"A{i}", "A", "Lecce", 7.4 - i * 0.1) for i in range(6)]
    return ps + ds + cs + as_


def test_bench_is_nine_league_slots_in_role_order():
    adv = advise(_full_squad(), FIX, ELO, {})
    roles = [x["R"] for x in adv["bench"]]
    assert roles == ["P", "D", "D", "D", "C", "C", "C", "A", "A"]
    # rejection-test precondition: the flat sort really would order differently —
    # the best benched striker outscores the benched keeper on exp_slot
    best_a = max(x["exp_slot"] for x in adv["bench"] if x["R"] == "A")
    assert best_a > adv["bench"][0]["exp_slot"]
    # inside a role group, slots descend by exp (that IS the entry order:
    # auto-subs skip no-voto players, so raw expected voto ranks the subs)
    for r in "DCA":
        grp = [x["exp"] for x in adv["bench"] if x["R"] == r]
        assert grp == sorted(grp, reverse=True)


def test_tribuna_is_the_remainder_and_nothing_is_lost():
    squad = _full_squad()
    adv = advise(squad, FIX, ELO, {})
    xi = {x["nome"] for x in adv["xi"]}
    bench = {x["nome"] for x in adv["bench"]}
    trib = {x["nome"] for x in adv["tribuna"]}
    assert len(xi) == 11 and len(bench) == 9
    assert not (xi & bench) and not (xi & trib) and not (bench & trib)
    assert xi | bench | trib == {p["nome"] for p in squad}


def test_short_role_pool_leaves_bench_slot_empty_not_stolen():
    """Only 1 spare keeper -> exactly 1 P bench slot; no role borrows another's."""
    squad = [p for p in _full_squad() if p["nome"] != "P2"]
    adv = advise(squad, FIX, ELO, {})
    roles = [x["R"] for x in adv["bench"]]
    assert roles.count("P") == 1 and len(roles) == 9 - 0  # 1P still fits (2 keepers)
    squad = [p for p in squad if p["nome"] != "P1"]       # now only the XI keeper
    adv = advise(squad, FIX, ELO, {})
    roles = [x["R"] for x in adv["bench"]]
    assert roles.count("P") == 0 and roles.count("D") == 3


# ---- probabili parser + p_play override -----------------------------------
# Structure mirrors the live specimen (2026-09-02): team cards with
# starters/reserves lists, ballot percentages OUTSIDE the cards, pids in hrefs.

from scripts.fantacalcio.probabili import (  # noqa: E402
    BALLOT_CLAMP,
    P_RESERVE,
    P_STARTER,
    p_play_override,
    status_by_pid,
)
from scripts.fantacalcio.probabili import parse as prob_parse  # noqa: E402


def _team_card(name, base_pid):
    # s0 and s2 carry the page's titolarita bar (s0's ballot must still win);
    # r0 is a 60% super-sub — the bar beats the flat P_RESERVE for him.
    def bar(i):
        pct = {0: 35, 2: 65}.get(i)
        return (f'<div class="progress"><div class="progress-bar" '
                f'aria-valuenow="{pct}"></div></div>') if pct is not None else ""
    starters = "".join(
        f'<li><a href="/serie-a/squadre/x/s{i}/{base_pid + i}" class="player-name">'
        f"<span>S{i}</span></a>{bar(i)}</li>" for i in range(11))
    reserves = "".join(
        f'<li><a href="/serie-a/squadre/x/r{i}/{base_pid + 50 + i}" class="player-name">'
        f"<span>R{i}</span></a>"
        + ('<div class="progress-bar" aria-valuenow="60"></div>' if i == 0 else "")
        + "</li>" for i in range(4))
    return (f'<div class="card team-card"><h6 class="h6 team-name">{name}</h6>'
            f'<h6 class="h6 team-formation">3-5-2</h6>'
            f'<ul class="player-list starters">{starters}</ul>'
            f'<ul class="player-list reserves">{reserves}</ul></div>')


def _page(n_teams=20):
    cards = "".join(_team_card(f"Team{i}", 1000 + 100 * i) for i in range(n_teams))
    ballots = ('<ul class="ballot-list"><li><a href="/serie-a/squadre/x/s0/1000">'
               '<span>S0</span></a> <strong class="percentage">40</strong></li>'
               '<li><a href="/serie-a/squadre/x/s1/1001"><span>S1</span></a> '
               '<strong class="percentage">99</strong></li></ul>')
    return f'<span class="matchweek">7</span>{cards}{ballots}'


def test_probabili_parse_reads_teams_pids_and_ballots():
    data = prob_parse(_page())
    assert data is not None and data["matchweek"] == 7
    assert len(data["teams"]) == 20
    t0 = data["teams"]["Team0"]
    assert t0["formation"] == "3-5-2"
    assert [p["pid"] for p in t0["starters"]] == list(range(1000, 1011))
    assert [p["pid"] for p in t0["reserves"]] == list(range(1050, 1054))
    assert data["ballots"] == {1000: 40, 1001: 99}


def test_a_name_the_page_writes_with_an_entity_is_text():
    """fantacalcio.it writes an accent as an entity (seen 2026-12-07: "Cal&#xF2;",
    "N&#x27;Dri"): kept as written, the name was matched to nobody."""
    data = prob_parse(_page().replace("<span>S3</span>", "<span>Cal&#xF2;</span>", 1))
    assert data["teams"]["Team0"]["starters"][3]["nome"] == "Calò"


def test_probabili_schema_break_returns_none_not_empty():
    """2 cards is a broken page, not a quiet week — cache fallback, never {}."""
    assert prob_parse(_page(n_teams=2)) is None
    assert prob_parse("<html>maintenance</html>") is None


def test_p_play_override_sources_and_clamp():
    by_pid = status_by_pid(prob_parse(_page()))
    # ballot beats the bar (s0 has both: ballot 40, bar 35)
    assert p_play_override(1000, 0.5, by_pid) == (0.40, "ballottaggio")
    assert p_play_override(1001, 0.5, by_pid) == (BALLOT_CLAMP[1], "ballottaggio")
    # the page's own titolarita bar beats the flat constants, both ways
    assert p_play_override(1002, 0.5, by_pid) == (0.65, "titolarita")
    assert p_play_override(1050, 0.5, by_pid) == (0.60, "titolarita")
    # no bar on the row -> the flat fallback survives
    assert p_play_override(1003, 0.5, by_pid) == (P_STARTER, "probabili")
    assert p_play_override(1051, 0.5, by_pid) == (P_RESERVE, "probabili")
    assert p_play_override(424242, 0.37, by_pid) == (0.37, "model")


# ---- SosFanta second source (markup verbatim from the 2026-09-03 live
# specimen: h2+formation header pairs, two-ul grids per section, pct badge
# before the truncate name span, ballots as "A - B" with paired badges) ----

from scripts.fantacalcio.probabili import parse_sosfanta  # noqa: E402


def _sf_pl(pct, nome):
    return (f'<li><div><span class="badge"> {pct}% </span>'
            f'<span class="text-sm truncate">{nome}</span></div></li>')


def _sf_match(i):
    home, away = f"Casa{i}", f"Ospite{i}"
    xi_h = "".join(_sf_pl(95, f"H{i}n{j}") for j in range(11))
    xi_a = "".join(_sf_pl(95, f"A{i}n{j}") for j in range(11))
    ul = '<ul class="flex flex-col min-w-0">'
    body = (
        f'<h2 class="t truncate">{home}</h2>'
        f'<span class="s text-primary">3-5-2</span>'
        f'<time datetime="2026-09-0{4 + i % 3}T18:45:00.000Z"></time>'
        f'<h2 class="t truncate">{away}</h2>'
        f'<span class="s text-primary">4-2-3-1</span>'
        f"<h3>Titolari</h3>{ul}{xi_h}</ul>{ul}{xi_a}</ul>")
    if i == 0:
        body += (
            f"<h3>Ballottaggi</h3>{ul}"
            '<li><div><span> 60% </span><span aria-hidden="true">-</span>'
            '<span> 40% </span></div>'
            '<span class="x truncate"> H0n0 - Panchinaro </span></li>'
            f"</ul>{ul}</ul>"
            f"<h3>Panchina</h3>{ul}{_sf_pl(40, 'Panchinaro')}"
            f"{_sf_pl(5, 'Terzo')}</ul>{ul}</ul>"
            f"<h3>In dubbio</h3>{ul}"
            '<li><div><span class="x truncate">Forse</span></div>'
            '<span class="text-[#7b809a]">problema muscolare</span></li>'
            f"</ul>{ul}</ul>"
            f"<h3>Indisponibili</h3>{ul}"
            '<li><div><span class="x truncate">Rotto</span>'
            '<span title="Infortunato"><img></span></div>'
            '<span class="text-[#7b809a]">stagione finita</span></li>'
            '<li><div><span class="x truncate">Boh</span></div></li>'
            f"</ul>{ul}</ul>")
    return body


def _sf_page(n_matches=8):
    return "<html>" + "".join(_sf_match(i) for i in range(n_matches)) + "</html>"


def test_sosfanta_parse_teams_ballots_and_status():
    d = parse_sosfanta(_sf_page())
    assert d is not None and len(d["teams"]) == 16 and len(d["matches"]) == 8
    assert d["matches"][0] == {"home": "Casa0", "away": "Ospite0",
                               "kickoff": "2026-09-04T18:45:00.000Z"}
    t = d["teams"]["Casa0"]
    assert t["formation"] == "3-5-2"
    assert d["teams"]["Ospite0"]["formation"] == "4-2-3-1"
    # titolari pct wins over the same player's ballot entry (setdefault)
    assert t["players"]["H0n0"] == 95
    # ballot loser folded in from the pair; bench keeps its own badge
    assert t["players"]["Panchinaro"] == 40 and t["players"]["Terzo"] == 5
    assert t["doubt"] == [{"nome": "Forse", "status": "indisponibile",
                           "note": "problema muscolare"}]
    assert t["out"] == [
        {"nome": "Rotto", "status": "infortunato", "note": "stagione finita"},
        {"nome": "Boh", "status": "indisponibile", "note": ""}]
    # away side of match 0 has none of Casa0's sections bleeding in
    assert "Panchinaro" not in d["teams"]["Ospite0"]["players"]
    # the eleven is the names under "Titolari", in the page's order: ``players`` mixes them with the bench
    assert t["starters"] == [f"H0n{j}" for j in range(11)] and "Panchinaro" not in t["starters"]
    assert d["teams"]["Ospite0"]["starters"] == [f"A0n{j}" for j in range(11)]


def _rig_card(name, base_pid):
    takers = "".join(
        f'<li><a href="/serie-a/squadre/x/t{k}/{base_pid + k}" '
        f'class="player-name"><span>T{k}</span></a></li>' for k in range(3))
    return (f'<div class="card team-card"><span class="team-name">{name}'
            f'</span><header class="primary">Rigori</header>'
            f'<ol class="pill-list ranked">{takers}</ol></div>')


def test_rigoristi_parse_ranks_and_sentinel():
    from scripts.fantacalcio.probabili import parse_rigoristi, rigoristi_by_pid
    page = "".join(_rig_card(f"Team{i}", 2000 + 100 * i) for i in range(20))
    d = parse_rigoristi(page)
    assert d is not None and len(d["teams"]) == 20
    assert d["teams"]["Team0"] == [
        {"pid": 2000, "nome": "T0", "rank": 1},
        {"pid": 2001, "nome": "T1", "rank": 2},
        {"pid": 2002, "nome": "T2", "rank": 3}]
    assert rigoristi_by_pid(d)[2101] == 2
    # 2 cards is a broken page — cache fallback, never {}
    assert parse_rigoristi(_rig_card("A", 1) + _rig_card("B", 5)) is None
    assert parse_rigoristi("<html>maintenance</html>") is None


def test_rigorista_bump_flows_into_exp():
    """Rank-1 taker outranks an otherwise IDENTICAL teammate by exactly the
    declared premium; rank 3 gets the flag but no bump (refit handle only)."""
    from scripts.fantacalcio.xi_advisor import RIGORISTA_BONUS, _apply_rigoristi, advise
    def mk(pid, nome):
        return {"id": pid, "nome": nome, "R": "A", "team": "Genoa",
                "level": 6.5, "voto": 6.0, "sd": 1.0, "p_play": 1.0}
    rows = ([mk(1, "Taker"), mk(2, "Vice"), mk(3, "Terzo"), mk(4, "Nessuno")]
            + [mk(10 + i, f"D{i}") for i in range(8)])
    for i, r in enumerate(rows[4:]):
        r.update(R="P" if i == 0 else ("D" if i < 5 else "C"), level=6.0)
    _apply_rigoristi(rows, {1: 1, 2: 2, 3: 3})
    assert rows[0]["rig_bonus"] == RIGORISTA_BONUS[1]
    assert rows[1]["rig_bonus"] == RIGORISTA_BONUS[2]
    assert rows[2] == {**mk(3, "Terzo"), "rigorista": 3}   # flag, no bump
    assert "rig_bonus" not in rows[3]
    adv = advise(rows, {"Genoa": {"opp": "Como", "home": 1}},
                 {"Genoa": 1500.0, "Como": 1500.0}, {})
    by = {x["nome"]: x for x in adv["xi"] + adv["bench"]}
    assert round(by["Taker"]["exp"] - by["Nessuno"]["exp"], 2) == 0.20
    assert round(by["Vice"]["exp"] - by["Nessuno"]["exp"], 2) == 0.06


def test_sosfanta_schema_break_returns_none_not_empty():
    """A 2-match page is a broken page (or the 2015 fossil article) — cache
    fallback, never {}."""
    assert parse_sosfanta(_sf_page(n_matches=2)) is None
    assert parse_sosfanta("<html>maintenance</html>") is None


# ---- news surname matching ------------------------------------------------

from scripts.fantacalcio.news import _matcher, _surname  # noqa: E402


def test_surname_strips_initials_keeps_double_names():
    assert _surname("Adams A.") == "Adams"
    assert _surname("Martinez Jo.") == "Martinez"
    assert _surname("Pellegrino M.") == "Pellegrino"
    assert _surname("Tiago Gabriel") == "Tiago Gabriel"
    assert _surname("Vlasic") == "Vlasic"


def test_news_matcher_is_word_bounded_not_substring():
    roster = [{"nome": "Adams A."}, {"nome": "Rrahmani"}]
    mm = _matcher(roster)
    rx_adams = next(rx for p, rx in mm if p["nome"] == "Adams A.")
    rx_rrah = next(rx for p, rx in mm if p["nome"] == "Rrahmani")
    assert rx_adams.search("Tony Adams segna ancora")
    assert not rx_adams.search("il commissario Adamsberg indaga")
    assert rx_rrah.search("Rrahmani torna titolare")
    assert not rx_rrah.search("il Rahm della situazione")


# ---- prediction ledger -----------------------------------------------------
# The loop that will refit the p_play/exp heuristics: forecasts must be frozen
# EX-ANTE (post-kickoff writes refused), reconciled only after the grace window
# (a half-graded weekend must not poison the actuals), and an OUT call is a
# p_play=0 prediction that a surprise appearance must punish.

import pandas as pd  # noqa: E402

import scripts.fantacalcio.pred_ledger as pl  # noqa: E402

KICK = 1_800_000_000.0


def _adv(total=60.0):
    def p(i, nome, src, pp, exp):
        return {"id": i, "nome": nome, "R": "C", "team": "Roma", "opp": "Lecce",
                "home": 1, "p_play": pp, "p_play_src": src,
                "exp": exp, "exp_voto": 6.0}
    return {"round": 3, "first_kickoff": KICK, "module": "4-3-3", "total": total,
            "modifier": 1.0,
            "xi": [p(1, "Tito", "probabili", 0.88, 6.0)],
            "bench": [p(2, "Panca", "ballottaggio", 0.40, 6.2)],
            "tribuna": [p(4, "Trib", "model", 0.30, 6.1)],
            "unavailable": [{"id": 3, "nome": "Rotto", "R": "D", "team": "Roma",
                             "p_play": 0.5, "inj": "knee"}]}


def _patch(monkeypatch, tmp_path):
    monkeypatch.setattr(pl, "LEDGER", tmp_path / "pred_ledger.json")
    monkeypatch.setattr(pl, "VOTI_DIR", tmp_path)


def test_snapshot_overwrites_before_kickoff_and_freezes_after(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    assert pl.snapshot(_adv(60.0), now_ts=KICK - 1000) == "updated"
    assert pl.snapshot(_adv(61.5), now_ts=KICK - 500) == "updated"
    assert pl.snapshot(_adv(99.9), now_ts=KICK + 10) == "frozen"
    led = pl._load()
    e = led["rounds"]["3"]
    assert e["predicted_total"] == 61.5      # last PRE-kickoff snapshot won
    assert e["frozen_at"] is not None
    assert pl.snapshot(_adv(99.9), now_ts=KICK + 20) == "skipped-post-kickoff"
    assert pl._load()["rounds"]["3"]["predicted_total"] == 61.5


def test_round_never_snapshotted_stays_a_hole_not_a_backfill(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    assert pl.snapshot(_adv(), now_ts=KICK + 10) == "skipped-post-kickoff"
    assert pl._load()["rounds"] == {}


def _voti_parquet(tmp_path):
    pd.DataFrame({
        "pid": [1, 2, 3],                       # Trib (4) has no row at all
        "voto": [6.5, None, 6.0],
        "fantavoto": [9.5, None, 6.0],
        "played": [True, False, True],          # the OUT player played: worst miss
    }).to_parquet(pl._round_parquet(3), index=False)


def test_reconcile_scores_errors_and_the_out_miss(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    pl.snapshot(_adv(), now_ts=KICK - 1000)
    _voti_parquet(tmp_path)
    assert pl.reconcile(now_ts=KICK + 1 * 86400) == []          # grace window holds
    assert pl.reconcile(now_ts=KICK + 5 * 86400) == [3]
    e = pl._load()["rounds"]["3"]
    by = {p["nome"]: p for p in e["players"]}
    assert by["Tito"]["err_fv"] == pytest.approx(3.5)           # 9.5 - 6.0
    assert by["Tito"]["play_brier"] == pytest.approx((0.88 - 1) ** 2, abs=1e-4)
    assert by["Panca"]["play_brier"] == pytest.approx(0.40 ** 2, abs=1e-4)
    assert "err_fv" not in by["Panca"]                          # sv: no voto error
    assert by["Rotto"]["p_play"] == 0.0 and by["Rotto"]["play_brier"] == 1.0
    assert by["Trib"]["actual_played"] is False
    m = e["metrics"]
    assert m["n_played"] == 2 and m["n_scored"] == 1
    assert m["mae_fv"] == pytest.approx(3.5)
    assert pl.reconcile(now_ts=KICK + 6 * 86400) == []          # idempotent


def test_summary_calibration_by_source(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    pl.snapshot(_adv(), now_ts=KICK - 1000)
    _voti_parquet(tmp_path)
    pl.reconcile(now_ts=KICK + 5 * 86400)
    s = pl.summary()
    assert s["rounds"][0]["reconciled"] is True
    c = s["calibration"]
    assert c["probabili"] == {"n": 1, "predicted_rate": 0.88, "realized_rate": 1.0}
    assert c["ballottaggio"]["realized_rate"] == 0.0
    assert c["out"] == {"n": 1, "predicted_rate": 0.0, "realized_rate": 1.0}
    assert c["model"]["realized_rate"] == 0.0


# ---- rival matrix + risk tilt ----------------------------------------------
# Two competitions, opponents unknown in advance: the advisor prices every
# rival. The tilt must ONLY change selection (chase variance as underdog, buy
# stability as favourite) — reported totals stay the honest mean.

from scripts.fantacalcio.xi_advisor import SD_ROLE, _p_win, _rival_roster  # noqa: E402


def _sq_sd():
    """4 strikers, 3 slots, two locked stars: the LAST slot is Steady (higher
    exp, low sd) vs Volatile (lower exp, high ceiling) — the tilt's whole job."""
    squad = _sq([{"id": 40, "nome": "Volatile", "R": "A", "team": "Lecce",
                  "level": 6.7, "voto": 6.0}])
    for p in squad:
        p["p_play"] = 0.9
        p["sd"] = 1.0
    star, star2, steady, volatile = [p for p in squad if p["R"] == "A"]
    star["level"] = 7.5
    star2.update({"level": 7.4, "sd": 1.2})
    steady.update({"level": 6.9, "sd": 0.6, "nome": "Steady"})
    volatile["sd"] = 2.4
    return squad


def test_risk_tilt_changes_selection_not_the_reported_total():
    squad = _sq_sd()
    flat = advise(squad, FIX, ELO, {})
    up = advise(squad, FIX, ELO, {}, risk_lambda=0.5)
    down = advise(squad, FIX, ELO, {}, risk_lambda=-0.5)
    names = lambda a: {x["nome"] for x in a["xi"]}  # noqa: E731
    # precondition: on pure exp Steady (6.81) edges Volatile (6.80)
    assert "Steady" in names(flat) and "Volatile" not in names(flat)
    assert "Volatile" in names(up) and "Steady" not in names(up)
    assert "Steady" in names(down)
    # the tilted pick reports ITS OWN honest mean, not the tilted objective
    gk_pp = next(x["p_play"] for x in up["xi"] if x["R"] == "P")
    assert up["total"] == pytest.approx(
        sum(x["exp_slot"] for x in up["xi"]) + up["modifier"]
        + up["p_cs"] * gk_pp, abs=0.02)
    assert up["total"] < flat["total"]          # variance was bought, mean paid
    assert up["xi_sd"] > flat["xi_sd"]


def test_xi_sd_is_root_sum_of_variances():
    squad = _sq_sd()
    adv = advise(squad, FIX, ELO, {})
    want = sum(x.get("sd", 0.0) ** 2 for x in adv["xi"]) ** 0.5
    assert adv["xi_sd"] == pytest.approx(want, abs=0.01)


def test_p_win_symmetry_and_monotonicity():
    assert _p_win(60, 4, 60, 4) == pytest.approx(0.5)
    assert _p_win(65, 4, 60, 4) + _p_win(60, 4, 65, 4) == pytest.approx(1.0)
    assert _p_win(65, 4, 60, 4) > _p_win(62, 4, 60, 4)
    # more noise pulls the favourite toward a coin flip
    assert _p_win(65, 10, 60, 10) < _p_win(65, 3, 60, 3)


def test_rival_roster_uses_priors_and_skips_unknown_ids():
    by_id = {7: {"id": 7, "nome": "Rivale", "R": "A", "team": "Roma",
                 "season_points": 38.0, "mv_hat": 6.2, "proj_min": 3000}}
    hist = {"sd": {}, "live": {}, "rounds_elapsed": 0}
    entry = {"roster": [{"id": 7}, {"id": 999}], "unmatched": [{"nome": "Ghost"}]}
    rows = _rival_roster(entry, by_id, hist, {})
    assert len(rows) == 1
    r = rows[0]
    assert r["level"] == pytest.approx(7.0)          # 6.0 + 38/38
    assert r["sd"] == SD_ROLE["A"]                   # no history -> role prior
    assert 0.02 <= r["p_play"] <= 0.95


# ---- calendar import, congestion, press pulse ------------------------------

import scripts.fantacalcio.team_pulse as tp  # noqa: E402
from scripts.fantacalcio.import_rosters import parse_calendar_xlsx  # noqa: E402
import scripts.fantacalcio.xi_advisor as xa  # noqa: E402

CAL_TEAMS = {"Alpha FC", "Beta United", "Gamma Club", "Delta Town"}


def _cal_xlsx(tmp_path):
    """Synthetic Leghe layout: 2 rounds per row-block, gironi + Riposa + one
    PLAYED score — the parse must key on team names, never on cell position."""
    rows = [["Calendario Test Cup"] + [None] * 9,
            ["https://leghe.example"] + [None] * 9]
    for blk in range(4):
        l1, l2 = 2 * blk + 1, 2 * blk + 2
        rows.append([f"{l1}ª Giornata lega", f"{l1 + 2}ª Giornata serie a",
                     None, None, None,
                     f"{l2}ª Giornata lega", f"{l2 + 2}ª Giornata serie a",
                     None, None, None])
        score = "71.5" if blk == 0 else "0.0"      # a settled round has scores
        rows.append(["A", "Alpha FC", score, 1, "Beta United",
                     "A", "Gamma Club", "0.0", 0, "Delta Town"])
        rows.append(["A", "Gamma Club", "0.0", 0, "Delta Town",
                     "A", "Alpha FC", "0.0", 0, "Beta United"])
        rows.append(["A", "Riposa Alpha FC", None, None, None,
                     "A", "Riposa Beta United", None, None, None])
    import pandas as pd
    path = tmp_path / "cal.xlsx"
    pd.DataFrame(rows).to_excel(path, header=False, index=False)
    return path


def test_calendar_parser_reads_both_halves_and_survives_scores(tmp_path):
    comp, rounds = parse_calendar_xlsx(_cal_xlsx(tmp_path), CAL_TEAMS)
    assert comp == "Test Cup"
    assert [r["league_round"] for r in rounds] == list(range(1, 9))
    assert rounds[0]["sa_round"] == 3 and rounds[7]["sa_round"] == 10
    r1 = rounds[0]
    assert {(f["home"], f["away"]) for f in r1["fixtures"]} == \
        {("Alpha FC", "Beta United"), ("Gamma Club", "Delta Town")}
    assert r1["rests"] == [{"girone": "A", "team": "Alpha FC"}]
    assert all(f["girone"] == "A" for f in r1["fixtures"])


def test_rest_is_counted_from_the_last_match_before_the_kickoff_played_or_to_play():
    now = 1_800_000_000
    played = [
        {"ts": now - 9 * 86400, "competition": "Serie A", "played": True},
        {"ts": now - 3 * 86400, "competition": "Coppa Italia", "played": False},   # Wednesday's tie, asked on Monday
        {"ts": now + 86400, "competition": "Serie A", "played": False},     # after the fixture: not rest before it
    ]
    c = xa._rest_before(played, next_ts=now)
    assert c["last_comp"] == "Coppa Italia" and c["last_ts"] == now - 3 * 86400
    assert c["rest_d"] == pytest.approx(3.0) and c["congested"] is True
    assert xa._rest_before(played[:1], next_ts=now)["congested"] is False
    assert xa._rest_before([played[2]], next_ts=now) is None


def test_club_rest_is_read_from_the_calendars_on_file_and_asks_nobody(monkeypatch, caplog):
    """The rest context came from one Sofascore request per club. It is the
    match record's club calendars now; a calendar not listed lately says
    nothing (a cup match played since would not be in it)."""
    import scripts.data.build_espn_record as br
    from datetime import UTC, datetime, timedelta

    now = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    kickoff = (now + timedelta(days=1)).timestamp()
    fresh = (now - timedelta(hours=20)).isoformat()
    asked = []

    def calendars(season, root=None):
        asked.append(season)
        return {
            "Inter": {"listed": fresh, "matches": [
                {"ts": kickoff - 8 * 86400, "competition": "Serie A"},
                {"ts": kickoff - 3 * 86400, "competition": "UEFA Champions League"}]},
            "Milan": {"listed": fresh, "matches": [{"ts": kickoff - 7 * 86400, "competition": "Serie A"}]},
            "Roma": {"listed": (now - timedelta(hours=72)).isoformat(),
                     "matches": [{"ts": kickoff - 7 * 86400, "competition": "Serie A"}]},
            "Lazio": {"listed": None, "matches": [{"ts": kickoff - 7 * 86400, "competition": "Serie A"}]},
            "Como": {"listed": fresh, "matches": []},
        }

    monkeypatch.setattr(br, "club_matches", calendars)
    fixtures = {club: {"opp": "x", "home": 1, "ts": kickoff}
                for club in ("Inter", "Milan", "Roma", "Lazio", "Como", "Pisa")}
    fixtures["Genoa"] = {"opp": "x", "home": 0, "ts": None}

    with caplog.at_level("WARNING"):
        out = xa._club_congestion(fixtures, now=now)

    assert len(asked) == 1
    assert set(out) == {"Inter", "Milan"}       # no calendar, an old one, an undated one, no match yet: nothing said
    assert out["Inter"] == {"last_ts": kickoff - 3 * 86400, "last_comp": "UEFA Champions League",
                            "rest_d": 3.0, "congested": True}
    assert out["Milan"]["rest_d"] == 7.0 and out["Milan"]["congested"] is False
    assert "Lazio, Roma" in caplog.text and "48h" in caplog.text

    # a record that cannot be read costs the advice its context, not the advice
    def unreadable(season, root=None):
        raise OSError("archive gone")

    monkeypatch.setattr(br, "club_matches", unreadable)
    assert xa._club_congestion(fixtures, now=now) == {}
    # and the module that used to be asked is not imported by this path at all
    import inspect
    assert "sofascore" not in inspect.getsource(xa._club_congestion).replace("Sofascore for every", "")


def test_lexicon_signs():
    assert tp.lex_score("Vittoria e doppietta, che show") > 0
    assert tp.lex_score("Crisi nera e infortunio muscolare") < 0
    assert tp.lex_score("conferenza stampa ordinaria") == 0


def test_pulse_updates_learns_and_decays(monkeypatch, tmp_path):
    monkeypatch.setattr(tp, "STATE", tmp_path / "pulse.json")
    # Freeze the results source: the real fixtures file labels (Torino, 3) the
    # day round 3 is played, and the pending item vanishes before it is asserted.
    monkeypatch.setattr(tp, "_results_by_round", lambda: {})
    item = {"link": "l1", "source": "T", "title": "Toro, vittoria e show",
            "desc": ""}
    st = tp.update([item], next_round=3)
    assert st["teams"]["Torino"]["pulse"] > 0          # "Toro" alias matched
    assert st["pending"] and st["pending"][0]["sa_round"] == 3
    p0 = st["teams"]["Torino"]["pulse"]

    # same link again: dedup, nothing moves
    assert tp.update([item], next_round=3)["teams"]["Torino"]["n_items"] == 1

    # the round settles as a WIN -> the words train the NB layer
    monkeypatch.setattr(tp, "_results_by_round", lambda: {("Torino", 3): 1})
    st = tp.update([], next_round=4)
    assert st["nb"]["n_pos"] == 1 and not st["pending"]
    assert st["nb"]["pos"].get("vittoria") == 1

    # a week of silence halves the pulse (half-life decay)
    from datetime import UTC, datetime, timedelta
    week_ago = (datetime.now(UTC) - timedelta(days=7)).isoformat()
    raw = __import__("json").loads((tmp_path / "pulse.json").read_text())
    raw["teams"]["Torino"]["updated_at"] = week_ago
    (tmp_path / "pulse.json").write_text(__import__("json").dumps(raw))
    st = tp.update([], next_round=4)
    assert st["teams"]["Torino"]["pulse"] == pytest.approx(p0 / 2, rel=0.05)


# ---- discipline, push phases, final-check diff -----------------------------

from scripts.fantacalcio.tracker import _advice_diff, _discipline_from_frames, _push_phase  # noqa: E402


def _cards_df(rows):
    import pandas as pd
    return pd.DataFrame(rows, columns=["pid", "cards", "played"])


def test_discipline_counts_diffida_and_bans():
    frames = [
        (1, _cards_df([(7, -0.5, True), (8, 0.0, True)])),
        (2, _cards_df([(7, -0.5, True), (9, -1.0, True)])),
        (3, _cards_df([(7, -0.5, True), (10, -0.5, True)])),
    ]
    d = _discipline_from_frames(frames)
    assert d[7]["yellows"] == 3 and not d[7]["diffidato"] and not d[7]["banned_next"]
    assert d[10] == {"yellows": 1, "diffidato": False, "banned_next": False,
                     "why": None}
    # red in a NON-latest round is already served: NO forward state at all
    assert 9 not in d


def test_fifth_yellow_in_latest_round_bans_next():
    frames = [(r, _cards_df([(7, -0.5, True)])) for r in range(1, 6)]
    d = _discipline_from_frames(frames)
    assert d[7]["yellows"] == 5 and d[7]["banned_next"]
    assert "5°" in d[7]["why"]
    # once round 6 is played clean, the flag self-clears
    frames.append((6, _cards_df([(7, 0.0, True)])))
    assert not _discipline_from_frames(frames)[7]["banned_next"]
    # 4 yellows = diffidato, no ban
    d4 = _discipline_from_frames(frames[:4])
    assert d4[7]["diffidato"] and not d4[7]["banned_next"]


def test_the_ban_ladder_is_the_rulebooks_not_every_fifth_caution():
    """5, 10, 14, 17, 19, then every caution (the line-up predictor's ladder,
    measured on the match record). "Every fifth" announced no ban after a 14th
    caution, announced one after a 15th that carries none, and did not flag a
    man on 13 as one caution from a ban."""
    def after(n):
        return _discipline_from_frames([(r, _cards_df([(7, -0.5, True)])) for r in range(1, n + 1)])[7]

    assert [n for n in range(1, 23) if after(n)["banned_next"]] == [5, 10, 14, 17, 19, 20, 21, 22]
    assert [n for n in range(1, 23) if after(n)["diffidato"]] == [4, 9, 13, 16, 18, 19, 20, 21, 22]
    assert "14°" in after(14)["why"] and after(15)["why"] is None


def test_red_in_latest_round_bans_even_first_appearance():
    d = _discipline_from_frames([(1, _cards_df([(9, -1.0, True)]))])
    assert d[9]["banned_next"] and "espulsione" in d[9]["why"]
    # sv rows (played=False) never count
    d2 = _discipline_from_frames([(1, _cards_df([(9, -1.0, False)]))])
    assert 9 not in d2


def test_push_phase_state_machine():
    kick = 1_800_000_000.0
    h = 3600
    # no state yet: first push only inside 48h
    assert _push_phase({}, 3, kick, kick - 72 * h) is None
    assert _push_phase({}, 3, kick, kick - 40 * h) == "first"
    st = {"round": 3, "final_checked": False}
    # same round, still far out -> silent
    assert _push_phase(st, 3, kick, kick - 20 * h) is None
    # inside the final window -> final, once
    assert _push_phase(st, 3, kick, kick - 3 * h) == "final"
    assert _push_phase({"round": 3, "final_checked": True}, 3, kick,
                       kick - 2 * h) is None
    # after kickoff or missing round: nothing
    assert _push_phase(st, 3, kick, kick + 60) is None
    assert _push_phase(st, None, kick, kick - 3 * h) is None
    # a NEW round resets the machine
    assert _push_phase(st, 4, kick + 7 * 86400, kick + 6 * 86400) == "first"


def test_advice_diff_reports_only_actionable_changes():
    prev = {"module": "3-4-3", "xi": ["A", "B"], "bench": ["C", "D"]}
    assert _advice_diff(prev, {"module": "3-4-3", "xi": ["A", "B"],
                               "bench": ["C", "D"]}) is None
    d = _advice_diff(prev, {"module": "4-3-3", "xi": ["A", "E"],
                            "bench": ["C", "D"]})
    assert "3-4-3 → 4-3-3" in d and "Dentro: E" in d and "Fuori: B" in d
    d2 = _advice_diff(prev, {"module": "3-4-3", "xi": ["A", "B"],
                             "bench": ["D", "C"]})
    assert "Panchina riordinata" in d2


# ---------------------------------------------------------------------------
# mercato sync: live-listone parse, board reconciliation, departed guards
# ---------------------------------------------------------------------------
from scripts.fantacalcio.import_rosters import _apply_live, parse_quotazioni  # noqa: E402


def _qrow(nome, role, team_slug, pid):
    return (f'<tr class="player-row" data-index="0" '
            f'data-filter-keywords="{nome}" data-filter-team-id="1" '
            f'data-filter-playeds="0" data-filter-role-classic="{role}">'
            f'<a href="https://www.fantacalcio.it/serie-a/squadre/'
            f'{team_slug}/x/{pid}">x</a></tr>')


def test_parse_quotazioni_extracts_and_unescapes_or_refuses():
    clubs = ["roma", "milan", "inter", "juventus", "napoli", "lazio",
             "atalanta", "bologna", "fiorentina", "torino", "genoa", "como",
             "cagliari", "lecce", "udinese", "sassuolo", "parma", "monza",
             "frosinone", "venezia"]
    rows = [_qrow("Svilar", "p", "roma", 5841),
            _qrow("Kessi&#xE8;", "c", "atalanta", 1850)]
    pid = 10000
    for i in range(420):
        rows.append(_qrow(f"Player{i}", "d", clubs[i % 20], pid + i))
    live = parse_quotazioni("".join(rows))
    assert live is not None and len(live) == 422
    assert live[1850] == {"nome": "Kessiè", "R": "C", "team": "Atalanta"}
    assert live[5841]["team"] == "Roma"
    # a page with too few rows is a schema break, not a small week
    assert parse_quotazioni("".join(rows[:50])) is None


def test_apply_live_never_touches_departures_and_adopts_placeholders():
    board = {"players": [
        # genuinely departed, still listed on the quotazioni page (measured):
        {"id": 5876, "nome": "Di Gregorio", "R": "P", "team": "Juventus",
         "status": "DEPARTED", "note": "→ Bournemouth 2026-08-25"},
        # intra-SA move the snapshot missed:
        {"id": 111, "nome": "Mover", "R": "C", "team": "Torino",
         "status": "TEAM_MISMATCH", "note": ""},
        # auction-time placeholder pid — exists in no other artifact:
        {"id": 99004, "nome": "Theate", "R": "D", "team": "Bologna",
         "status": "OK", "note": "", "fvm": 30.0, "proj_min": 1772.0},
    ]}
    live = {5876: {"nome": "Di Gregorio", "R": "P", "team": "Juventus"},
            111: {"nome": "Mover", "R": "C", "team": "Lecce"},
            5675: {"nome": "Theate", "R": "D", "team": "Bologna"},
            222: {"nome": "Nuovo", "R": "A", "team": "Monza"}}
    changes = _apply_live(board, live)
    by_id = {p["id"]: p for p in board["players"]}
    # the departure survives with its note intact — presence on the page
    # proves nothing (the page keeps rows of players who left)
    assert by_id[5876]["status"] == "DEPARTED"
    assert "Bournemouth" in by_id[5876]["note"]
    # the move lands, the listone club is preserved, status verified
    assert by_id[111]["team"] == "Lecce"
    assert by_id[111]["team_listone"] == "Torino"
    assert by_id[111]["status"] == "OK"
    # the placeholder row was corrected IN PLACE (auction priors kept),
    # not duplicated by a bare arrival row
    assert 99004 not in by_id and by_id[5675]["proj_min"] == 1772.0
    assert sum(p["nome"] == "Theate" for p in board["players"]) == 1
    # the true newcomer is appended
    assert by_id[222]["nome"] == "Nuovo"
    kinds = {c.split()[0] for c in changes}
    assert kinds == {"VERIFIED", "MOVED", "PID-FIX", "ARRIVED"}


def test_departed_rostered_player_cannot_be_fielded():
    by_id = {9: {"id": 9, "nome": "Gone", "R": "A", "team": "Milan",
                 "status": "DEPARTED", "season_points": 38.0}}
    hist = {"sd": {}, "live": {}, "rounds_elapsed": 2}
    rows = _rival_roster({"roster": [{"id": 9}]}, by_id, hist, {})
    assert rows[0]["departed"] is True
    assert rows[0]["p_play"] == 0.02 and rows[0]["p_play_src"] == "departed"


# ---------------------------------------------------------------------------
# standings, risk alerts, round digest, trade scanner
# ---------------------------------------------------------------------------
from scripts.fantacalcio.news import classify_risk  # noqa: E402
from scripts.fantacalcio.tracker import _new_risk_alerts, _round_digest, _standings_from_schedule  # noqa: E402
from scripts.fantacalcio.trades import evaluate_offer, scan_windows, starter_lines, team_strength  # noqa: E402


def test_standings_count_only_real_scores_and_split_gironi():
    sch = {"competitions": {"CDN": {"format": "gironi", "rounds": [
        {"league_round": 1, "sa_round": 3, "rests": [], "fixtures": [
            {"girone": "A", "home": "X", "away": "Y", "score": "2-1",
             "fp_home": 74.5, "fp_away": 68.0},
            {"girone": "B", "home": "Z", "away": "W", "score": "0-0",
             "fp_home": 60.0, "fp_away": 61.5},
            # unplayed shapes must be invisible, whatever the cells hold
            {"girone": "A", "home": "P", "away": "Q", "score": None,
             "fp_home": 0.0, "fp_away": 0.0},
            {"girone": "B", "home": "R", "away": "S", "score": "-",
             "fp_home": 0.0, "fp_away": 0.0},
        ]}]}}}
    st = _standings_from_schedule(sch)["CDN"]
    assert st["rounds_played"] == 1
    a = {r["team"]: r for r in st["tables"]["A"]}
    assert a["X"]["pts"] == 3 and a["X"]["gf"] == 2 and a["X"]["fp"] == 74.5
    assert a["Y"]["pts"] == 0 and "P" not in a
    b = {r["team"]: r for r in st["tables"]["B"]}
    assert b["Z"]["pts"] == 1 and b["W"]["pts"] == 1
    # no giocata at all -> empty, never wrong
    for f in sch["competitions"]["CDN"]["rounds"][0]["fixtures"]:
        f["score"] = "-"
    st2 = _standings_from_schedule(sch)["CDN"]
    assert st2["rounds_played"] == 0 and st2["tables"] == {}


def test_risk_classifier_and_weekly_latch():
    from scripts.fantacalcio.news import risk_hits
    inj = {"title": "Vlasic si ferma: lesione al flessore", "desc": "",
           "players": ["Vlasic"]}
    calm = {"title": "Vlasic decisivo, che assist nel derby", "desc": "",
            "players": ["Vlasic"]}
    # risky story about SOMEONE ELSE that name-drops my player in the body
    # (the David-to-Atletico / coach-Simeone false positive): no alert
    other = {"title": "David all'Atletico: è ufficiale la cessione",
             "desc": "presentato da Simeone in conferenza",
             "players": ["Simeone"]}
    assert classify_risk(inj) == "infortunio"
    assert classify_risk(calm) is None
    assert risk_hits(inj) == [("Vlasic", "infortunio")]
    assert risk_hits(other) == []
    state: dict = {}
    l1 = _new_risk_alerts([inj, calm, other], state,
                          "2026-09-02T10:00:00+00:00", risk_hits)
    assert len(l1) == 1 and "Vlasic" in l1[0]
    # same signature two days later: silent
    l2 = _new_risk_alerts([inj], state, "2026-09-04T10:00:00+00:00",
                          risk_hits)
    assert l2 == []
    # after the re-alert window: fires again
    l3 = _new_risk_alerts([inj], state, "2026-09-10T10:00:01+00:00",
                          risk_hits)
    assert len(l3) == 1


def test_round_digest_fires_once_per_settled_round(monkeypatch, tmp_path):
    import json

    import scripts.fantacalcio.tracker as trk
    tf = tmp_path / "tracker.json"
    tf.write_text(json.dumps({"rounds_played": 2, "rounds": [
        {"round": 1, "settable": {"total": 60.0, "module": "4-3-3", "xi": []},
         "hindsight": {"total": 62.0, "module": "4-3-3", "xi": []}},
        {"round": 2,
         "settable": {"total": 67.0, "module": "3-4-3",
                      "xi": [{"nome": "A", "fantavoto": 7.0}]},
         "hindsight": {"total": 74.5, "module": "3-4-3",
                       "xi": [{"nome": "A", "fantavoto": 7.0},
                              {"nome": "Douvikas", "fantavoto": 10.0}]}},
    ]}))
    monkeypatch.setattr(trk, "OUT", tf)
    state: dict = {}
    d = _round_digest(state)
    assert d and "giornata 2" in d["title"]
    assert "Panchina costata: +7.5" in d["text"]
    assert "Douvikas" in d["text"]
    assert state["digest_round"] == 2
    assert _round_digest(state) is None       # latched


def _trow(nome, R, level, p_play=0.9, pid=None):
    # blake2b, NOT hash(): str hashing is randomised per process, so
    # `hash(nome) % 10000` handed two of these 28 names the same id on ~5% of
    # runs (PYTHONHASHSEED=23 reproduces it). evaluate_offer removes by id, so
    # a collision dropped a second player with the one under test and the
    # verdict came back ROSA ILLEGALE. Stable digest, 2**32 space: same name
    # still means the same id, and the id is the same in every process.
    digest = int.from_bytes(hashlib.blake2b(nome.encode(), digest_size=4).digest(), "big")
    return {"id": pid or digest, "nome": nome, "R": R,
            "level": level, "p_play": p_play}


def test_team_strength_picks_best_legal_module():
    rows = ([_trow("Gk", "P", 6.0)]
            + [_trow(f"D{i}", "D", 6.0) for i in range(3)]
            + [_trow(f"C{i}", "C", 6.0) for i in range(4)]
            + [_trow(f"A{i}", "A", 7.0) for i in range(3)])
    tot, mod = team_strength(rows)
    assert mod == "3-4-3"                    # the only feasible module
    lines = starter_lines(rows, (3, 4, 3))
    assert lines["A"] == 0.9 * 7.0 and lines["P"] == 0.9 * 6.0


def test_scan_windows_requires_mutual_gain():
    me = ([_trow("MyGk", "P", 6.2)]
          + [_trow(f"MyD{i}", "D", 6.4) for i in range(4)]
          + [_trow("SurplusD", "D", 6.3)]          # would start for the rival
          + [_trow(f"MyC{i}", "C", 5.8) for i in range(4)]
          + [_trow(f"MyA{i}", "A", 6.5) for i in range(3)])
    rival = ([_trow("RGk", "P", 6.0)]
             + [_trow(f"RD{i}", "D", 5.6) for i in range(4)]   # D poverty
             + [_trow(f"RC{i}", "C", 6.6) for i in range(4)]
             + [_trow("SurplusC", "C", 6.5)]       # upgrades my C line
             + [_trow(f"RA{i}", "A", 6.2) for i in range(3)])
    ws = scan_windows({"Me": me, "Riv": rival}, "Me")
    dc = [w for w in ws if w["give_R"] == "D" and w["get_R"] == "C"]
    assert dc, f"expected a D->C window vs Riv, got {ws}"
    assert all(w["my_gain"] >= 0.05 and w["their_gain"] >= 0.02 for w in ws)
    # one best window per (rival, role pair), never a spam of equal swaps
    assert len(dc) == 1
    # a rival with no poverty offers no window
    strong = ([_trow("SGk", "P", 7.0)]
              + [_trow(f"SD{i}", "D", 7.0) for i in range(5)]
              + [_trow(f"SC{i}", "C", 7.0) for i in range(5)]
              + [_trow(f"SA{i}", "A", 7.5) for i in range(3)])
    assert scan_windows({"Me": me, "Str": strong}, "Me") == []


def test_evaluate_offer_verdicts_and_shape_guard():
    me = ([_trow(f"P{i}", "P", 6.0) for i in range(3)]
          + [_trow(f"D{i}", "D", 6.0) for i in range(8)]
          + [_trow(f"C{i}", "C", 6.0) for i in range(8)]
          + [_trow(f"A{i}", "A", 6.0) for i in range(6)])
    up = evaluate_offer([me[3]], [_trow("Star", "D", 7.5)], me)
    assert up["verdict"] == "ACCETTA" and up["delta"] > 0
    down = evaluate_offer([me[-1]], [_trow("Scrub", "A", 4.0)], me)
    assert down["verdict"] in ("RIFIUTA", "TRATTA")
    cross = evaluate_offer([me[3]], [_trow("Wrong", "A", 7.0)], me)
    assert cross["verdict"] == "ROSA ILLEGALE" and not cross["shape_ok"]


def test_board_priors_prefer_model_then_real_history_then_floor():
    from scripts.fantacalcio.xi_advisor import _board_priors
    model = {"R": "A", "season_points": 19.0, "mv_hat": 6.4,
             "proj_min": 38.0 * 60 * 0.8}
    lvl, voto, pp = _board_priors(model, {"n": 30, "fv": 7.5, "voto": 7.0})
    assert lvl == 6.5 and voto == 6.4          # the model wins when it scored him
    # no model projection, REAL 30-game 6.33 season on disk (the David case):
    lvl2, voto2, pp2 = _board_priors({"R": "A"}, {"n": 30, "fv": 6.33,
                                                  "voto": 6.1})
    assert 6.2 < lvl2 < 6.33 and 6.0 < voto2 < 6.1
    assert pp2 == 30 / 38
    # nothing known at all: the honest floor, not a fake confidence
    lvl3, voto3, pp3 = _board_priors({"R": "A"}, None)
    assert (lvl3, voto3, pp3) == (6.0, 6.0, 0.02)


def test_wiki_departure_pass_marks_gone_spares_moves_and_collisions():
    from scripts.fantacalcio.import_rosters import _mark_departures
    board = {"players": [
        # deadline-day departure of a post-listone arrival (Jonathan David):
        {"id": 5544, "nome": "David", "R": "A", "team": "Juventus",
         "status": "OK", "note": "post-listone arrival"},
        # intra-SA move: never a departure
        {"id": 1, "nome": "Frattesi", "R": "C", "team": "Inter",
         "status": "OK", "note": ""},
        # surname near-miss must not fire (Ankeye is not David)
        {"id": 2, "nome": "Ankeye", "R": "A", "team": "Genoa",
         "status": "OK", "note": ""},
        # already departed: untouched
        {"id": 3, "nome": "Leao", "R": "A", "team": "Milan",
         "status": "DEPARTED", "note": "→ Galatasaray 2026-08-30"},
    ]}
    live = {10: {"nome": "X", "R": "D", "team": "Inter"},
            11: {"nome": "Y", "R": "D", "team": "Lazio"}}
    wiki = [
        {"player_name": "Jonathan David", "from_club": "Juventus",
         "to_club": "Atlético Madrid", "transfer_date": "2026-09-01"},
        {"player_name": "Davide Frattesi", "from_club": "Inter",
         "to_club": "Lazio", "transfer_date": "2026-08-14"},
        {"player_name": "David Ankeye", "from_club": "Genoa",
         "to_club": "Krasava ENY", "transfer_date": "2026-01-26"},
    ]
    ch = _mark_departures(board, live, wiki, listed_pids={2})
    by = {p["nome"]: p for p in board["players"]}
    assert by["David"]["status"] == "DEPARTED"
    assert "Atlético Madrid" in by["David"]["note"]
    assert by["Frattesi"]["status"] == "OK"
    # Ankeye left per wiki, BUT his pid is on the probabili page — the
    # pid-exact fresh source beats the name-matched wiki row
    assert by["Ankeye"]["status"] == "OK"
    assert "Galatasaray" in by["Leao"]["note"]        # untouched
    assert len(ch) == 1
    # a row wrongly wiki-marked earlier is restored once he shows up listed
    board["players"][0].update(status="DEPARTED",
                               note="→ Atlético Madrid [wiki 2026-09-02]")
    ch2 = _mark_departures(board, live, wiki, listed_pids={5544})
    assert by["David"]["status"] == "OK" and ch2 and "RESTORED" in ch2[0]


def test_advise_module_restriction_and_fielded_ledger(tmp_path):
    from scripts.fantacalcio.xi_advisor import _observed_modules, advise, record_fielded
    roster = ([{"id": 1, "nome": "Gk", "R": "P", "team": "X", "level": 6.0,
                "voto": 6.0}]
              + [{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "X",
                  "level": 6.0, "voto": 6.0} for i in range(5)]
              + [{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "X",
                  "level": 6.0, "voto": 6.0} for i in range(5)]
              + [{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "X",
                  "level": 7.0, "voto": 6.5} for i in range(3)])
    fx = {"X": {"opp": "Y", "home": 1}}
    free = advise(roster, fx, {}, {})
    # 3 strikers up front, and nd>=4 keeps the defense modifier
    assert free["module"] == "4-3-3"
    forced = advise(roster, fx, {}, {}, modules=[(5, 4, 1)])
    assert forced["module"] == "5-4-1"      # observed repertoire wins
    led = tmp_path / "rm.json"
    record_fielded("Munnezz FC", "4-4-2", 3, path=led)
    record_fielded("Munnezz FC", "3-5-2", 4, path=led)
    record_fielded("Munnezz FC", "4-4-2", 5, path=led)
    assert _observed_modules("Munnezz FC", path=led) == [(4, 4, 2), (3, 5, 2)]
    assert _observed_modules("Sconosciuti", path=led) == []


def test_vs_block_collapses_comps_and_diff_guard():
    from scripts.fantacalcio.tracker import _advice_diff, _vs_block
    riv = {
        "me": {"team": "Whisky Palermo", "module": "3-4-3"},
        "next_opponents": [
            {"competition": "Coppa Del Nonno", "opponent": "Munnezz FC"},
            {"competition": "Hunger Games", "opponent": "Munnezz FC"},
        ],
        "rivals": [{"team": "Munnezz FC", "module": "4-4-2",
                    "module_src": "osservato", "total": 63.0, "p_win": 0.46,
                    "alt": {"module": "3-5-2", "p_win": 0.49,
                            "in": ["Schmid"], "out": ["Simeone"]}}],
    }
    txt, tg, sig = _vs_block(riv)
    # same opponent, same recommendation in both comps -> ONE collapsed line
    assert txt.count("Munnezz FC") == 1 and "Coppa Del Nonno + Hunger" in txt
    assert "visto" in txt and "gioca 3-5-2" in txt and "Schmid" in txt
    assert sig["Coppa Del Nonno"] == sig["Hunger Games"]
    assert sig["Coppa Del Nonno"]["module"] == "3-5-2"
    # no alt -> base is the recommendation
    riv["rivals"][0]["alt"] = None
    txt2, _, sig2 = _vs_block(riv)
    assert "già la migliore" in txt2
    assert sig2["Hunger Games"]["module"] == "3-4-3"
    # riposo / unknown rival rows are skipped, empty payload is silent
    assert _vs_block(None) == (None, None, {})
    riv["next_opponents"] = [{"competition": "CDN", "opponent": None}]
    assert _vs_block(riv) == (None, None, {})
    # latch guard: state written BEFORE the vs field existed must not fire
    base_adv = {"module": "3-4-3", "xi": ["A"], "bench": ["B"]}
    assert _advice_diff(base_adv, {**base_adv, "vs": sig}) is None
    # but a genuine recommendation flip fires with the opponent named
    d = _advice_diff({**base_adv, "vs": sig2}, {**base_adv, "vs": sig})
    assert d and "Contro Munnezz FC" in d and "3-5-2" in d and "Schmid" in d


_INDISP_HTML = """
<span class="team-name">Lecce</span>
<div class="col"><header><a aria-label="Infortunati">Infortunati</a></header>
<ul><li><strong class="item-name">Geubbels</strong>
<div class="item-description"><p>KO, lo terr&agrave; fuori luned&igrave;.
Tempi di recupero da valutare.</p></div></li></ul></div>
<div class="col"><header><strong class="label">Squalificati</strong></header>
<ul><li><strong class="item-name">Rossi</strong>
<div class="item-description"><p>un turno dal giudice sportivo</p></div></li>
</ul></div>
<div class="col"><header><strong class="label">Diffidati</strong></header>
<ul><li><strong class="item-name">Bianchi</strong>
<div class="item-description"><p>a rischio</p></div></li></ul></div>
<span class="team-name">Roma</span>
<div class="col"><header><a aria-label="Infortunati">Infortunati</a></header>
<ul><li><strong class="item-name">Kon&#xE8; I.</strong>
<div class="item-description"><p>da valutare quotidianamente</p></div></li>
</ul></div>
""" + "".join(f'<span class="team-name">T{i}</span>' for i in range(14)) \
    + '<span class="team-name">Inter</span>'


def test_parse_indisponibili_categories_doubt_and_sentinel():
    from scripts.fantacalcio.probabili import parse_indisponibili
    d = parse_indisponibili(_INDISP_HTML)
    lecce = {i["nome"]: i for i in d["teams"]["Lecce"]}
    # "terra' fuori" is a hard out even with "da valutare" in the tail
    assert lecce["Geubbels"]["status"] == "infortunato"
    assert lecce["Rossi"]["status"] == "squalificato"
    assert "Bianchi" not in lecce          # diffidati column skipped
    roma = {i["nome"]: i for i in d["teams"]["Roma"]}
    assert roma["Konè I."]["status"] == "infortunato_dubbio"  # unescaped
    # sentinel: a page without enough club blocks is a schema break
    assert parse_indisponibili('<span class="team-name">Inter</span>') is None


def test_apply_availability_hierarchy_and_fold():
    from scripts.fantacalcio.xi_advisor import _apply_availability
    avail = {"teams": {
        "Lecce": [{"nome": "Geubbels", "status": "infortunato", "note": "ko"},
                  {"nome": "Rossi", "status": "squalificato", "note": "1t"}],
        "Roma": [{"nome": "Konè I.", "status": "infortunato_dubbio",
                  "note": "50-50"},
                 {"nome": "Esposito", "status": "infortunato", "note": "x"}],
        "Napoli": [{"nome": "Anguissa", "status": "infortunato",
                    "note": "ko"}],
        "Inter": [{"nome": "Esposito Pio", "status": "infortunato",
                   "note": "ko"}],
        "Milan": [{"nome": "Bilbao", "status": "infortunato", "note": "ko"}],
    }}
    rows = [
        # probabili wins outright, injury rides along as the conflict flag
        {"nome": "Geubbels", "team": "Lecce", "p_play": 0.88,
         "p_play_src": "probabili"},
        {"nome": "Rossi", "team": "Lecce", "p_play": 0.7,
         "p_play_src": "model"},
        # accent fold: listone Koné vs page Konè
        {"nome": "Koné I.", "team": "Roma", "p_play": 0.8,
         "p_play_src": "model"},
        # two same-surname teammates (initials stripped by the surname
        # key) vs a bare page 'Esposito' -> ambiguous -> fail open
        {"nome": "Esposito F.", "team": "Roma", "p_play": 0.9,
         "p_play_src": "model"},
        {"nome": "Esposito M.", "team": "Roma", "p_play": 0.9,
         "p_play_src": "model"},
        # nothing structured -> news tier caps, never zeroes
        {"nome": "Verdi", "team": "Milan", "p_play": 0.9,
         "p_play_src": "model"},
        {"nome": "Gialli", "team": "Milan", "p_play": 0.3,
         "p_play_src": "model"},
        {"nome": "Neri", "team": "Milan", "p_play": 0.9,
         "p_play_src": "model", "departed": True},
        # page 'Anguissa' must reach listone 'Zambo Anguissa' (last token)
        {"nome": "Zambo Anguissa", "team": "Napoli", "p_play": 0.9,
         "p_play_src": "model"},
        # exact page name picks the right one of two same-surname teammates
        {"nome": "Esposito Pio", "team": "Inter", "p_play": 0.9,
         "p_play_src": "model"},
        {"nome": "Esposito Seb.", "team": "Inter", "p_play": 0.9,
         "p_play_src": "model"},
        # a departed same-surname ghost must not block his teammate's match
        {"nome": "Bilbao B.", "team": "Milan", "p_play": 0.9,
         "p_play_src": "model"},
        {"nome": "Bilbao Z.", "team": "Milan", "p_play": 0.9,
         "p_play_src": "model", "departed": True},
        # listed player with breaking news keeps p but gets the flag
        {"nome": "Blu", "team": "Milan", "p_play": 0.88,
         "p_play_src": "probabili"},
    ]
    _apply_availability(rows, avail,
                        news_caps={"Verdi": "infortunio", "Gialli": "infortunio",
                                   "Neri": "infortunio", "Blu": "infortunio"})
    by = {r["nome"]: r for r in rows}
    assert by["Geubbels"]["p_play"] == 0.88 \
        and by["Geubbels"]["p_play_src"] == "probabili" \
        and "infortunato" in by["Geubbels"]["avail_note"]
    assert by["Rossi"]["p_play"] == 0.02 \
        and by["Rossi"]["p_play_src"] == "squalificato_sito"
    assert by["Koné I."]["p_play"] == 0.35 \
        and by["Koné I."]["p_play_src"] == "infortunio_dubbio"
    assert by["Esposito F."]["p_play_src"] == "model"       # fail open
    assert by["Esposito M."]["p_play_src"] == "model"
    assert by["Verdi"]["p_play"] == 0.6 \
        and by["Verdi"]["p_play_src"] == "news_risk"
    assert by["Gialli"]["p_play"] == 0.3                     # cap, no raise
    assert by["Neri"]["p_play"] == 0.9                       # departed skip
    assert by["Zambo Anguissa"]["p_play_src"] == "infortunio_sito"
    assert by["Esposito Pio"]["p_play_src"] == "infortunio_sito"
    assert by["Esposito Seb."]["p_play_src"] == "model"      # untouched
    assert by["Bilbao B."]["p_play_src"] == "infortunio_sito"
    assert by["Blu"]["p_play"] == 0.88 \
        and by["Blu"]["p_play_src"] == "probabili" \
        and by["Blu"]["avail_note"] == "news: infortunio"


def test_apply_sosfanta_combines_sources_per_label():
    from scripts.fantacalcio.xi_advisor import _apply_sosfanta
    sf = {"teams": {"Genoa": {"players": {
        "Tito": 90, "Ballo": 70, "Modello": 55, "Flat": 25, "Certo": 99}}}}
    rows = [
        {"nome": "Tito", "team": "Genoa", "p_play": 0.8,
         "p_play_src": "titolarita"},
        {"nome": "Ballo", "team": "Genoa", "p_play": 0.5,
         "p_play_src": "ballottaggio"},
        {"nome": "Modello", "team": "Genoa", "p_play": 0.4,
         "p_play_src": "model"},
        {"nome": "Flat", "team": "Genoa", "p_play": 0.88,
         "p_play_src": "probabili"},
        {"nome": "Certo", "team": "Genoa", "p_play": 0.4,
         "p_play_src": "model"},
        {"nome": "Assente", "team": "Genoa", "p_play": 0.4,
         "p_play_src": "model"},
        {"nome": "Altro", "team": "Como", "p_play": 0.4,
         "p_play_src": "model"},
    ]
    _apply_sosfanta(rows, sf)
    by = {r["nome"]: r for r in rows}
    assert by["Tito"]["p_play"] == 0.85 \
        and by["Tito"]["p_play_src"] == "titolarita2"
    assert by["Ballo"]["p_play"] == 0.6 \
        and by["Ballo"]["p_play_src"] == "ballottaggio2"
    assert by["Modello"]["p_play"] == 0.55 \
        and by["Modello"]["p_play_src"] == "sosfanta"
    # one measurement beats the flat P_STARTER/P_RESERVE constant
    assert by["Flat"]["p_play"] == 0.25 \
        and by["Flat"]["p_play_src"] == "sosfanta"
    assert by["Certo"]["p_play"] == 0.95            # clamp
    assert by["Assente"]["p_play_src"] == "model"   # unmatched untouched
    assert by["Altro"]["p_play_src"] == "model"     # club not on the page


def test_titolarita_listing_survives_injury_page():
    """Restores the documented hierarchy: a probabili LISTING (any pct
    label) beats the injury page, which only rides along as avail_note.
    Pre-2026-09-03 the skip tuple lacked 'titolarita', so every pct-listed
    player (393/479 listings) was silently zeroed by the injury page."""
    from scripts.fantacalcio.xi_advisor import P_OUT, _apply_availability
    avail = {"teams": {"Genoa": [
        {"nome": "Vitinha", "status": "infortunato", "note": "ko"}]}}
    # TRUE POSITIVE first: an unlisted row IS dropped for this exact
    # name/club shape — proves the injury match actually fires here.
    unlisted = [{"nome": "Vitinha", "team": "Genoa", "p_play": 0.9,
                 "p_play_src": "model"}]
    _apply_availability(unlisted, avail)
    assert unlisted[0]["p_play"] == P_OUT \
        and unlisted[0]["p_play_src"] == "infortunio_sito"
    # the fix: same player listed with a pct keeps his listing
    listed = [{"nome": "Vitinha", "team": "Genoa", "p_play": 0.62,
               "p_play_src": "titolarita"}]
    _apply_availability(listed, avail)
    assert listed[0]["p_play"] == 0.62 \
        and listed[0]["p_play_src"] == "titolarita"
    assert "infortunato" in listed[0]["avail_note"]
    # end-to-end with the second source: overlay first (mean, relabel),
    # then the injury page still only annotates
    combo = [{"nome": "Vitinha", "team": "Genoa", "p_play": 0.62,
              "p_play_src": "titolarita"}]
    sf = {"teams": {"Genoa": {"players": {"Vitinha": 80}}}}
    _apply_availability(combo, avail, sf=sf)
    assert combo[0]["p_play"] == 0.71 \
        and combo[0]["p_play_src"] == "titolarita2"
    assert "infortunato" in combo[0]["avail_note"]


# ---- anytime-scorer market tilt (T-60) -------------------------------------

def test_pois_cdf_and_team_lambda_solver():
    """The solver must invert its own forward model: build fair odds from a
    known (lam_h, lam_a), recover them."""
    import math

    from scripts.fantacalcio.xi_advisor import _market_team_lambdas, _pois_cdf
    assert abs(_pois_cdf(2, 2.4) - (math.exp(-2.4) * (1 + 2.4 + 2.88))) < 1e-9
    lam_h, lam_a = 1.6, 0.8
    lam_t = lam_h + lam_a
    p_under = _pois_cdf(2, lam_t)
    ph = [math.exp(-lam_h) * lam_h ** i / math.factorial(i) for i in range(13)]
    pa = [math.exp(-lam_a) * lam_a ** i / math.factorial(i) for i in range(13)]
    p_hw = sum(ph[i] * pa[j] for i in range(13) for j in range(i))
    p_aw = sum(ph[i] * pa[j] for i in range(13) for j in range(i + 1, 13))
    p_d = 1 - p_hw - p_aw
    vig = 1.06   # any flat vig must cancel in both de-vig ratios
    odds = {"Casa vs Fuori": {
        "h2h": {"home": vig / p_hw, "draw": vig / p_d, "away": vig / p_aw},
        "totals": [{"line": 2.5, "over": vig / (1 - p_under),
                    "under": vig / p_under},
                   {"line": 2.0, "over": 1.5, "under": 2.5}]}}
    r = _market_team_lambdas("Casa", "Fuori", odds=odds)
    assert r is not None
    assert abs(r[0] - lam_h) < 0.05 and abs(r[1] - lam_a) < 0.05
    # missing markets fail open
    assert _market_team_lambdas("X", "Y", odds={}) is None
    assert _market_team_lambdas("Casa", "Fuori", odds={
        "Casa vs Fuori": {"h2h": {"home": 2.0, "draw": 3.0, "away": 4.0},
                          "totals": [{"line": 2.0, "over": 1.5,
                                      "under": 2.5}]}}) is None


def test_scorer_edges_zero_sum_and_name_ladder(tmp_path, monkeypatch):
    """Full chain on a synthetic raw file: market full names -> board
    surnames + the match record's names via the folded ladder; shares zero-sum
    per club; the hot-market newcomer gets the positive edge."""
    import json
    import math

    import pandas as pd

    import scripts.fantacalcio.xi_advisor as xa
    (tmp_path / "data" / "upcoming").mkdir(parents=True)
    (tmp_path / "data" / "external" / "sofascore").mkdir(parents=True)
    (tmp_path / "data" / "fantacalcio").mkdir(parents=True)
    lam_h, lam_a = 1.2, 1.2
    p_under = xa._pois_cdf(2, lam_h + lam_a)
    ph = [math.exp(-lam_h) * lam_h ** i / math.factorial(i) for i in range(13)]
    p_hw = sum(ph[i] * ph[j] for i in range(13) for j in range(i))
    p_d = 1 - 2 * p_hw
    (tmp_path / "data" / "upcoming" / "odds_full.json").write_text(json.dumps(
        {"matches": {"Genoa vs Como": {
            "h2h": {"home": 1 / p_hw, "draw": 1 / p_d, "away": 1 / p_hw},
            "totals": [{"line": 2.5, "over": 1 / (1 - p_under),
                        "under": 1 / p_under}]}}}))
    raw = {"events": {"ev1": {
        "home": "Genoa", "away": "Como",
        "commence": "2026-09-04T18:45:00Z",
        "fetched_at": "2026-09-03T21:00:00+00:00",
        # Vecchio: market 25%, history says he IS the man (0.5 g/app).
        # Nuovo: market 25% but 2-match history — shrinks to market, ~0 edge.
        # Gregario: market 5%, history 0.05 — small negative absorbs the rest.
        "prices": {"Anastasios Vecchio": [4.0, 4.0],
                   "Nico Nuovo": [4.0],
                   "Luca Gregario": [20.0],
                   "Carlos Ospite": [3.0]}}}}
    board = {"players": [
        {"id": 1, "nome": "Vecchio", "R": "A", "team": "Genoa", "status": "OK"},
        {"id": 2, "nome": "Nuovo", "R": "A", "team": "Genoa", "status": "OK"},
        {"id": 3, "nome": "Gregario", "R": "C", "team": "Genoa", "status": "OK"},
        {"id": 4, "nome": "Ospite", "R": "A", "team": "Como", "status": "OK"},
        {"id": 5, "nome": "Fuori Rosa", "R": "A", "team": "Genoa",
         "status": "DEPARTED"}]}
    (tmp_path / "data" / "fantacalcio" / "auction_board.json").write_text(
        json.dumps(board))
    # the match record: one row per player per match he was in the squad for
    played = [
        ("2025-2026", "Genoa", "Tasos Vecchio", 38, 19),
        ("2026-2027", "Genoa", "Tasos Vecchio", 2, 1),
        ("2026-2027", "Genoa", "Nico Nuovo", 2, 0),
        ("2025-2026", "Genoa", "Luca Gregario", 38, 2),
        ("2025-2026", "Como", "Carlos Ospite", 30, 9),
        ("2023-2024", "Genoa", "Nico Nuovo", 30, 30),       # three seasons back: not his record now
        ("2025-2026", "Lecce", "Luca Gregario", 10, 10),    # another club's goals are not Genoa's
    ]
    record = [
        {"season": season, "team": team, "player_name": player, "minutes": 90.0, "goals": float(i < goals)}
        for season, team, player, matches, goals in played for i in range(matches)
    ]
    # on the bench all match: in the table, and not a match played
    record += [{"season": "2026-2027", "team": "Genoa", "player_name": "Nico Nuovo", "minutes": m, "goals": 0.0}
               for m in (0.0, None)]
    pd.DataFrame(record).to_parquet(tmp_path / "data" / "external" / "sofascore" / "player_match_stats.parquet")
    monkeypatch.setattr(xa, "ROOT", tmp_path)
    monkeypatch.setattr(xa, "SCORER_RAW",
                        tmp_path / "data" / "fantacalcio" / "raw.json")
    monkeypatch.setattr(xa, "SCORER_EDGES",
                        tmp_path / "data" / "fantacalcio" / "edges.json")
    monkeypatch.setattr(xa, "BOARD",
                        tmp_path / "data" / "fantacalcio" / "auction_board.json")
    xa.SCORER_RAW.write_text(json.dumps(raw))
    out = xa.build_scorer_edges()
    assert out is not None and out["matches"][0]["matched"] == 4
    by = {int(k): v for k, v in out["by_pid"].items()}
    genoa = [by[i]["edge"] for i in (1, 2, 3)]
    assert abs(sum(genoa)) < 0.01                     # zero-sum per club
    # the proven scorer's history out-argues the market -> negative edge;
    # the 2-match newcomer shrinks to the market -> near zero
    assert by[1]["edge"] < -0.05
    assert abs(by[2]["edge"]) < abs(by[1]["edge"])
    assert by[1]["n_app"] == 40                       # nickname matched, pooled
    assert by[2]["n_app"] == 2 and by[3]["n_app"] == 38  # this club, these two seasons, minutes played
    # Como's single priced player IS the whole share -> edge exactly 0
    assert by[4]["edge"] == 0.0
    assert 5 not in by                                # departed never priced


def test_a_scorer_edge_is_of_one_match_and_gone_once_it_is_played(tmp_path, monkeypatch):
    """The edges file is kept until the next price is fetched. Read whole, the
    price of a match of 4 September was on the row of every player it named
    until a newer one arrived: three months later, with no Odds API key, it
    still tilted the advice and took the penalty premium off."""
    import json
    from datetime import UTC, datetime

    import scripts.fantacalcio.xi_advisor as xa

    monkeypatch.setattr(xa, "SCORER_EDGES", tmp_path / "edges.json")
    assert xa._scorer_by_pid() == {}                  # no file
    xa.SCORER_EDGES.write_text(json.dumps({
        "built_at": "2026-12-05T17:00:00+00:00",
        "matches": [
            {"home": "Genoa", "away": "Como", "commence": "2026-09-04T18:45:00Z"},
            {"home": "AC Milan", "away": "Parma", "commence": "2026-12-05T19:45:00Z"},
            {"home": "Lecce", "away": "Pisa", "commence": "not a date"},
        ],
        "by_pid": {
            "1": {"nome": "Vecchio", "team": "Genoa", "edge": -0.09, "lam_mkt": 0.2, "lam_own": 0.3},
            "2": {"nome": "Leao", "team": "Milan", "edge": 0.05, "lam_mkt": 0.4, "lam_own": 0.35},
            "3": {"nome": "Krstovic", "team": "Lecce", "edge": 0.02, "lam_mkt": 0.3, "lam_own": 0.3},
        },
    }))
    before = datetime(2026, 12, 5, 19, 0, tzinfo=UTC)
    assert set(xa._scorer_by_pid(now=before)) == {2}       # tonight's match only, the club spelled either way
    assert xa._scorer_by_pid(now=before)[2]["edge"] == 0.05
    assert set(xa._scorer_by_pid(now=datetime(2026, 12, 5, 22, 30, tzinfo=UTC))) == {2}   # still being played
    assert xa._scorer_by_pid(now=datetime(2026, 12, 5, 22, 46, tzinfo=UTC)) == {}        # played


def test_apply_scorer_tilt_replaces_rig_bonus():
    from scripts.fantacalcio.xi_advisor import _apply_scorer, advise
    rows = [
        {"id": 1, "nome": "Taker", "R": "A", "team": "Genoa", "level": 6.5,
         "voto": 6.0, "sd": 1.0, "p_play": 1.0, "rigorista": 1,
         "rig_bonus": 0.20},
        {"id": 2, "nome": "Altro", "R": "A", "team": "Genoa", "level": 6.5,
         "voto": 6.0, "sd": 1.0, "p_play": 1.0, "rigorista": 2,
         "rig_bonus": 0.06},
    ]
    _apply_scorer(rows, {1: {"edge": -0.10, "lam_mkt": 0.2, "lam_own": 0.27}})
    assert rows[0]["scorer_edge"] == -0.10 and "rig_bonus" not in rows[0]
    assert rows[0]["rigorista"] == 1                  # rank kept for ledger
    assert rows[1]["rig_bonus"] == 0.06               # unpriced untouched
    fillers = [{"id": 10 + i, "nome": f"X{i}", "R": r, "team": "Genoa",
                "level": 6.0, "voto": 6.0, "sd": 1.0, "p_play": 1.0}
               for i, r in enumerate("P" + "D" * 4 + "C" * 3 + "A")]
    adv = advise(rows + fillers, {"Genoa": {"opp": "Como", "home": 1}},
                 {"Genoa": 1500.0, "Como": 1500.0}, {})
    by = {x["nome"]: x for x in adv["xi"] + adv["bench"]}
    # market tilt (negative) REPLACED the +0.20 rig bonus for Taker;
    # Altro still enjoys his +0.06
    assert round(by["Altro"]["exp"] - by["Taker"]["exp"], 2) == 0.16


def test_scorer_events_due_window_and_dedup():
    from datetime import UTC, datetime

    from scripts.data.odds_fetcher import _scorer_events_due
    now = datetime(2026, 9, 4, 17, 45, tzinfo=UTC)
    evs = [
        {"id": "a", "commence_time": "2026-09-04T18:45:00Z"},   # T-60: due
        {"id": "b", "commence_time": "2026-09-04T21:00:00Z"},   # outside
        {"id": "c", "commence_time": "2026-09-04T17:35:00Z"},   # just kicked
        {"id": "d", "commence_time": "2026-09-04T18:30:00Z"},   # fresh fetch
        {"id": "e", "commence_time": "2026-09-04T18:30:00Z"},   # stale fetch
        {"id": "bad"},
    ]
    store = {"events": {
        "d": {"fetched_at": "2026-09-04T17:30:00+00:00"},
        "e": {"fetched_at": "2026-09-04T16:30:00+00:00"}}}
    due = [e["id"] for e in _scorer_events_due(evs, store, now, 1.25)]
    assert due == ["a", "c", "e"]


# ---------- blind-spots batch: silent-death visibility (Fix 1) ----------

def test_feed_age_h():
    from datetime import UTC, datetime, timedelta

    from scripts.fantacalcio.probabili import feed_age_h
    now = datetime.now(UTC)
    assert feed_age_h(None) is None
    assert feed_age_h({}) is None
    assert feed_age_h({"fetched_at": "garbage"}) is None
    fresh = feed_age_h({"fetched_at": now.isoformat()})
    assert fresh is not None and 0 <= fresh < 0.1
    old = feed_age_h({"fetched_at": (now - timedelta(hours=30)).isoformat()})
    assert old is not None and 29.9 < old < 30.1


def test_feed_age_line():
    from scripts.fantacalcio.tracker import _feed_age_line
    assert _feed_age_line(None) is None
    assert _feed_age_line({}) is None
    ok = _feed_age_line({"probabili_h": 2.4, "indisponibili_h": 3.0})
    assert ok is not None and "2h" in ok and "3h" in ok and "⚠" not in ok
    warn = _feed_age_line({"probabili_h": 30.0, "indisponibili_h": 1.0})
    assert warn is not None and "⚠" in warn
    # a feed that never fetched must read as a warning, not crash
    never = _feed_age_line({"probabili_h": None, "indisponibili_h": 2.0})
    assert never is not None and "⚠" in never and "mai" in never


def test_write_heartbeat(tmp_path):
    import json as _json

    from scripts.fantacalcio.tracker import _write_heartbeat
    p = tmp_path / "hb.json"
    _write_heartbeat(True, None, path=p)
    hb = _json.loads(p.read_text())
    assert hb["ok"] is True and hb["error"] is None and hb["ran_at"]
    _write_heartbeat(False, "boom", path=p)
    hb = _json.loads(p.read_text())
    assert hb["ok"] is False and hb["error"] == "boom"


def test_fanta_health_gating():
    from scripts.pipeline.monitor import _fanta_health
    # dead job trumps everything, season or not
    assert _fanta_health({"ok": True}, 31.0, 1.0, 1.0, None)["status"] == "CRITICAL"
    # ran-and-crashed is critical
    r = _fanta_health({"ok": False, "error": "boom"}, 1.0, 1.0, 1.0, 3.0)
    assert r["status"] == "CRITICAL" and "boom" in r["detail"]
    # off-season: frozen feeds are legitimate — no alarm
    assert _fanta_health({"ok": True}, 2.0, 500.0, 500.0, None)["status"] == "OK"
    # in-season stale feed warns
    r = _fanta_health({"ok": True}, 2.0, 31.0, 1.0, 2.0)
    assert r["status"] == "WARNING" and "probabili" in r["detail"]
    # in-season never-fetched feed warns too (missing != fine)
    assert _fanta_health({"ok": True}, 2.0, -1.0, 1.0, 2.0)["status"] == "WARNING"
    # healthy in-season
    assert _fanta_health({"ok": True}, 2.0, 3.0, 3.0, 2.0)["status"] == "OK"
    # tracker alive but its push layer erroring -> visible as warning
    r = _fanta_health({"ok": True, "error": "push: 500"}, 2.0, 3.0, 3.0, 2.0)
    assert r["status"] == "WARNING"
    # no heartbeat yet
    assert _fanta_health(None, -1.0, 1.0, 1.0, 2.0)["status"] == "WARNING"


# ---------- blind-spots batch: bench order (Fix 3) ----------

def test_bench_order_ranks_by_exp_given_plays_not_exp_slot():
    """Auto-subs SKIP a bench player without a voto, so within a role the
    entry order must put the best E[voto|plays] first even at low p_play —
    absent costs nothing, present is the best sub. Selection is untouched."""
    from scripts.fantacalcio.xi_advisor import _bench_split
    def mk(n, r, exp, pp):
        return {"nome": n, "R": r, "exp": exp,
                "exp_slot": round(pp * exp, 2), "p_play": pp}
    dubbio_star = mk("Star", "D", 7.5, 0.35)     # exp_slot 2.62
    solid = mk("Solid", "D", 6.0, 0.90)          # exp_slot 5.40
    ok = mk("Ok", "D", 5.8, 0.88)                # exp_slot 5.10
    cand = [dubbio_star, solid, ok,
            mk("GK2", "P", 5.5, 0.9),
            mk("M1", "C", 6.0, 0.9), mk("M2", "C", 5.9, 0.9),
            mk("M3", "C", 5.8, 0.9), mk("A1", "A", 6.5, 0.9),
            mk("A2", "A", 6.4, 0.9)]
    bench, trib = _bench_split(cand, xi=[])
    d_order = [x["nome"] for x in bench if x["R"] == "D"]
    # rejection-test precondition: the old exp_slot order really differs
    old = [x["nome"] for x in sorted([dubbio_star, solid, ok],
                                     key=lambda x: -x["exp_slot"])]
    assert old == ["Solid", "Ok", "Star"]
    assert d_order == ["Star", "Solid", "Ok"]
    assert trib == []


# ---------- blind-spots batch: official lineups (Fix 2) ----------

def _mini_confirmed():
    return {"fetched_at": "2026-09-05T13:00:00+00:00", "matches": {
        "Lecce vs Roma": {
            "home_lineup": ["Wladimiro Falcone", "Tiago Gabriel", "K. One",
                            "A B", "C D", "E F", "G H", "I J", "K L",
                            "M N", "O P"],
            "home_bench": ["Nikola Stulic"],
            "away_lineup": ["Mile Svilar", "Evan Ndicka",
                            "Andre-Frank Zambo Anguissa", "Q R", "S T",
                            "U V", "W X", "Y Z", "A2 B2", "C2 D2", "E2 F2"],
            "away_bench": ["Stephan El Shaarawy"],
        }}}


def test_official_overrides_matching_and_tiers():
    from scripts.fantacalcio.lineup_check import (
        P_OFFICIAL_BENCH,
        P_OFFICIAL_XI,
        _official_overrides,
    )
    players = [
        {"id": 1, "nome": "Falcone", "team": "Lecce"},
        {"id": 2, "nome": "Stulić", "team": "Lecce"},          # accent folds
        {"id": 3, "nome": "Svilar", "team": "Roma"},
        {"id": 4, "nome": "Zambo Anguissa", "team": "Roma"},   # 2-token suffix
        {"id": 5, "nome": "N'Dicka", "team": "Roma"},
    ]
    out = _official_overrides(_mini_confirmed(), players)
    assert out[1]["src"] == "official_xi" and out[1]["p_play"] == P_OFFICIAL_XI
    assert out[2]["src"] == "official_bench" and out[2]["p_play"] == P_OFFICIAL_BENCH
    assert out[3]["src"] == "official_xi"
    assert out[4]["src"] == "official_xi"


def test_official_out_needs_coverage_and_ambiguity_fails_open():
    from scripts.fantacalcio.lineup_check import _official_overrides
    # coverage case: 3 of 4 Lecce board rows match -> the 4th is a real exclusion
    players = [
        {"id": 1, "nome": "Falcone", "team": "Lecce"},
        {"id": 2, "nome": "Stulić", "team": "Lecce"},
        {"id": 6, "nome": "Gabriel T.", "team": "Lecce"},
        {"id": 7, "nome": "Ghostinho", "team": "Lecce"},   # in neither list
    ]
    out = _official_overrides(_mini_confirmed(), players)
    assert out[7]["src"] == "official_out"
    # low-coverage club: unmatched names must NOT be branded excluded
    players_low = [
        {"id": 10, "nome": "Nessuno A", "team": "Roma"},
        {"id": 11, "nome": "Nessuno B", "team": "Roma"},
        {"id": 12, "nome": "Svilar", "team": "Roma"},
    ]
    out2 = _official_overrides(_mini_confirmed(), players_low)
    assert out2[12]["src"] == "official_xi"
    assert 10 not in out2 and 11 not in out2
    # ambiguity: two board rows folding to the same sofa name -> both skipped
    players_amb = [
        {"id": 20, "nome": "Svilar", "team": "Roma"},
        {"id": 21, "nome": "Svilar M.", "team": "Roma"},
    ]
    out3 = _official_overrides(_mini_confirmed(), players_amb)
    assert 20 not in out3 and 21 not in out3


def test_apply_official_beats_every_probabilistic_tier():
    from scripts.fantacalcio.xi_advisor import _apply_official
    rows = [{"id": 1, "nome": "A", "p_play": 0.35, "p_play_src": "infortunio_dubbio"},
            {"id": 2, "nome": "B", "p_play": 0.88, "p_play_src": "probabili"},
            {"id": 3, "nome": "C", "p_play": 0.15, "p_play_src": "probabili"}]
    _apply_official(rows, {1: {"p_play": 0.97, "src": "official_xi"},
                           2: {"p_play": 0.03, "src": "official_out"}})
    assert rows[0]["p_play"] == 0.97 and rows[0]["p_play_src"] == "official_xi"
    assert rows[1]["p_play"] == 0.03 and rows[1]["p_play_src"] == "official_out"
    assert rows[2]["p_play"] == 0.15   # untouched


# ---------- blind-spots batch: roster export age (Fix 6) ----------

def test_rosters_age_line(tmp_path):
    import os
    import time

    from scripts.fantacalcio.tracker import _rosters_age_line
    p = tmp_path / "league_rosters.json"
    p.write_text("{}")
    assert _rosters_age_line(path=p) is None                    # fresh
    old = time.time() - 20 * 86400
    os.utime(p, (old, old))
    line = _rosters_age_line(path=p)
    assert line is not None and "20 giorni" in line
    assert _rosters_age_line(path=tmp_path / "missing.json") is None


def test_first_push_state_preserves_sibling_latches():
    """Regression for the 2026-09-02 double-send: the first-push write used a
    fresh literal dict, wiping digest_round/risk_alerts so the next run
    re-sent both. The latch update must preserve every sibling key."""
    from scripts.fantacalcio.tracker import _first_push_state
    state = {"digest_round": 2,
             "risk_alerts": {"Simeone|mercato-out": "2026-09-02T19:47:08Z"},
             "official_sig": "old"}
    cur = {"module": "3-5-2", "xi": ["A"], "bench": ["B"], "vs": None}
    out = _first_push_state(state, 3, cur)
    assert out is state
    assert out["digest_round"] == 2
    assert out["risk_alerts"] == {"Simeone|mercato-out": "2026-09-02T19:47:08Z"}
    assert out["round"] == 3 and out["final_checked"] is False
    assert out["advice"] == cur and out["sent_at"]


# ---------- bring-to-9: substitution-aware objective ----------

def test_role_recovery_formula():
    from scripts.fantacalcio.xi_advisor import _role_recovery
    chain = [{"p_play": 0.35, "exp": 7.5},
             {"p_play": 0.9, "exp": 6.0},
             {"p_play": 0.88, "exp": 5.8}]
    expect = 0.35 * 7.5 + 0.65 * (0.9 * 6.0 + 0.1 * 0.88 * 5.8)
    assert abs(_role_recovery(chain) - expect) < 1e-9
    assert _role_recovery([]) == 0.0


def test_bench_set_selection_prefers_recoverable_star():
    """A dubbio star (7.5 at 35%) belongs on the bench over a safe mediocrity:
    absent he is skipped for free, present he is the best sub. The old
    exp_slot top-n selection excluded him — pinned as the rejection case."""
    from scripts.fantacalcio.xi_advisor import _best_bench_for_role
    def mk(n, exp, pp):
        return {"nome": n, "R": "D", "exp": exp, "p_play": pp,
                "exp_slot": round(pp * exp, 2)}
    star, solid = mk("Star", 7.5, 0.35), mk("Solid", 6.0, 0.90)
    ok, meh = mk("Ok", 5.8, 0.88), mk("Meh", 5.5, 0.85)
    pool = [star, solid, ok, meh]
    old = sorted(sorted(pool, key=lambda x: -x["exp_slot"])[:3],
                 key=lambda x: -x["exp"])
    assert [x["nome"] for x in old] == ["Solid", "Ok", "Meh"]   # precondition
    new = _best_bench_for_role(pool, 3)
    assert [x["nome"] for x in new] == ["Star", "Solid", "Ok"]
    # all-certain pool: recovery only sees the first sub — tie-break must
    # still keep the deepest chain, i.e. plain top-n by exp
    sure = [mk(n, e, 1.0) for n, e in
            (("A", 6.5), ("B", 6.2), ("C", 6.0), ("D", 5.0))]
    assert [x["nome"] for x in _best_bench_for_role(sure, 3)] == ["A", "B", "C"]


def test_bench_recovery_ev_and_exp_total():
    from scripts.fantacalcio.xi_advisor import _bench_recovery_ev
    xi = [{"R": "D", "p_play": 0.9, "exp": 6.0},
          {"R": "D", "p_play": 0.8, "exp": 6.2},
          {"R": "A", "p_play": 1.0, "exp": 7.0}]
    bench = [{"R": "D", "p_play": 0.9, "exp": 5.9},
             {"R": "D", "p_play": 0.9, "exp": 5.5}]
    # exact: miss pmf over D starters (q .1, .2) = [.72, .26, .02];
    # c1 used iff m>=1 (.28): .9*.28*5.9; c2 used iff (c1 out AND m>=1) or
    # (c1 in AND m>=2): (.1*.28 + .9*.02) = .046 -> .9*.046*5.5
    expect = 0.9 * 0.28 * 5.9 + 0.9 * 0.046 * 5.5
    assert abs(_bench_recovery_ev(xi, bench) - expect) < 1e-9
    # certain XI recovers nothing
    assert _bench_recovery_ev([{"R": "D", "p_play": 1.0, "exp": 6.0}],
                              bench) == 0.0
    # DEPLETION CAP -- the first-order rejection case: however many risky
    # starters there are, a 1-man chain can never recover more than his own
    # availability-weighted exp (absences x chain-value scales past it)
    shaky = [{"R": "D", "p_play": 0.5, "exp": 6.0} for _ in range(4)]
    one = [{"R": "D", "p_play": 0.9, "exp": 6.0}]
    first_order = (4 * 0.5) * (0.9 * 6.0)          # 10.8 -- the old formula
    exact = _bench_recovery_ev(shaky, one)
    assert first_order > 0.9 * 6.0                  # precondition: it overshoots
    assert exact <= 0.9 * 6.0 + 1e-9                # exact saturates


def test_advise_exposes_exp_total():
    adv = advise(_full_squad(), FIX, ELO, {})
    assert adv["exp_total"] == round(adv["total"] + adv["bench_ev"], 2)
    assert adv["bench_ev"] >= 0.0


# ---------- bring-to-9: H2H calibration + ban-cost line ----------

def _mini_riv():
    return {"next_opponents": [
                {"competition": "Coppa Del Nonno", "opponent": "Munnezz FC"},
                {"competition": "Hunger Games", "opponent": "Munnezz FC"},
                {"competition": "X", "opponent": None}],   # riposo -> skipped
            "me": {"team": "Whisky Palermo", "total": 62.4},
            "rivals": [{"team": "Munnezz FC", "p_win": 0.61, "total": 58.1}]}


def test_h2h_forecasts_lifts_per_competition():
    from scripts.fantacalcio.pred_ledger import _h2h_forecasts
    out = _h2h_forecasts(_mini_riv())
    assert [h["competition"] for h in out] == ["Coppa Del Nonno",
                                              "Hunger Games"]
    assert all(h["opponent"] == "Munnezz FC" and h["p_win"] == 0.61
               and h["opp_exp"] == 58.1 for h in out)
    assert _h2h_forecasts(None) == []


def test_h2h_result_sides_and_unplayed():
    from scripts.fantacalcio.pred_ledger import _h2h_result
    fx = {"home": "Whisky Palermo", "away": "Munnezz FC", "score": "1-0",
          "fp_home": 71.5, "fp_away": 64.0}
    r = _h2h_result(fx, "Whisky Palermo")
    assert r["result"] == "W" and r["fp_mine"] == 71.5 and r["goals"] == "1-0"
    r2 = _h2h_result(fx, "Munnezz FC")
    assert r2["result"] == "L" and r2["fp_mine"] == 64.0
    assert _h2h_result({"home": "A", "away": "B", "score": None}, "A") is None
    assert _h2h_result(fx, "Terzo Incomodo") is None


def test_reconcile_h2h_grades_when_scores_appear(tmp_path, monkeypatch):
    import json as _json

    import scripts.fantacalcio.pred_ledger as pl
    monkeypatch.setattr(pl, "LEDGER", tmp_path / "led.json")
    monkeypatch.setattr(pl, "SCHEDULE", tmp_path / "sched.json")
    monkeypatch.setattr(pl, "ROSTERS", tmp_path / "rosters.json")
    (tmp_path / "led.json").write_text(_json.dumps({"rounds": {"3": {
        "first_kickoff": 0,
        "h2h": [{"competition": "Coppa Del Nonno", "opponent": "Munnezz FC",
                 "p_win": 0.61}]}}}))
    (tmp_path / "rosters.json").write_text('{"my_team": "Whisky Palermo"}')
    sched = {"competitions": {"Coppa Del Nonno": {"rounds": [
        {"sa_round": 3, "fixtures": [
            {"home": "Whisky Palermo", "away": "Munnezz FC",
             "score": "-", "fp_home": 0.0, "fp_away": 0.0}], "rests": []}]}}}
    (tmp_path / "sched.json").write_text(_json.dumps(sched))
    assert pl.reconcile_h2h() == []          # unplayed cell grades nothing
    sched["competitions"]["Coppa Del Nonno"]["rounds"][0]["fixtures"][0].update(
        score="2-1", fp_home=74.0, fp_away=69.5)
    (tmp_path / "sched.json").write_text(_json.dumps(sched))
    assert pl.reconcile_h2h() == ["3:Coppa Del Nonno"]
    led = _json.loads((tmp_path / "led.json").read_text())
    h = led["rounds"]["3"]["h2h"][0]
    assert h["result"] == "W" and h["fp_mine"] == 74.0 and h["graded_at"]
    assert pl.reconcile_h2h() == []          # idempotent


def test_ban_cost_line_names_next_round_h2h():
    from scripts.fantacalcio.tracker import _ban_cost_line
    sched = {"competitions": {
        "Coppa Del Nonno": {"rounds": [
            {"sa_round": 4, "fixtures": [], "rests":
                [{"team": "Whisky Palermo"}]}]},
        "Hunger Games": {"rounds": [
            {"sa_round": 4, "fixtures": [
                {"home": "DELICATISSIMI", "away": "Whisky Palermo"}],
             "rests": []}]}}}
    line = _ban_cost_line(3, sched, "Whisky Palermo")
    assert line is not None and "G4" in line
    assert "CDN: riposo" in line and "HG vs DELICATISSIMI" in line
    assert _ban_cost_line(3, sched, None) is None
    assert _ban_cost_line(38, {"competitions": {}}, "Whisky Palermo") is None


# ---------- automation sweep: voti finalization window ----------

def _fr_setup(tmp_path, monkeypatch, rows=350, voto=6.0):
    import pandas as pd

    import scripts.fantacalcio.live_scores as ls
    monkeypatch.setattr(ls, "CACHE", tmp_path)
    df = pd.DataFrame({"pid": range(rows), "voto": [voto] * rows})
    monkeypatch.setattr(ls, "parse", lambda html: df.copy())

    class _R:
        status_code = 200
        text = "<html/>"
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        return _R()
    import curl_cffi.requests as rq
    monkeypatch.setattr(rq, "get", fake_get)
    return ls, df, calls


def test_fetch_round_finalization_window(tmp_path, monkeypatch):
    """A young cache re-fetches (provisional voti may still be corrected) but
    rewrites ONLY on change, so the mtime ages the file out of the window;
    an old cache never touches the network."""
    import os
    import time

    import pandas as pd
    ls, df, calls = _fr_setup(tmp_path, monkeypatch)
    p = tmp_path / "round_2026_27_03.parquet"

    out = ls.fetch_round("2026-27", 3)           # first fetch: writes
    assert len(out) == 350 and len(calls) == 1 and p.exists()
    mt1 = p.stat().st_mtime

    out = ls.fetch_round("2026-27", 3)           # young + unchanged: fetches,
    assert len(calls) == 2                        # but does NOT rewrite
    assert p.stat().st_mtime == mt1

    df["voto"] = 6.5                              # correction lands: rewrites
    time.sleep(0.01)
    out = ls.fetch_round("2026-27", 3)
    assert len(calls) == 3 and out["voto"].iloc[0] == 6.5
    assert p.stat().st_mtime > mt1

    old = time.time() - (ls.FINALIZE_H + 1) * 3600
    os.utime(p, (old, old))                       # settled: no network at all
    out = ls.fetch_round("2026-27", 3)
    assert len(calls) == 3 and out["voto"].iloc[0] == 6.5


def test_fetch_round_finalization_failures_keep_cache(tmp_path, monkeypatch):
    """During the window a failed or floor-rejected re-fetch must serve the
    cached round, never lose it."""
    ls, df, calls = _fr_setup(tmp_path, monkeypatch)
    ls.fetch_round("2026-27", 3)

    class _Bad:
        status_code = 503
        text = ""
    import curl_cffi.requests as rq
    monkeypatch.setattr(rq, "get", lambda *a, **k: _Bad())
    out = ls.fetch_round("2026-27", 3)
    assert out is not None and len(out) == 350    # 503 -> cached

    monkeypatch.setattr(ls, "parse",
                        lambda html: df.head(10))  # under MIN_ROWS floor
    class _Ok:
        status_code = 200
        text = "<html/>"
    monkeypatch.setattr(rq, "get", lambda *a, **k: _Ok())
    out = ls.fetch_round("2026-27", 3)
    assert out is not None and len(out) == 350    # floor -> cached


def test_refit_lines_threshold_and_table():
    from scripts.fantacalcio.tracker import _refit_lines
    summ = {"rounds": [{"reconciled": True}] * 4,
            "calibration": {"probabili": {"n": 40, "predicted_rate": 0.88,
                                          "realized_rate": 0.79}}}
    assert _refit_lines(summ) is None                    # below the floor
    summ["rounds"].append({"reconciled": True})
    lines = _refit_lines(summ)
    assert lines and "5" in lines[0]
    assert any("88%" in ln and "79%" in ln and "n=40" in ln for ln in lines)
    assert _refit_lines({"rounds": [{"reconciled": True}] * 9,
                         "calibration": {}}) is None     # no data, no push


# ── render_xi (shared by weekly push and bot /xi) ─────────────────────────


def _mini_adv():
    def row(nome, r, team="Inter", opp="Como", home=True, **kw):
        d = {"nome": nome, "R": r, "team": team, "opp": opp, "home": home,
             "p_play": kw.pop("p_play", 0.9)}
        d.update(kw)
        return d

    return {
        "round": 3, "module": "3-5-2", "total": 62.5, "modifier": 0.0,
        "generated_at": "2026-09-03T12:00:00+00:00",
        "feed_ages": {"probabili": 2.0, "indisponibili": 2.0},
        "xi": [row("Skorupski", "P"), row("Dimarco", "D"),
               row("Vlasic", "C"), row("Simeone", "A", diffidato=True)],
        "bench": [row("Theate", "D"), row("Lontani", "P")],
        "tribuna": [],
        "unavailable": [{"nome": "Zappacosta", "inj": "infortunato",
                         "why": "infortunato"}],
    }


def test_render_xi_both_formats_carry_the_board():
    from scripts.fantacalcio.tracker import render_xi

    msg, tg = render_xi(_mini_adv(), riv=None)
    for out in (msg, tg):
        assert "3-5-2" in out and "Giornata 3" in out.replace("giornata", "Giornata")
        assert "Skorupski" in out and "Theate" in out
        assert "Zappacosta" in out          # Out line
        assert "Simeone" in out             # diffidato listed
    # XI is role-ordered P→D→C→A in the body
    assert msg.index("Skorupski") < msg.index("Dimarco") < msg.index("Vlasic")
    # HTML only in the tg variant
    assert "<b>" in tg and "<b>" not in msg


def test_bot_xi_handler_serves_disk_advice(tmp_path, monkeypatch):
    import scripts.pipeline.telegram_bot as tb

    monkeypatch.setattr(tb, "PROJECT_ROOT", tmp_path)
    # No file on disk → graceful message, no crash
    assert "tracker" in tb._handle_xi()
    assert "rivali" in tb._handle_sfide()
    # With a real advice file → rendered board + age footer
    fdir = tmp_path / "data" / "fantacalcio"
    fdir.mkdir(parents=True)
    import json as _json
    (fdir / "xi_advice.json").write_text(_json.dumps(_mini_adv()))
    out = tb._handle_xi()
    assert "Skorupski" in out and "aggiornata" in out


# ── /formazioni + score_opponent_xi tool wiring ──────────────────────────


def test_formazioni_command_asks_for_the_screenshot(tmp_path, monkeypatch):
    import scripts.pipeline.telegram_bot as tb

    monkeypatch.setattr(tb, "PROJECT_ROOT", tmp_path)
    out = tb._handle_formazioni()
    assert "screenshot" in out and "avversari" in out


def test_opponent_xi_tool_is_registered_and_dispatches(monkeypatch):
    import json as _json

    import scripts.pipeline.telegram_bot as tb

    assert any(t["name"] == "score_opponent_xi" for t in tb._TG_TOOLS)
    assert "score_opponent_xi" in tb._TG_TOOL_HANDLERS
    # handler passes through to the advisor with all fields
    captured = {}

    def fake(team, players, module=None, bench_names=None):
        captured.update(team=team, players=players, module=module,
                        bench=bench_names)
        return {"p_win": 0.5}

    import scripts.fantacalcio.xi_advisor as xa
    monkeypatch.setattr(xa, "score_observed_xi", fake)
    out = tb._tool_score_opponent_xi({"team": "X", "players": ["A", "B"],
                                      "module": "3-4-3", "bench": ["C"]})
    assert _json.loads(out) == {"p_win": 0.5}
    assert captured == {"team": "X", "players": ["A", "B"],
                        "module": "3-4-3", "bench": ["C"]}


def test_the_opponent_lineup_flow_has_its_button():
    """Sending the opponent's screenshot starts from a button under the typing
    field (the keyboard itself is tested in test_telegram_commands.py)."""
    import scripts.pipeline.telegram_bot as tb

    labels = [b["text"] for row in tb._reply_keyboard()["keyboard"] for b in row]
    assert "📸 Formazioni" in labels
    assert tb._command_of_button("📸 Formazioni") == "/formazioni"


# ── Monte Carlo H2H ──────────────────────────────────────────────────────


def _mc_side(names_exp, module="4-4-2", bench=None, team="AAA",
             sd=0.0, p_play=1.0, voto=6.0):
    xi = [{"nome": f"p{i}", "R": r, "team": team, "exp": e, "sd": sd,
           "exp_voto": voto, "voto_sd": 0.0, "p_play": p_play}
          for i, (r, e) in enumerate(names_exp)]
    return {"module": module, "xi": xi, "bench": bench or []}


def _flat_xi(total, module="3-4-3"):
    # 11 players summing to `total`, module WITHOUT modifier rights (3 D)
    roles = ["P"] + ["D"] * 3 + ["C"] * 4 + ["A"] * 3
    return _mc_side([(r, total / 11.0) for r in roles], module=module)


def test_mc_deterministic_thresholds_and_draw_band():
    from scripts.fantacalcio.xi_advisor import h2h_mc

    # 70 fp vs 60 fp, zero variance: 1 goal vs 0 — certain win
    r = h2h_mc(_flat_xi(70.0), _flat_xi(60.0), n=500, seed=1)
    assert r["p_win"] == 1.0 and r["p_draw"] == 0.0
    # 67 vs 66: both 1 goal — certain draw despite the fp gap
    r2 = h2h_mc(_flat_xi(67.0), _flat_xi(66.0), n=500, seed=1)
    assert r2["p_draw"] == 1.0
    assert r2["e_pts"] == 1.0


def test_mc_shared_club_cancels_variance():
    from scripts.fantacalcio.xi_advisor import h2h_mc

    def side(team):
        s = _flat_xi(66.0)
        for x in s["xi"]:
            x["team"] = team
            x["sd"] = 2.0
        return s

    same = h2h_mc(side("Inter"), side("Inter"), n=3000, seed=7)
    diff = h2h_mc(side("Inter"), side("Milan"), n=3000, seed=7)
    # identical rosters, same club: shared shock cancels a chunk of the
    # difference variance -> more draws than with independent clubs
    assert same["p_draw"] > diff["p_draw"]


def test_mc_bench_chain_substitutes_absent_starter():
    from scripts.fantacalcio.xi_advisor import h2h_mc

    a = _flat_xi(66.0)
    a["xi"][5]["p_play"] = 0.0                    # a C never plays
    bench = [{"nome": "sub", "R": "C", "team": "BBB", "exp": 6.0,
              "sd": 0.0, "exp_voto": 6.0, "voto_sd": 0.0, "p_play": 1.0}]
    a_no_bench = {**a, "bench": []}
    a_bench = {**a, "bench": bench}
    b = _flat_xi(63.0)
    r_nb = h2h_mc(a_no_bench, b, n=400, seed=3)
    r_wb = h2h_mc(a_bench, b, n=400, seed=3)
    # without the sub the side loses a player's 6 points (66-6=60 -> 0 goals,
    # loses to 63? no: 63 -> 0 goals too -> draw); with the sub back at 66 -> 1-0
    assert r_wb["p_win"] == 1.0
    assert r_nb["p_win"] == 0.0 and r_nb["p_draw"] == 1.0


def test_mc_modifier_applies_only_with_four_defenders():
    from scripts.fantacalcio.xi_advisor import h2h_mc

    def side(module, nd, voto):
        roles = ["P"] + ["D"] * nd + ["C"] * (10 - nd - 3) + ["A"] * 3
        s = _mc_side([(r, 6.0) for r in roles], module=module, voto=voto)
        return s

    # GK+top3 D at voto 7.0 -> tier +6; total 66 + 6 = 72 -> 2 goals
    with_mod = h2h_mc(side("4-3-3", 4, 7.0), _flat_xi(60.0), n=300, seed=5)
    # 3 D: no modifier rights -> 66 -> 1 goal
    no_mod = h2h_mc(side("3-4-3", 3, 7.0), _flat_xi(60.0), n=300, seed=5)
    assert with_mod["my_mu"] > no_mod["my_mu"] + 4


# ── market → Elo blend ───────────────────────────────────────────────────


def test_market_elo_blend_shifts_pair_and_preserves_mean(tmp_path, monkeypatch):
    import json as _json

    import scripts.fantacalcio.xi_advisor as xa

    up = tmp_path / "data" / "upcoming"
    up.mkdir(parents=True)
    # heavy home favourite: market says home much stronger than the table
    (up / "odds_full.json").write_text(_json.dumps({"matches": {
        "Alpha vs Beta": {"h2h": {"home": 1.30, "draw": 5.5, "away": 9.0}}}}))
    monkeypatch.setattr(xa, "ROOT", tmp_path)
    elo = {"Alpha": 1500.0, "Beta": 1500.0}
    fx = {"Alpha": {"opp": "Beta", "home": True},
          "Beta": {"opp": "Alpha", "home": False}}
    adj = xa._apply_market_elo(elo, fx)
    assert adj["Alpha"] > 1500.0 > adj["Beta"]
    assert round(adj["Alpha"] + adj["Beta"], 6) == 3000.0
    # w=0.7 of the market delta: table delta 0, so blend = 0.7 * d_mkt
    import math
    inv = [1 / 1.30, 1 / 5.5, 1 / 9.0]
    p = (inv[0] + 0.5 * inv[1]) / sum(inv)
    d_mkt = -400 * math.log10(1 / p - 1) - xa.HOME_ELO_EDGE
    assert abs((adj["Alpha"] - adj["Beta"]) - 0.7 * d_mkt) < 1e-6


def test_market_elo_blend_survives_missing_or_bad_odds(tmp_path, monkeypatch):
    import scripts.fantacalcio.xi_advisor as xa

    monkeypatch.setattr(xa, "ROOT", tmp_path)      # no odds file at all
    elo = {"Alpha": 1520.0, "Beta": 1480.0}
    fx = {"Alpha": {"opp": "Beta", "home": True},
          "Beta": {"opp": "Alpha", "home": False}}
    assert xa._apply_market_elo(elo, fx) == elo


# ── goal-ladder inference (verify_goal_ladder) ──────────────────────────


def _ladder_sched(tmp_path, fixtures):
    """One-competition schedule whose round 3 holds the given fixtures."""
    import json
    sched = {"competitions": {"Coppa": {"rounds": [
        {"league_round": 1, "sa_round": 3, "fixtures": fixtures}]}}}
    (tmp_path / "sched.json").write_text(json.dumps(sched))


def _fx(home, away, fph, fpa, score):
    return {"home": home, "away": away, "fp_home": fph, "fp_away": fpa,
            "score": score, "girone": None}


def _ladder_env(monkeypatch, tmp_path):
    import scripts.fantacalcio.pred_ledger as pl
    monkeypatch.setattr(pl, "LEDGER", tmp_path / "led.json")
    monkeypatch.setattr(pl, "SCHEDULE", tmp_path / "sched.json")
    return pl


def test_goal_ladder_verified_and_change_gated(monkeypatch, tmp_path):
    """66+6 world: away-side cells pin base 66 / step 6 exactly; the alert
    fires once (verified) and the identical re-check stays silent."""
    pl = _ladder_env(monkeypatch, tmp_path)
    _ladder_sched(tmp_path, [
        _fx("A", "B", 66.0, 65.5, "1-0"),
        _fx("C", "D", 72.0, 71.5, "2-1"),
        _fx("E", "F", 78.0, 66.0, "3-1"),
    ])
    msg = pl.verify_goal_ladder()
    assert msg and "verificata" in msg
    led = pl._load()
    assert led["goal_ladder"]["configured_ok"] is True
    assert led["goal_ladder"]["n_obs"] == 6
    assert pl.verify_goal_ladder() is None  # unchanged verdict = silence


def test_goal_ladder_refutes_wrong_step(monkeypatch, tmp_path):
    """TRUE POSITIVE: cells from a 66+4 league must refute the configured
    66+6 — and the feasible window must contain the real step 4."""
    pl = _ladder_env(monkeypatch, tmp_path)
    _ladder_sched(tmp_path, [
        _fx("A", "B", 70.0, 65.5, "2-0"),   # 66+6 says 1 goal at 70 fp
        _fx("C", "D", 74.0, 66.0, "3-1"),
    ])
    msg = pl.verify_goal_ladder()
    assert msg and "SMENTITA" in msg
    lad = pl._load()["goal_ladder"]
    assert lad["configured_ok"] is False
    assert lad["step_range"][0] <= 4.0 <= lad["step_range"][1]
    # standing mismatch, same evidence: no re-alert
    assert pl.verify_goal_ladder() is None
    # NEW contradicting cell -> n_obs grows -> alerts again
    _ladder_sched(tmp_path, [
        _fx("A", "B", 70.0, 65.5, "2-0"),
        _fx("C", "D", 74.0, 66.0, "3-1"),
        _fx("E", "F", 78.0, 65.0, "4-0"),
    ])
    assert pl.verify_goal_ladder() is not None


def test_goal_ladder_no_fit_names_the_importer(monkeypatch, tmp_path):
    """Contradictory cells (same fp, different goals) fit NO ladder — the
    alert must blame the cell mapping, not a rules change."""
    pl = _ladder_env(monkeypatch, tmp_path)
    _ladder_sched(tmp_path, [
        _fx("A", "B", 70.0, 70.0, "1-3"),
    ])
    msg = pl.verify_goal_ladder()
    assert msg and "import_rosters" in msg


def test_goal_ladder_skips_forfeit_and_unplayed(monkeypatch, tmp_path):
    """A sub-20 fp side (forfeit) and a score-less fixture yield no
    observations; with zero observations the check is silent."""
    pl = _ladder_env(monkeypatch, tmp_path)
    _ladder_sched(tmp_path, [
        _fx("A", "B", 0.0, 0.0, None),        # unplayed
        _fx("C", "D", 0.0, 71.0, "0-1"),      # home forfeited
    ])
    assert pl._ladder_observations() == [(71.0, 1, False)]
    _ladder_sched(tmp_path, [_fx("A", "B", 0.0, 0.0, None)])
    assert pl.verify_goal_ladder() is None


# ── porta inviolata (+1 fielded GK, zero gol subiti) ────────────────────


def test_parse_emits_gol_subiti_count():
    from scripts.fantacalcio.live_scores import parse
    df = parse(_row("gk", "p", "", "6,5", "4,5", (("Gol subiti", "2"),)))
    assert int(df.iloc[0].gs) == 2
    df0 = parse(_row("gk", "p", "", "7", "8"))
    assert int(df0.iloc[0].gs) == 0


def _cs_env(gk_gs):
    from scripts.fantacalcio.tracker import _pick
    roster = [
        {"id": 1, "nome": "Gk", "R": "P", "team": "Inter", "proj": 10.0},
        *[{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "Inter",
           "proj": 5.0} for i in range(4)],
        *[{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "Inter",
           "proj": 5.0} for i in range(4)],
        *[{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "Inter",
           "proj": 5.0} for i in range(2)],
    ]
    votes = {p["id"]: {"voto": 6.0, "fantavoto": 6.0, "bonus": 0.0,
                       "cards": 0.0, "gs": None} for p in roster}
    votes[1]["gs"] = gk_gs
    return _pick(roster, votes, [(6.0, 1)], [5.0, 4.5, 4.5], "proj")


def test_pick_credits_clean_sheet_gk():
    """TRUE POSITIVE pair: gs=0 earns exactly +1 over gs=2; a gs=None round
    (cached before the column existed) must behave like NO clean sheet."""
    total_cs = _cs_env(0)["total"]
    total_conceded = _cs_env(2)["total"]
    total_unknown = _cs_env(None)["total"]
    assert total_cs == total_conceded + 1.0
    assert total_unknown == total_conceded


def test_advise_total_carries_cs_expectation():
    import scripts.fantacalcio.xi_advisor as xa
    roster = [
        {"id": 1, "nome": "Gk", "R": "P", "team": "Inter", "level": 6.0,
         "voto": 6.0, "p_play": 1.0},
        *[{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "Inter",
           "level": 6.0, "voto": 6.0, "p_play": 1.0} for i in range(3)],
        *[{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "Inter",
           "level": 6.0, "voto": 6.0, "p_play": 1.0} for i in range(4)],
        *[{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "Inter",
           "level": 6.0, "voto": 6.0, "p_play": 1.0} for i in range(3)],
    ]
    fixtures = {"Inter": {"opp": "Nessuno FC", "home": 1, "ts": 0}}
    adv = xa.advise(roster, fixtures, {}, {})
    # unpriced fixture -> measured base rate, folded once into both totals
    assert adv["p_cs"] == round(xa.CS_BASE_RATE, 3)
    bare = sum(x["exp_slot"] for x in adv["xi"]) + adv["modifier"]
    assert abs(adv["total"] - (bare + xa.CS_BASE_RATE)) < 0.02


def test_mc_totals_shift_by_p_cs():
    import numpy as np

    import scripts.fantacalcio.xi_advisor as xa
    xi = [{"nome": "Gk", "R": "P", "team": "Inter", "exp": 6.0, "sd": 0.01,
           "exp_voto": 6.0, "voto_sd": 0.01, "p_play": 1.0}] +          [{"nome": f"X{i}", "R": r, "team": "Inter", "exp": 6.0, "sd": 0.01,
           "exp_voto": 6.0, "voto_sd": 0.01, "p_play": 1.0}
          for i, r in enumerate("DDDCCCCAAA")]
    rng = np.random.default_rng(7)
    zc = {"Inter": rng.standard_normal(4000)}
    base = xa._side_totals({"xi": xi, "bench": [], "module": "3-4-3",
                            "p_cs": 0.0}, zc, np.random.default_rng(1), 4000)
    with_cs = xa._side_totals({"xi": xi, "bench": [], "module": "3-4-3",
                               "p_cs": 0.5}, zc, np.random.default_rng(1), 4000)
    delta = float(with_cs.mean() - base.mean())
    assert 0.4 < delta < 0.6      # ~ +p_cs * 1.0 on the mean


# ── module hysteresis (_sticky_module) ──────────────────────────────────


def _sticky_squad(weak_c=False):
    """Squad where 3-4-3 and 3-5-2 are near-tied unless weak_c starves the
    5th midfielder, making 3-5-2 clearly worse."""
    rows = [{"id": 1, "nome": "Gk", "R": "P", "team": "Inter", "level": 6.0,
             "voto": 6.0, "p_play": 1.0}]
    rows += [{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "Inter",
              "level": 6.0, "voto": 6.0, "p_play": 1.0} for i in range(4)]
    lvls = [6.5, 6.4, 6.3, 6.2, 2.0 if weak_c else 6.1]
    rows += [{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "Inter",
              "level": lv, "voto": 6.0, "p_play": 1.0}
             for i, lv in enumerate(lvls)]
    rows += [{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "Inter",
              "level": 6.15, "voto": 6.0, "p_play": 1.0} for i in range(3)]
    return rows


def _write_prev_advice(xa, tmp_path, monkeypatch, module, rnd=3):
    import json
    path = tmp_path / "xi_advice.json"
    path.write_text(json.dumps({"module": module, "round": rnd}))
    monkeypatch.setattr(xa, "ADVICE", path)


def test_sticky_module_holds_inside_margin(monkeypatch, tmp_path):
    import scripts.fantacalcio.xi_advisor as xa
    fixtures = {"Inter": {"opp": "Nessuno FC", "home": 1, "ts": 0}}
    squad = _sticky_squad()
    best = xa.advise(squad, fixtures, {}, {})
    held_from = "3-5-2" if best["module"] != "3-5-2" else "3-4-3"
    _write_prev_advice(xa, tmp_path, monkeypatch, held_from)
    adv = xa._sticky_module(best, squad, fixtures, {}, {}, 3)
    assert adv["module"] == held_from
    assert adv["module_held"]["over"] == best["module"]
    assert adv["module_held"]["gain_forgone"] < xa.STICKY_MODULE_MARGIN


def test_sticky_module_switches_on_real_gap(monkeypatch, tmp_path):
    """TRUE POSITIVE: a held module a full 4 points worse must be dropped."""
    import scripts.fantacalcio.xi_advisor as xa
    fixtures = {"Inter": {"opp": "Nessuno FC", "home": 1, "ts": 0}}
    squad = _sticky_squad(weak_c=True)          # 5th C is a 2.0 stub
    best = xa.advise(squad, fixtures, {}, {})
    assert best["module"] != "3-5-2"            # precondition: gap is real
    _write_prev_advice(xa, tmp_path, monkeypatch, "3-5-2")
    adv = xa._sticky_module(best, squad, fixtures, {}, {}, 3)
    assert adv["module"] == best["module"]
    assert "module_held" not in adv


def test_sticky_module_ignores_other_rounds(monkeypatch, tmp_path):
    import scripts.fantacalcio.xi_advisor as xa
    fixtures = {"Inter": {"opp": "Nessuno FC", "home": 1, "ts": 0}}
    squad = _sticky_squad()
    best = xa.advise(squad, fixtures, {}, {})
    other = "3-5-2" if best["module"] != "3-5-2" else "3-4-3"
    _write_prev_advice(xa, tmp_path, monkeypatch, other, rnd=2)
    adv = xa._sticky_module(best, squad, fixtures, {}, {}, 3)
    assert adv["module"] == best["module"]      # new round chooses freely


# ── pre-lock alert pieces (percentages on top, p_win trigger) ───────────


def test_p_win_moves_threshold():
    from scripts.fantacalcio.lineup_check import _p_win_moves
    prev = {"Coppa Del Nonno": 0.36, "Hunger Games": 0.36}
    # 6pp move fires, 2pp stays silent, a comp with no baseline never fires
    out = _p_win_moves(prev, {"Coppa Del Nonno": 0.42,
                              "Hunger Games": 0.38, "Nuova": 0.10})
    assert out == ["Coppa Del Nonno: P(vittoria) 36% → 42%"]
    assert _p_win_moves({}, {"Coppa Del Nonno": 0.99}) == []


def test_vs_block_shows_ko_percent():
    from scripts.fantacalcio.tracker import _vs_block
    riv = {
        "me": {"module": "3-4-3"},
        "next_opponents": [
            {"competition": "Coppa Del Nonno", "opponent": "Munnezz FC"}],
        "rivals": [{"team": "Munnezz FC", "module": "4-4-2",
                    "module_src": "stimato", "total": 63.0,
                    "p_win": 0.36, "p_draw": 0.30, "alt": None}],
    }
    txt, tg, _sig = _vs_block(riv)
    assert "P(vittoria) 36%" in txt and "pari 30%" in txt and "ko 34%" in txt
    assert "ko 34%" in tg


def test_render_xi_leads_with_percentages():
    from scripts.fantacalcio.tracker import render_xi
    adv = {"round": 3, "module": "3-4-3", "total": 63.2, "modifier": 0.0,
           "xi": [{"R": "P", "nome": "Gk", "team": "Inter", "home": 1,
                   "opp": "Napoli"}],
           "bench": [], "unavailable": [], "tribuna": []}
    riv = {
        "me": {"module": "3-4-3"},
        "next_opponents": [
            {"competition": "Coppa Del Nonno", "opponent": "Munnezz FC"}],
        "rivals": [{"team": "Munnezz FC", "module": "4-4-2",
                    "module_src": "stimato", "total": 63.0,
                    "p_win": 0.36, "p_draw": 0.30, "alt": None}],
    }
    msg, tg = render_xi(adv, riv)
    # the W/D/KO line is the FIRST thing in both renders
    assert msg.index("P(vittoria)") < msg.index("Giornata 3")
    assert tg.index("P(vittoria)") < tg.index("Formazione giornata")


# ── opponent-screenshot reminder (pre-lock, once per round) ─────────────


def test_screenshot_reminder_gating():
    from scripts.fantacalcio.lineup_check import _screenshot_reminder_due
    adv = {"round": 3, "first_kickoff": 10_000.0,
           "next_opponents": [
               {"competition": "CDN", "opponent": "Munnezz FC"},
               {"competition": "HG", "opponent": "Munnezz FC"}]}
    # in window, no screenshot for round 3 -> due, opponent deduped
    skip, missing = _screenshot_reminder_due(adv, {}, {}, 9_000.0)
    assert skip is None and missing == ["Munnezz FC"]
    # screenshot for THIS round already in -> silent
    skip, _ = _screenshot_reminder_due(
        adv, {"Munnezz FC": {"3": "4-4-2"}}, {}, 9_000.0)
    assert skip == "screenshots already in"
    # an OLD round's screenshot does not count for round 3
    skip, missing = _screenshot_reminder_due(
        adv, {"Munnezz FC": {"2": "4-4-2"}}, {}, 9_000.0)
    assert skip is None and missing == ["Munnezz FC"]
    # latch: reminded once this round -> silent
    skip, _ = _screenshot_reminder_due(adv, {}, {"shot_reminder": 3}, 9_000.0)
    assert skip == "already reminded this round"
    # outside the window / after lock -> silent
    assert _screenshot_reminder_due(adv, {}, {}, 100.0)[0] \
        == "outside reminder window"
    assert _screenshot_reminder_due(adv, {}, {}, 10_001.0)[0] \
        == "formation locked"


def test_benched_player_vote_still_updates_his_level(tmp_path, monkeypatch):
    """A roster player who PLAYED but sat on my bench must still feed his live
    level and appearance count. The broken version built per_player from the
    settable XI only, so a benched player stayed on his auction prior forever
    (never picked because never seen, never seen because never picked)."""
    import json

    import scripts.fantacalcio.tracker as tr

    players, pid = [], 1
    for role, n, proj in (("P", 1, 80.0), ("D", 4, 60.0),
                          ("C", 5, 50.0), ("A", 4, 70.0)):
        for i in range(n):
            players.append({"id": pid, "nome": f"{role}{i}", "R": role,
                            "team": "X", "mv_hat": 6.0, "season_points": proj})
            pid += 1
    bench_pid = pid
    players.append({"id": bench_pid, "nome": "Panchinaro", "R": "C",
                    "team": "X", "mv_hat": 6.0, "season_points": 0.0})

    board = {"settings": {"budget": 500,
                          "mod_table": [[6.0, 1], [6.5, 3], [7.0, 6], [7.5, 9]],
                          "mod_office": [5.0, 4.5, 4.5]},
             "players": players, "squad": []}
    team = {"roster": [{"id": p["id"], "paid": 1} for p in players]}
    bp, tp = tmp_path / "board.json", tmp_path / "team.json"
    bp.write_text(json.dumps(board))
    tp.write_text(json.dumps(team))

    votes = pd.DataFrame([{"pid": p["id"], "voto": 6.0, "fantavoto": 6.0,
                           "bonus": 0.0, "cards": 0.0, "played": True,
                           "gs": 0 if p["R"] == "P" else None}
                          for p in players])
    votes.loc[votes.pid == bench_pid, ["voto", "fantavoto", "bonus"]] \
        = [7.5, 10.5, 3.0]

    monkeypatch.setattr(tr, "BOARD", bp)
    monkeypatch.setattr(tr, "TEAM", tp)
    monkeypatch.setattr(tr, "played_rounds", lambda season, refresh=False: [1])
    monkeypatch.setattr(tr, "fetch_round", lambda season, rnd: votes)

    out = tr.build()
    # True positive precondition: he genuinely sat out the settable XI.
    fielded = {e["id"] for e in out["rounds"][0]["settable"]["xi"]}
    assert bench_pid not in fielded
    agg = {p["nome"]: p for p in out["players"]}
    assert "Panchinaro" in agg, "benched player's vote never reached the aggregate"
    row = agg["Panchinaro"]
    assert row["n_rounds"] == 1
    assert row["live_level"] > row["prior_level"]
    assert row["starts"] == 0 and row["points"] == 0.0


def test_vs_block_renders_module_grid_with_diffs_vs_advice_xi():
    """The push shows every formation's win% and who swaps in/out vs the
    XI actually recommended in the same message."""
    from scripts.fantacalcio.tracker import _vs_block

    grid = [{"module": "3-4-3", "p_win": 0.37, "p_draw": 0.29, "p_loss": 0.34,
             "e_pts": 1.40, "exp_total": 70.0, "xi": ["A", "B", "Pellegrino M."]},
            {"module": "3-5-2", "p_win": 0.36, "p_draw": 0.31, "p_loss": 0.33,
             "e_pts": 1.39, "exp_total": 69.8, "xi": ["A", "B", "Anguissa"]}]
    riv = {"next_opponents": [{"competition": "Coppa", "opponent": "Munnezz FC"}],
           "rivals": [{"team": "Munnezz FC", "module": "4-4-2",
                       "module_src": "osservato", "total": 69.7,
                       "p_win": 0.37, "p_draw": 0.29, "alt": None,
                       "module_grid": grid}],
           "me": {"module": "3-4-3"}}
    adv = {"module": "3-4-3",
           "xi": [{"nome": "A"}, {"nome": "B"}, {"nome": "Pellegrino M."}]}

    txt, tg, sig = _vs_block(riv, adv)
    assert "Moduli contro Munnezz FC" in txt and "Moduli contro" in tg
    assert "3-4-3 37% ⭐" in txt                      # recommended, no diff
    assert "3-5-2 36% — dentro Anguissa, fuori Pellegrino M." in txt
    assert "<b>36%</b>" in tg
    # the grid must NOT ride the push-latch signature (MC decimals re-pushing)
    assert "module_grid" not in str(sig) and "37" not in str(sig)

    # no adv riding along (bot /sfide): diffs fall back to the grid top row
    txt2, _, _ = _vs_block(riv, None)
    assert "3-5-2 36% — dentro Anguissa, fuori Pellegrino M." in txt2

    # no grid on the rival row: block renders exactly as before
    riv["rivals"][0].pop("module_grid")
    txt3, tg3, _ = _vs_block(riv, adv)
    assert "Moduli" not in txt3 and "Moduli" not in tg3


def test_risky_high_ceiling_starter_displaces_the_safe_pick():
    """Start-risky-cover-safe: a 0.5-p_play spare whose ceiling is far above
    the safe man's must START, with the safe man covering from the bench —
    the objective prices the recovery, the greedy ranking alone benches him
    (the Douvikas case, measured +2.5pp win). Margin-gated: a near-tie spare
    must NOT displace the safe pick, so feed jitter cannot flip the XI."""
    squad = [
        {"id": 1, "nome": "GK", "R": "P", "team": "Roma", "level": 6.1,
         "voto": 6.2},
        *[{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "Roma",
           "level": 6.0, "voto": 6.1} for i in range(4)],
        *[{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "Lecce",
           "level": 6.3, "voto": 6.2} for i in range(3)],
        *[{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "Lecce",
           "level": 6.8, "voto": 6.3} for i in range(2)],
        {"id": 97, "nome": "Safe", "R": "A", "team": "Roma",
         "level": 6.3, "voto": 6.2, "p_play": 0.70},
        {"id": 98, "nome": "Risky", "R": "A", "team": "Roma",
         "level": 7.8, "voto": 6.8, "p_play": 0.53},
    ]
    for p in squad:
        p.setdefault("p_play", 0.93)
    adv = advise(squad, FIX, ELO, {})
    r = next(x for x in adv["xi"] + adv["bench"] if x["nome"] == "Risky")
    s = next(x for x in adv["xi"] + adv["bench"] if x["nome"] == "Safe")
    # true-positive precondition: greedy exp_slot really ranks Safe above
    # Risky for the contested third slot, so pure top-N benches Risky
    assert s["exp_slot"] > r["exp_slot"]
    assert r in adv["xi"], "risky ceiling must start"
    # whoever sits, the cover must be a SAFE man (the objective may bench
    # Safe or a certain starter -- both valid; benching the ceiling is not)
    benched_a = [x for x in adv["bench"] if x["R"] == "A"]
    assert benched_a and all(x["p_play"] >= 0.70 for x in benched_a)

    # margin gate: a spare whose swap-in gain is real but under the margin
    # stays benched (greedy exp_slot ranks him last, the recovery arithmetic
    # nets him ~+0.09 -- feed jitter territory, must not churn the XI)
    tepid = {"id": 96, "nome": "Tepid", "R": "A", "team": "Roma",
             "level": 6.77, "voto": 6.3, "p_play": 0.60}
    squad2 = _sq([tepid])
    for p in squad2:
        p.setdefault("p_play", 0.93)
    adv2 = advise(squad2, FIX, ELO, {})
    t = next(x for x in adv2["xi"] + adv2["bench"] if x["nome"] == "Tepid")
    assert t["exp_slot"] < min(x["exp_slot"] for x in adv2["xi"]
                               if x["R"] == "A")   # greedy ranks him below XI
    assert t in adv2["bench"], "sub-margin gain must not churn the XI"


def test_round_probe_throttle_degrades_instead_of_killing_the_build(monkeypatch):
    """A transient connect error while probing the round AFTER the known-played
    ones stops the scan (stale-but-correct); the same error with zero rounds
    collected still raises — building from nothing would silently reset every
    level to its prior."""
    from curl_cffi import requests as rq

    import scripts.fantacalcio.live_scores as ls

    def flaky(season, rnd, refresh=False):
        if rnd >= 3:
            raise rq.exceptions.RequestException("curl 7")
        return object()   # played round sentinel

    monkeypatch.setattr(ls, "fetch_round", flaky)
    assert ls.played_rounds("2026-27") == [1, 2]

    def dead(season, rnd, refresh=False):
        raise rq.exceptions.RequestException("curl 7")

    monkeypatch.setattr(ls, "fetch_round", dead)
    with pytest.raises(rq.exceptions.RequestException):
        ls.played_rounds("2026-27")


def test_hill_climb_never_starts_a_sub_30pct_player():
    """The free-option exploit: a 0.10-p_play spare with a huge (prior-based)
    exp 'costs nothing' to start because the benched near-certain starter
    recovers the slot — pushed 'dentro Pessina Mas. (p 0.05)' live on
    2026-09-04. The p_play floor keeps him benched no matter the arithmetic."""
    squad = [
        {"id": 1, "nome": "GK", "R": "P", "team": "Roma", "level": 6.1,
         "voto": 6.2},
        *[{"id": 10 + i, "nome": f"D{i}", "R": "D", "team": "Roma",
           "level": 6.0, "voto": 6.1} for i in range(4)],
        *[{"id": 20 + i, "nome": f"C{i}", "R": "C", "team": "Lecce",
           "level": 6.3, "voto": 6.2} for i in range(3)],
        *[{"id": 30 + i, "nome": f"A{i}", "R": "A", "team": "Lecce",
           "level": 6.5, "voto": 6.3} for i in range(3)],
        {"id": 95, "nome": "Lottery", "R": "A", "team": "Roma",
         "level": 9.0, "voto": 7.0, "p_play": 0.10},
    ]
    for p in squad:
        p.setdefault("p_play", 0.93)
    adv = advise(squad, FIX, ELO, {})
    lot = next(x for x in adv["xi"] + adv["bench"] if x["nome"] == "Lottery")
    assert lot in adv["bench"], "sub-30% player must never be started"
    # and the same under the underdog risk tilt (where it actually fired)
    adv_t = advise(squad, FIX, ELO, {}, risk_lambda=0.6)
    lot_t = next(x for x in adv_t["xi"] + adv_t["bench"] if x["nome"] == "Lottery")
    assert lot_t in adv_t["bench"]


def test_post_lock_snapshot_freezes_instead_of_overwriting(tmp_path, monkeypatch):
    """Once the round's stored first kickoff has passed, a rebuild whose
    advice rolled first_kickoff to the next remaining fixture must FREEZE
    the stored forecast — not replace it (paid 2026-09-04: the pre-lock
    3-5-2 snapshot was clobbered by a post-lock 4-4-2)."""
    import json

    import scripts.fantacalcio.pred_ledger as pl2

    led_path = tmp_path / "pred_ledger.json"
    monkeypatch.setattr(pl2, "LEDGER", led_path)
    lock = 1_000_000.0
    adv1 = {"round": 3, "first_kickoff": lock, "module": "3-5-2",
            "total": 60.0, "exp_total": 70.0, "modifier": 0.0,
            "xi": [{"id": 1, "nome": "A", "R": "A", "team": "X", "exp": 6.0,
                    "exp_slot": 5.5, "p_play": 0.9}],
            "bench": [], "tribuna": [], "unavailable": []}
    assert "skipped" not in pl2.snapshot(adv1, now_ts=lock - 3600)
    adv2 = dict(adv1, module="4-4-2", first_kickoff=lock + 90_000)
    out = pl2.snapshot(adv2, now_ts=lock + 7200)   # post-lock rebuild
    assert out == "frozen"
    led = json.loads(led_path.read_text())
    r3 = led["rounds"]["3"]
    assert r3["module"] == "3-5-2"                 # forecast NOT replaced
    assert r3["first_kickoff"] == lock
    assert r3["frozen_at"]
    # and a second post-lock call changes nothing further
    assert pl2.snapshot(adv2, now_ts=lock + 9000) == "skipped-post-kickoff"


# ---------------------------------------------------------------------------
# Mid-round advice freeze (2026-09-04): once the round locks, advice rebuilds
# must serve the frozen ledger forecast, never re-optimize on the fixtures
# still to play (which dropped Douvikas as "no fixture this round").
from pathlib import Path as _Path  # noqa: E402



def _frozen_r3_entry(lock=1_000_000.0):
    return {
        "snapshot_at": "s", "first_kickoff": lock,
        "frozen_at": "2026-09-04T21:39:55+00:00", "reconciled_at": None,
        "module": "3-5-2", "predicted_total": 60.27,
        "predicted_exp_total": 70.29, "modifier": 0.0,
        "players": [
            {"id": 1, "nome": "Skorupski", "R": "P", "team": "Bologna",
             "slot": "xi", "opp": "Sassuolo", "home": 1, "p_play": 0.93,
             "exp": 6.6, "exp_voto": 6.2},
            {"id": 2, "nome": "Douvikas", "R": "A", "team": "Como",
             "slot": "xi", "opp": "Genoa", "home": 0, "p_play": 0.53,
             "exp": 6.9, "exp_voto": 6.1},
            {"id": 3, "nome": "Pessina Mas.", "R": "P", "team": "Monza",
             "slot": "bench", "opp": "Parma", "home": 0, "p_play": 0.05,
             "exp": 6.0, "exp_voto": 6.0},
            {"id": 4, "nome": "Ghost", "R": "C", "team": "Lecce",
             "slot": "out", "opp": "Cagliari", "home": 0, "p_play": 0.0,
             "exp": None, "exp_voto": None},
        ],
    }


def test_build_advice_serves_frozen_forecast_mid_round(monkeypatch):
    monkeypatch.setattr(xa, "_next_fixtures", lambda: ({}, 3))
    ent = _frozen_r3_entry()
    monkeypatch.setattr(xa, "frozen_entry",
                        lambda rnd: ent if rnd == 3 else None)
    adv = xa.build_advice()
    assert adv["locked"] is True and adv["source"] == "frozen"
    assert adv["module"] == "3-5-2"
    assert [p["nome"] for p in adv["xi"]] == ["Skorupski", "Douvikas"]
    assert adv["first_kickoff"] == 1_000_000.0     # ORIGINAL lock, not rolled
    assert adv["xi"][1]["exp_slot"] == round(0.53 * 6.9, 2)
    assert adv["unavailable"][0]["why"]            # render never sees None


def test_build_advice_unfrozen_round_takes_the_live_path(monkeypatch):
    """True-positive guard: without a frozen entry the live path runs — proven
    by it hitting the poisoned BOARD read, which the frozen path never touches."""
    monkeypatch.setattr(xa, "_next_fixtures", lambda: ({}, 3))
    monkeypatch.setattr(xa, "frozen_entry", lambda rnd: None)
    monkeypatch.setattr(xa, "BOARD", _Path("/nonexistent/board.json"))
    with pytest.raises(OSError):
        xa.build_advice()


def test_frozen_advice_renders_locked_line():
    from scripts.fantacalcio.tracker import render_xi
    adv = xa._frozen_advice(_frozen_r3_entry(), 3)
    msg, tg = render_xi(adv)
    assert "🔒" in tg and "3-5-2" in tg
    assert "Douvikas" in msg


# ---------------------------------------------------------------------------
# Calibration flywheel write-back: exp_bias aggregation + advise application.


def test_exp_bias_shrinks_caps_and_skips_unreconciled(monkeypatch, tmp_path):
    import json

    import scripts.fantacalcio.pred_ledger as pl3

    led = {"rounds": {
        "1": {"reconciled_at": "x", "players":
              [{"R": "A", "err_fv": 1.0}] * 30},
        "2": {"reconciled_at": "x", "players":
              [{"R": "P", "err_fv": 5.0}] * 600},
        "3": {"reconciled_at": None, "players":       # in play — ignored
              [{"R": "A", "err_fv": -9.0}] * 50},
    }}
    path = tmp_path / "led.json"
    path.write_text(json.dumps(led))
    monkeypatch.setattr(pl3, "LEDGER", path)
    eb = pl3.exp_bias()
    assert eb["A"]["n"] == 30
    assert eb["A"]["corr"] == round(30 / 90 * 1.0, 3)   # shrunk n/(n+60)
    assert eb["P"]["corr"] == 0.5                       # capped
    assert set(eb) == {"A", "P"}                        # round 3 never counted


def test_exp_bias_correction_moves_advise_exp_by_role(monkeypatch):
    squad = _sq()
    for p in squad:
        p.setdefault("p_play", 0.9)
    base = advise([dict(p) for p in squad], FIX, ELO, {})
    biased_rows = [dict(p) for p in squad]
    monkeypatch.setattr(xa, "ledger_exp_bias",
                        lambda: {"A": {"n": 30, "bias": 1.0, "corr": 0.33}})
    xa._apply_exp_bias(biased_rows)
    adv = advise(biased_rows, FIX, ELO, {})
    a_base = next(x for x in base["xi"] if x["nome"] == "A0")
    a_new = next(x for x in adv["xi"] if x["nome"] == "A0")
    gk_base = next(x for x in base["xi"] if x["R"] == "P")
    gk_new = next(x for x in adv["xi"] if x["R"] == "P")
    assert a_new["exp"] == round(a_base["exp"] + 0.33, 2)   # corrected role
    assert gk_new["exp"] == gk_base["exp"]                  # untouched role


# ---------------------------------------------------------------------------
# Player rate priors (T3/T4): era filter, watermark cache, tilt application.
import scripts.fantacalcio.player_rates as pr  # noqa: E402


def _rates_frame():
    import pandas as pd
    rows = []
    # pre-era row that must be EXCLUDED (would deflate the prior 4x)
    rows.append(dict(date="2019-01-01", player_name="Bomber", minutes=90,
                     xg=0.0, goals=0, assists=0))
    for _ in range(20):   # era: hot striker, 0.5 xg / 90'
        rows.append(dict(date="2024-01-01", player_name="Bomber", minutes=90,
                         xg=0.5, goals=1, assists=0))
    for _ in range(20):   # era: NaN xg == no shots (verified repo fact)
        rows.append(dict(date="2024-01-01", player_name="Wall", minutes=90,
                         xg=float("nan"), goals=0, assists=0))
    return pd.DataFrame(rows)


def test_player_rates_era_filter_shrink_and_fit():
    out = pr._build(_rates_frame())
    b = out["players"]["Bomber"]
    # 20 era matches only: (20*0.5 + mean*10) / (1800+900) * 90 — the pre-era
    # zero row must not enter, so xg90 sits well above the diluted value.
    assert b["n_app"] == 20            # pre-era appearance not counted
    assert 0.30 < b["xg90"] < 0.50     # shrunk toward league mean, not 0
    assert out["players"]["Wall"]["xg90"] < b["xg90"]
    assert 0.2 <= out["c_goal"] <= 5.0


def test_player_rates_cache_watermark_idempotent(monkeypatch, tmp_path):
    import pandas as pd
    src = tmp_path / "pms.parquet"
    _rates_frame().to_parquet(src)
    monkeypatch.setattr(pr, "SOURCE", src)
    monkeypatch.setattr(pr, "CACHE", tmp_path / "rates.json")
    calls = {"n": 0}
    real = pd.read_parquet

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(pd, "read_parquet", counting)
    r1 = pr.load_rates()
    r2 = pr.load_rates()          # second call must serve the cache
    assert calls["n"] == 1
    assert r1["players"] == r2["players"]
    src.touch()                   # source moved -> rebuild
    pr.load_rates()
    assert calls["n"] == 2


def test_apply_rates_tilt_shrinks_with_history_and_respects_market(monkeypatch):
    fake = {"rates": {"c_goal": 1.0, "c_assist": 1.0},
            "means": {"A": (0.10, 0.05)},
            "items": [{"nome": "Nuovo", "xg90": 0.45, "ast90": 0.10,
                       "min_pa": 90.0, "n_app": 30},
                      {"nome": "Vecchio", "xg90": 0.45, "ast90": 0.10,
                       "min_pa": 90.0, "n_app": 30},
                      {"nome": "Prezzato", "xg90": 0.45, "ast90": 0.10,
                       "min_pa": 90.0, "n_app": 30}]}
    monkeypatch.setattr(xa, "_RATES_CTX", fake)
    rows = [{"nome": "Nuovo", "R": "A", "n_level": 0},
            {"nome": "Vecchio", "R": "A", "n_level": 40},
            {"nome": "Prezzato", "R": "A", "n_level": 0,
             "scorer_edge": 0.2, "lam_mkt": 0.60}]
    xa._apply_rates(rows)
    nuovo, vecchio, prezzato = rows
    assert nuovo["p_goal"] == round(1 - __import__("math").exp(-0.45), 3)
    # identical rates: the thin-history player carries the bigger tilt
    assert nuovo["rate_tilt"] > vecchio["rate_tilt"] > 0
    assert nuovo["rate_tilt"] <= xa.RATE_CAP
    # market-priced: p_goal comes from lam_mkt, and NO tilt on top of the edge
    assert prezzato["p_goal"] == round(1 - __import__("math").exp(-0.60), 3)
    assert "rate_tilt" not in prezzato


def test_advise_adds_rate_tilt_only_without_market_edge():
    squad = _sq()
    for p in squad:
        p.setdefault("p_play", 0.9)
    base = advise([dict(p) for p in squad], FIX, ELO, {})
    tilted = [dict(p) for p in squad]
    for p in tilted:
        if p["nome"] == "A0":
            p["rate_tilt"] = 0.25
        if p["nome"] == "A1":
            p["rate_tilt"] = 0.25
            p["scorer_edge"] = 0.10       # market wins: tilt must be ignored
    adv = advise(tilted, FIX, ELO, {})
    g = {x["nome"]: x for x in adv["xi"] + adv["bench"]}
    b = {x["nome"]: x for x in base["xi"] + base["bench"]}
    assert g["A0"]["exp"] == round(b["A0"]["exp"] + 0.25, 2)
    assert g["A1"]["exp"] == round(b["A1"]["exp"] + 0.10, 2)   # edge only


# ---------------------------------------------------------------------------
# Hub -> fanta round context (T7).


def test_round_context_joins_hub_cards_and_my_exposure(monkeypatch, tmp_path):
    import json
    fixtures = [
        {"roundInfo": {"round": 7}, "startTimestamp": 2000,
         "homeTeam": {"name": "Inter"}, "awayTeam": {"name": "Napoli"}},
        {"roundInfo": {"round": 7}, "startTimestamp": 1000,
         "homeTeam": {"name": "Genoa"}, "awayTeam": {"name": "Como"}},
        {"roundInfo": {"round": 8}, "startTimestamp": 3000,   # other round: out
         "homeTeam": {"name": "Roma"}, "awayTeam": {"name": "Lazio"}},
    ]
    fxp = tmp_path / "fx.json"
    fxp.write_text(json.dumps(fixtures))
    monkeypatch.setattr(xa, "_fixtures_path", lambda: fxp)
    adv = {"round": 7,
           "xi": [{"nome": "Douvikas", "team": "Como"}],
           "bench": [{"nome": "Dimarco", "team": "Inter"}]}
    ap = tmp_path / "advice.json"
    ap.write_text(json.dumps(adv))
    monkeypatch.setattr(xa, "ADVICE", ap)
    preds = {"predictions": [
        {"league": "serie_a", "home_team": "Genoa", "away_team": "Como",
         "betting_probabilities": {"home": 0.12, "draw": 0.30, "away": 0.58},
         "home_xg": 0.9, "away_xg": 1.8, "confidence": 0.58,
         "market_implied": {"home": 0.17}},
        {"league": "premier_league", "home_team": "Inter",   # foreign league:
         "away_team": "Napoli",                              # must be ignored
         "betting_probabilities": {"home": 0.9, "draw": 0.05, "away": 0.05}},
    ]}
    pp = tmp_path / "preds.json"
    pp.write_text(json.dumps(preds))
    monkeypatch.setattr(xa, "HUB_PREDICTIONS", pp)
    outp = tmp_path / "ctx.json"
    monkeypatch.setattr(xa, "ROUND_CONTEXT", outp)
    ctx = xa.build_round_context()
    assert ctx["round"] == 7 and len(ctx["fixtures"]) == 2
    first, second = ctx["fixtures"]
    assert first["home"] == "Genoa"                    # sorted by kickoff
    assert first["hub"]["p_away"] == 0.58 and first["hub"]["market"] is True
    assert [m["nome"] for m in first["mine"]] == ["Douvikas"]
    assert second["hub"] is None                       # EPL row never leaks in
    assert [m["nome"] for m in second["mine"]] == ["Dimarco"]
    assert json.loads(outp.read_text())["round"] == 7  # persisted atomically


def test_selection_reasons_annotated():
    """Every non-obvious selection carries a 'why': the risky start names the
    mechanism, the bench names who beat him and on what."""
    squad = _sq()
    for p in squad:
        p.setdefault("p_play", 0.9)
    spare = {"id": 77, "nome": "Spare", "R": "A", "team": "Lecce",
             "level": 6.2, "voto": 6.1, "p_play": 0.85}
    adv = advise(squad + [spare], FIX, ELO, {})
    sp = next(x for x in adv["bench"] if x["nome"] == "Spare")
    assert "panchina:" in sp["why"] and "A" in sp["why"]
    # no-fixture note must survive untouched
    ghost = {"id": 88, "nome": "Ghost", "R": "C", "team": "Sassuolo",
             "level": 7.0, "voto": 6.5, "p_play": 0.9}
    adv2 = advise(squad + [ghost], FIX, ELO, {})
    g = next(x for x in adv2["unavailable"] if x["nome"] == "Ghost")
    assert g["why"] == "no fixture this round"


# ---- one formation per giornata (the pin) ----------------------------------
# Nicola 2026-09-04: "give me just one, and that one remains for the whole 3
# or 4 days". A pinned XI is re-priced, never re-optimized; only a starter
# who can no longer play (p_play < PIN_FORCE_OUT_P, out, no fixture) is
# replaced, and the swap is named.


def _pin_of(adv):
    return {"xi": [x["id"] for x in adv["xi"]],
            "bench": [x["id"] for x in adv["bench"]],
            "risky": adv.get("risky") or [], "module": adv["module"]}


def test_pinned_xi_holds_against_a_better_alternative():
    squad = _full_squad()
    free = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)])
    pin = _pin_of(free)
    # deliberately worse pin: the worst defender (D7) in for the 4th-best (D3)
    d_best = [x["id"] for x in free["xi"] if x["R"] == "D"]
    assert 17 not in d_best
    pin["xi"] = [i if i != d_best[-1] else 17 for i in pin["xi"]]
    held = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)], pinned=pin)
    ids = {x["id"] for x in held["xi"]}
    assert 17 in ids and d_best[-1] not in ids
    assert held["exp_total"] < free["exp_total"]          # re-priced honestly
    assert held["risky"] == []


def test_pinned_starter_below_force_out_threshold_is_replaced():
    from scripts.fantacalcio.xi_advisor import PIN_FORCE_OUT_P, _pin_swaps
    squad = _full_squad()
    free = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)])
    pin = _pin_of(free)
    d_ids = [x["id"] for x in free["xi"] if x["R"] == "D"]
    victim = d_ids[0]
    # a probabili "panchina" listing (0.15) is below the threshold: forced out
    for p in squad:
        if p["id"] == victim:
            p["p_play"] = PIN_FORCE_OUT_P - 0.05
            p["p_play_src"] = "probabili"
    held = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)], pinned=pin)
    ids = [x["id"] for x in held["xi"]]
    assert victim not in ids
    # the other three pinned defenders stayed; the fill is the best spare D
    assert all(i in ids for i in d_ids[1:])
    spare = next(x for x in held["xi"] if x["R"] == "D" and x["id"] not in d_ids)
    assert spare["id"] == 14                                # D4, next by exp
    swaps = _pin_swaps({**pin, "xi_names": {}}, held)
    assert swaps == [{"out": "D0", "in": "D4", "why": "p gioco 15% (probabili)"}]
    assert spare["why"].startswith("dentro al posto di D0")
    # a ballottaggio at 0.5 is NOT a forced change — that is the churn the pin exists to stop
    for p in squad:
        if p["id"] == victim:
            p["p_play"] = 0.5
    again = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)], pinned=pin)
    assert victim in [x["id"] for x in again["xi"]]


def test_pinned_bench_keeps_membership_and_order_and_refills_only_gaps():
    squad = _full_squad()
    free = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)])
    pin = _pin_of(free)
    # reverse the pinned defender chain: order must be honoured, not re-sorted
    d_chain = [i for i in pin["bench"] if 10 <= i < 20]
    pin["bench"] = [i for i in pin["bench"] if i not in d_chain] + d_chain[::-1]
    held = advise(squad, FIX, ELO, {}, modules=[(4, 3, 3)], pinned=pin)
    assert [x["id"] for x in held["bench"] if x["R"] == "D"] == d_chain[::-1]
    # an injured bench man vacates his slot; only that slot is refilled
    out = {d_chain[0]: "knee"}
    held2 = advise(squad, FIX, ELO, out, modules=[(4, 3, 3)], pinned=pin)
    d2 = [x["id"] for x in held2["bench"] if x["R"] == "D"]
    assert d_chain[0] not in d2 and len(d2) == 3
    assert d2[:2] == [i for i in d_chain[::-1] if i != d_chain[0]]


def test_pin_phase_lifecycle():
    from scripts.fantacalcio.xi_advisor import PIN_WINDOW_H, _pin_phase
    kick = 1_800_000_000.0
    far, near = kick - (PIN_WINDOW_H + 1) * 3600, kick - (PIN_WINDOW_H - 1) * 3600
    assert _pin_phase(None, 4, kick, far) == "provisional"
    assert _pin_phase(None, 4, kick, near) == "pin"
    held = {"round": 4, "xi": [1, 2], "module": "4-3-3"}
    assert _pin_phase(held, 4, kick, near) == "held"
    assert _pin_phase(held, 4, kick, far) == "held"       # a pin never un-pins
    assert _pin_phase(held, 5, kick, near) == "pin"       # new round, new pin
    assert _pin_phase(held, 5, kick, far) == "provisional"
    assert _pin_phase(held, 4, kick, far, repin=True) == "pin"
    assert _pin_phase(None, None, None, near) == "provisional"


def test_pinned_module_that_cannot_be_filled_returns_none():
    from scripts.fantacalcio.xi_advisor import _pinned_advice
    squad = _sq()                                          # 4D only
    pin = {"module": "5-3-2", "xi": [], "bench": []}
    assert _pinned_advice(pin, squad, FIX, ELO, {}) is None
    assert _pinned_advice({"module": "junk"}, squad, FIX, ELO, {}) is None


# ---------------------------------------------------------------------------
# The season is the calendar's (2026-12-06). It was the literal "2026-27" in
# the tracker and the forecast ledger: from August 2027 the tracker would have
# scored last season's rounds again, and the ledger (keyed by round number)
# would have refused every round it already held and handed the advisor last
# year's eleven as the forecast in play.
# ---------------------------------------------------------------------------

import json  # noqa: E402

import scripts.fantacalcio.live_scores as ls_season  # noqa: E402


def _season(monkeypatch, season):
    monkeypatch.setattr(ls_season, "get_current_season", lambda: season)


def test_the_fantacalcio_season_is_the_one_being_played(monkeypatch):
    _season(monkeypatch, "2027-2028")
    assert ls_season.fanta_season() == "2027-28"
    _season(monkeypatch, "2099-2100")
    assert ls_season.fanta_season() == "2099-00"


def test_the_tracker_scores_the_season_being_played_when_told_none(monkeypatch, tmp_path):
    import scripts.fantacalcio.tracker as tr

    _season(monkeypatch, "2027-2028")
    voti = tmp_path / "data" / "fantacalcio" / "voti"
    voti.mkdir(parents=True)
    monkeypatch.setattr(tr, "ROOT", tmp_path)
    for tag, cards in (("2026_27", 1), ("2027_28", 0)):
        pd.DataFrame({"pid": [7], "cards": [cards], "played": [True]}).to_parquet(
            voti / f"round_{tag}_01.parquet", index=False
        )
    seen: list[str] = []
    real = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda f, **k: seen.append(_Path(f).name) or real(f, **k))
    tr.discipline_status()
    assert seen == ["round_2027_28_01.parquet"], "last season's cards are not this season's"


def test_a_ledger_of_another_season_is_not_this_seasons(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    _season(monkeypatch, "2026-2027")
    assert pl.snapshot(_adv(60.0), now_ts=KICK - 1000) == "updated"
    assert pl.snapshot(_adv(60.0), now_ts=KICK + 10) == "frozen"
    assert pl.frozen_entry(3) is not None

    # the next season: round 3 comes round again, a year later
    _season(monkeypatch, "2027-2028")
    assert pl._load() == {"season": "2027-28", "rounds": {}}
    assert pl.frozen_entry(3) is None, "last year's eleven is not the forecast in play"
    assert pl.exp_bias() == {}
    later = KICK + 365 * 86400
    adv = dict(_adv(64.0), first_kickoff=later)
    assert pl.snapshot(adv, now_ts=later - 1000) == "updated", "the round was refused: its number was on file"
    led = json.loads((tmp_path / "pred_ledger.json").read_text())
    assert led["season"] == "2027-28" and led["rounds"]["3"]["predicted_total"] == 64.0
    # last season's record is kept, under its own name
    kept = json.loads((tmp_path / "archive" / "pred_ledger_2026_27.json").read_text())
    assert kept["season"] == "2026-27" and kept["rounds"]["3"]["frozen_at"]
    assert pl._round_parquet(3).name == "round_2027_28_03.parquet"


def test_a_ledger_that_names_no_season_is_read_as_it_always_was(monkeypatch, tmp_path):
    _patch(monkeypatch, tmp_path)
    _season(monkeypatch, "2026-2027")
    (tmp_path / "pred_ledger.json").write_text(json.dumps({"rounds": {"1": {"reconciled_at": None}}}))
    assert list(pl._load()["rounds"]) == ["1"]


def test_a_ledger_loaded_before_the_season_turned_is_not_saved_after_it(monkeypatch, tmp_path, caplog):
    """Found by review, 2026-12-06. A process loads the 2026-27 ledger, the
    season turns, another process writes the 2027-28 one, the first saves: the
    new season's file went to the archive as "last season's", the old rounds
    became the live file, and one save later they were written over the
    archive of the season they came from."""
    import logging

    _patch(monkeypatch, tmp_path)
    _season(monkeypatch, "2026-2027")
    assert pl.snapshot(_adv(60.0), now_ts=KICK - 1000) == "updated"
    stale = pl._load()  # in the hands of a process that started before 1 August

    _season(monkeypatch, "2027-2028")
    later = KICK + 365 * 86400
    assert pl.snapshot(dict(_adv(64.0), first_kickoff=later), now_ts=later - 1000) == "updated"
    live = (tmp_path / "pred_ledger.json").read_text()
    archive = tmp_path / "archive" / "pred_ledger_2026_27.json"
    kept = archive.read_text()

    with caplog.at_level(logging.WARNING, logger=pl.log.name):
        assert pl._save(stale) is False
    assert "not saved" in caplog.text and "2027-28" in caplog.text
    assert (tmp_path / "pred_ledger.json").read_text() == live, "the new season's ledger was moved aside"
    assert archive.read_text() == kept
    assert sorted(f.name for f in (tmp_path / "archive").iterdir()) == ["pred_ledger_2026_27.json"]


def test_an_archive_on_file_is_never_written_over(monkeypatch, tmp_path):
    """The archive is the only copy of a finished season: a second file of the
    same season set aside later gets a name of its own."""
    _patch(monkeypatch, tmp_path)
    (tmp_path / "archive").mkdir()
    first = json.dumps({"season": "2026-27", "rounds": {str(n): {} for n in range(1, 39)}})
    (tmp_path / "archive" / "pred_ledger_2026_27.json").write_text(first)
    (tmp_path / "pred_ledger.json").write_text(json.dumps({"season": "2026-27", "rounds": {"38": {}}}))

    _season(monkeypatch, "2027-2028")
    assert pl._save(pl._load()) is True
    assert (tmp_path / "archive" / "pred_ledger_2026_27.json").read_text() == first
    others = [f for f in (tmp_path / "archive").iterdir() if f.name != "pred_ledger_2026_27.json"]
    assert len(others) == 1 and others[0].name.startswith("pred_ledger_2026_27_")
    assert json.loads(others[0].read_text())["rounds"] == {"38": {}}
    assert json.loads((tmp_path / "pred_ledger.json").read_text())["season"] == "2027-28"


def test_a_ledger_that_cannot_be_parsed_is_kept_and_said(monkeypatch, tmp_path, caplog):
    """It was read as "no forecast yet", and the next save wrote an empty
    ledger over it. The file is set aside first; a reader outside the module
    is told it could not be read, which is not "nothing stored"."""
    import logging

    _patch(monkeypatch, tmp_path)
    _season(monkeypatch, "2026-2027")
    assert pl.season_rounds() == {}, "no file: nothing stored yet"
    cut_off = '{"season": "2026-27", "rounds": {"3": {"frozen_at": "2026-09'
    (tmp_path / "pred_ledger.json").write_text(cut_off)
    with pytest.raises(pl.LedgerUnreadable, match="pred_ledger.json"):
        pl.season_rounds()
    with caplog.at_level(logging.WARNING, logger=pl.log.name):
        assert pl.frozen_entry(3) is None
        assert pl.snapshot(_adv(60.0), now_ts=KICK - 1000) == "updated"
    assert "unreadable" in caplog.text
    assert (tmp_path / "archive" / "pred_ledger_unreadable.json").read_text() == cut_off
    assert list(pl.season_rounds()) == ["3"]

    # a list where the ledger should be is not a ledger either
    (tmp_path / "pred_ledger.json").write_text("[]")
    with pytest.raises(pl.LedgerUnreadable, match="not a ledger"):
        pl.season_rounds()


def test_the_readers_outside_the_ledger_ask_for_this_seasons_rounds(monkeypatch, tmp_path):
    """The round digest, the system page and the scorer check opened the file
    themselves and read round N of whatever season it held."""
    _patch(monkeypatch, tmp_path)
    _season(monkeypatch, "2026-2027")
    assert pl.snapshot(_adv(60.0), now_ts=KICK - 1000) == "updated"
    assert list(pl.season_rounds()) == ["3"]
    _season(monkeypatch, "2027-2028")
    assert pl.season_rounds() == {}, "round 3 of last season is not round 3 of this one"

    root = _Path(__file__).resolve().parent.parent
    for module in ("scripts/fantacalcio/tracker.py", "scripts/fantacalcio/scorer_check.py", "web/app.py"):
        source = (root / module).read_text()
        assert "season_rounds" in source, module
        opened = [line for line in source.splitlines() if "pred_ledger.json" in line and not line.lstrip().startswith("#")]
        assert not [line for line in opened if "read_text" in line or "_load_json" in line or "LEDGER" in line], module


def _scorer_chain_on_file(monkeypatch, tmp_path, *, commence, fetched_at, log_line):
    """The four things the scorer check reads, as the chain writes them."""
    import scripts.fantacalcio.scorer_check as sc

    _patch(monkeypatch, tmp_path)
    _season(monkeypatch, "2026-2027")
    monkeypatch.setattr(sc, "RAW", tmp_path / "scorer_odds_raw.json")
    monkeypatch.setattr(sc, "EDGES", tmp_path / "scorer_edges.json")
    monkeypatch.setattr(sc, "SCHED_LOG", tmp_path / "pre-kickoff.log")
    event = {"home": "Milan", "away": "Lecce", "commence": commence, "fetched_at": fetched_at, "prices": {"a": 2.5}}
    sc.RAW.write_text(json.dumps({"events": {"e1": event}}))
    sc.EDGES.write_text(json.dumps({"by_pid": {str(n): {} for n in range(20)}, "built_at": fetched_at}))
    sc.SCHED_LOG.write_text(f"2026-12-06 13:53:55,802 [INFO] {log_line}\n")
    adv = _adv(60.0)
    adv["xi"][0]["scorer_edge"] = 0.04
    assert pl.snapshot(adv, now_ts=KICK - 1000) == "updated"
    return sc


def test_the_scorer_check_is_of_the_round_just_played(monkeypatch, tmp_path):
    """It judged the newest fetch on file whatever its age and any scheduler
    line at all: on 2026-12-06 it said "TUTTO OK" over a fetch of 20 September
    and a log whose last word was "no scorer odds fetched yet"."""
    from datetime import UTC, datetime

    now = datetime(2026, 12, 6, 22, 0, tzinfo=UTC)
    ran = dict(commence="2026-12-06T19:45:00Z", fetched_at="2026-12-06T18:50:00+00:00")
    sc = _scorer_chain_on_file(monkeypatch, tmp_path, **ran, log_line="Fanta scorer props: 1 event, 43 players priced")
    ok, body = sc.run_check(now=now)
    assert ok, body
    assert "T-55min" in body and "ledger G3: 1 righe" in body

    # the scheduler's own line says nothing was fetched
    sc.SCHED_LOG.write_text("2026-12-06 13:53:55,802 [INFO] Fanta scorer props: no scorer odds fetched yet\n")
    ok, body = sc.run_check(now=now)
    assert not ok and "FAIL scheduler: no scorer odds fetched yet" in body
    sc.SCHED_LOG.write_text("2026-12-06 13:53:55,802 [WARNING] Fanta scorer props failed (betting unaffected): boom\n")
    ok, body = sc.run_check(now=now)
    assert not ok and "FAIL scheduler: failed" in body

    # a fetch of eleven weeks ago is not this round's, however well timed it was
    old = dict(commence="2026-09-20T18:45:00Z", fetched_at="2026-09-20T17:50:00+00:00")
    sc = _scorer_chain_on_file(monkeypatch, tmp_path, **old, log_line="Fanta scorer props: 1 event, 43 players priced")
    ok, body = sc.run_check(now=now)
    assert not ok and "FAIL Milan-Lecce: ultimo fetch di 77 giorni fa" in body

    # and last season's tilted rows are not this season's
    _season(monkeypatch, "2027-2028")
    ok, body = sc.run_check(now=now)
    assert "FAIL ledger: nessuno snapshot in questa stagione" in body


def test_the_advisors_history_follows_the_round_files(monkeypatch, tmp_path):
    """Kept for the life of the process, in a dashboard and a bot that run for
    days: a round published after they started was in nobody's live level."""
    import scripts.fantacalcio.xi_advisor as xa

    _season(monkeypatch, "2026-2027")
    monkeypatch.setattr(xa, "VOTI_DIR", tmp_path)
    monkeypatch.setattr(xa, "_HISTORY", None)
    monkeypatch.setattr(xa, "_HISTORY_OF", None)

    def round_file(tag, rnd, fv):
        pd.DataFrame(
            {"pid": [7], "role": ["A"], "voto": [6.0], "fantavoto": [fv], "played": [True]}
        ).to_parquet(tmp_path / f"round_{tag}_{rnd:02d}.parquet", index=False)

    round_file("2025_26", 38, 5.0)
    round_file("2026_27", 1, 7.0)
    first = xa._history()
    assert first["live"][7] == {"n": 1, "fv": 7.0, "voto": 6.0} and first["rounds_elapsed"] == 1
    assert first["prev"][7]["fv"] == 5.0
    assert xa._history() is first, "nothing changed: one read"

    round_file("2026_27", 2, 9.0)
    second = xa._history()
    assert second["live"][7]["n"] == 2 and second["live"][7]["fv"] == 8.0
    assert second["rounds_elapsed"] == 2

    # the season turns: this season's rounds become the last one's
    _season(monkeypatch, "2027-2028")
    third = xa._history()
    assert third["live"] == {} and third["rounds_elapsed"] == 0
    assert third["prev"][7]["n"] == 2
    monkeypatch.setattr(xa, "get_current_season", lambda: "2027-2028")
    assert xa._record_seasons() == ["2026-2027", "2027-2028"]
