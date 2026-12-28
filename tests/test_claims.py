"""Zahlen der README und der App gegen die Messdatei und eine Neurechnung einer Probe.

Die Messdatei (data/lit_messungen.json) stammt aus tools/make_tables.py. Die Probe rechnet Teile davon neu; wo die Bahnen chaotisch sind (große Schrittweite, kreisendes Hedge),
wird nur mit Band verglichen (plattformabhängige letzte Bitstellen, DEMO-PLAYBOOK §5)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import lit_algorithm as A
import lit_constants as C
import lit_evaluation as ev
import lit_scenario as S

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
DATA = ev.load_data()


def _make_tables():
    spec = importlib.util.spec_from_file_location("make_tables", ROOT / "tools" / "make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _delta(d):
    return f"{d:g}".replace(".", ",")


def _cell(n, method, eta):
    return next(r for r in ev.e1_rows(DATA) if r["n"] == n and r["method"] == method and r["eta"] == eta)


def test_the_data_file_matches_the_constants():
    m = DATA["meta"]
    assert tuple(m["grid_seeds"]) == C.GRID_SEEDS and tuple(m["grid_etas"]) == C.GRID_ETAS and m["grid_rounds"] == C.GRID_ROUNDS
    assert m["slow_eta"] == C.SLOW_ETA and m["slow_rounds"] == C.SLOW_ROUNDS and m["tol"] == C.TOL
    assert len(DATA["schritt"]) == len(C.GRID_SEEDS) * len(C.GRID_ETAS) * 2 * 4
    assert len(DATA["langsam"]) == 8 and len(DATA["zaeh"]) == 4 * 2 + 1 + 4


# --- Einstieg: Standardfall ------------------------------------------------------------------------------------------------------------------

def test_numbers_of_the_default_case():
    a = ev.analyse(ev.Settings())
    hedge = a.results[A.HEDGE]
    assert hedge.final == pytest.approx(0.514, abs=0.002)
    assert float(a.avg_gap[-1]) == pytest.approx(0.0047, abs=0.0001)
    assert hedge.gap[999:].min() == pytest.approx(0.116, abs=0.003) and hedge.gap[999:].max() == pytest.approx(0.810, abs=0.003)
    for m in (A.OPT, A.OGDA, A.EG):
        assert a.results[m].final < 1e-9
    for text in ("Lücke von Hedge 0,514", "Lücke seines Durchschnitts 0,0047", "zwischen 0,116 und 0,810"):
        assert text in README


# --- Experiment 1 -----------------------------------------------------------------------------------------------------------------------------

def test_experiment_1_table_of_the_readme():
    names = {A.HEDGE: "Hedge", A.OPT: "Optimistisches Hedge", A.OGDA: "OGDA", A.EG: "Extragradient"}
    for m in ev.MAIN_METHODS:
        for e in C.GRID_ETAS:
            a, b = _cell(3, m, e), _cell(5, m, e)
            assert (a["games"], b["games"], a["games_no_saddle"], b["games_no_saddle"]) == (40, 40, 25, 40)
            row = f"| {names[m]} | {ev.de(e, 1)} | {a['reached']} | {a['reached_no_saddle']} | {b['reached']} |"
            assert row in README, row


def test_experiment_1_claims():
    hedge = [r for r in ev.e1_rows(DATA) if r["method"] == A.HEDGE]
    assert sum(r["reached_no_saddle"] for r in hedge) == 0 and sum(r["games_no_saddle"] for r in hedge) == 260
    assert all(r["reached"] == r["games"] - r["games_no_saddle"] for r in hedge)        # angekommen nur, wo es einen Sattelpunkt gibt
    assert "0 von 260" in README
    assert _cell(5, A.OPT, 0.1)["reached"] == 1 and _cell(5, A.OPT, 8.0)["reached"] == 2
    ogda_half = _cell(3, A.OGDA, 0.5)["reached"] + _cell(5, A.OGDA, 0.5)["reached"]
    assert ogda_half == 80 and "in allen 80 Spielen" in README
    assert _cell(3, A.OGDA, 2.0)["reached"] == 18 and _cell(5, A.OGDA, 2.0)["reached"] == 2
    assert _cell(5, A.OPT, 0.5)["reached"] == 20 and _cell(5, A.OPT, 2.0)["reached"] == 33
    assert "15 von 40" in README


def test_experiment_1_saddle_share():
    for n, count in ((3, 15), (5, 0)):
        found = sum(A.has_saddle_point(S.make_game(f"zufall{n}", s).matrix()) for s in C.GRID_SEEDS)
        assert found == count


def test_experiment_1_recomputed_sample():
    seeds = C.GRID_SEEDS[:6]
    again = _make_tables().experiment_schritt(seeds=seeds)
    stored = {(r["n"], r["seed"], r["method"], r["eta"]): r["gap"] for r in DATA["schritt"]}
    mismatches = sum((r["gap"] < C.TOL) != (stored[(r["n"], r["seed"], r["method"], r["eta"])] < C.TOL) for r in again)
    assert len(again) == 6 * 4 * 4 * 2 and mismatches <= 4, mismatches


# --- Experiment 2 -----------------------------------------------------------------------------------------------------------------------------

def test_experiment_2_table_of_the_readme():
    names = {A.OPT: "Optimistisches Hedge", A.OGDA: "OGDA"}
    for r in DATA["langsam"]:
        since = "nicht bis 100.000" if r["since"] is None else ev.count(r["since"])
        row = f"| {_delta(r['delta'])} | {names[r['method']]} | {ev.de(r['peak_gap'], 3)} | {ev.count(r['peak_round'])} | {since} |"
        assert row in README, row


def test_experiment_2_late_peak():
    opt = [r for r in DATA["langsam"] if r["method"] == A.OPT]
    products = [r["delta"] * r["peak_round"] for r in opt]
    assert 51.5 < min(products) and max(products) < 55.5                      # README: „zwischen 52 und 55“
    assert round(min(products)) == 52 and round(max(products)) == 55
    assert 0.42 < min(r["peak_gap"] for r in opt) < 0.43 and 0.485 < max(r["peak_gap"] for r in opt) < 0.495
    assert "zwischen 52 und 55" in README and "0,42 bis 0,49" in README
    assert sum(r["since"] is None for r in opt) == 2


def test_experiment_2_recomputed_up_to_ten_thousand_rounds():
    again = _make_tables().experiment_langsam(rounds=10000)
    stored = {(r["delta"], r["method"]): dict((t, g) for t, g in r["points"]) for r in DATA["langsam"]}
    for r in again:
        ref = stored[(r["delta"], r["method"])]
        for t, g in r["points"]:
            if t in ref and ref[t] > 1e-9:
                assert g == pytest.approx(ref[t], rel=1e-4), (r["delta"], r["method"], t)


# --- Experiment 3 -----------------------------------------------------------------------------------------------------------------------------

def test_experiment_3_table_of_the_readme():
    for r in DATA["zaeh"]:
        eta = "–" if r["eta"] is None else ev.de(r["eta"], 2)
        row = f"| {C.METHOD_NAMES[r['method']]} | {eta} | " + " | ".join(ev.gap_text(r["gaps"][str(t)]) for t in C.TOUGH_CHECKPOINTS) + " |"
        assert row in README, row


def _zaeh(method, eta=None):
    return next(r for r in DATA["zaeh"] if r["method"] == method and r["eta"] == eta)


def test_experiment_3_claims():
    assert _zaeh(A.PRM)["gaps"]["100000"] == pytest.approx(0.829, abs=0.001) and _zaeh(A.RM)["gaps"]["100000"] == pytest.approx(0.314, abs=0.001)
    assert _zaeh(A.PRM_ALT)["gaps"]["100"] < 1e-3
    cycle = _zaeh(A.OGDA, 0.2)
    assert cycle["min_after_1000"] == pytest.approx(0.46, abs=0.01) and cycle["max_after_1000"] == pytest.approx(1.52, abs=0.01) and cycle["since"] is None
    assert "zwischen 0,46 und 1,52" in README
    assert _zaeh(A.OGDA, 0.02)["gaps"]["100000"] < 1e-9 and _zaeh(A.OPT, 0.2)["gaps"]["100000"] < 1e-9
    for m in (A.RM, A.RM_ALT, A.PRM):
        assert _zaeh(m)["gaps"]["100000"] > 0.05                  # Größenordnung 10⁻¹ wie in der Quelle


def test_step_size_bound_of_the_text():
    L = np.linalg.norm(np.array(C.TOUGH_MATRIX), 2)
    assert 1 / (8 * L) == pytest.approx(0.0212, abs=0.0001)
    assert "1/(8L) = 0,021" in README and "1/(8L) = 0,021" in (ROOT / "app.py").read_text(encoding="utf-8")
    assert np.max(np.abs(np.array(C.TOUGH_MATRIX))) == 4


def test_experiment_3_recomputed_up_to_ten_thousand_rounds():
    again = _make_tables().experiment_zaeh(checkpoints=(100, 1000, 10000))
    for r in again:
        ref = _zaeh(r["method"], r["eta"])
        for t in ("100", "1000", "10000"):
            a, b = r["gaps"][t], ref["gaps"][t]
            assert (a < C.TOL) == (b < C.TOL), (r["method"], r["eta"], t)
            if r["method"] in (A.OPT, A.OGDA, A.EG) and r["eta"] in (0.05, 0.02) and b > 1e-9:
                assert a == pytest.approx(b, rel=1e-3), (r["method"], r["eta"], t)


def test_confirmed_numbers_of_the_premeasurement():
    g = S.make_game("langsam_0.01")
    gap = A.run(A.OPT, g.matrix(), *g.starts(), 10000, eta=0.1).gap[:, 0]
    assert gap[-1] == pytest.approx(0.41, abs=0.005)
    assert "nach 10.000 Runden 0,41" in README


def test_gap_rises_again_after_the_last_round_of_the_table():
    g = S.make_game("langsam_0.05")
    gap = A.run(A.OPT, g.matrix(), *g.starts(), 100322, eta=0.1).gap[:, 0]
    assert gap[99999] < C.TOL and gap[-1] == pytest.approx(0.00165, abs=0.00002)
    assert "0,00165 in Runde 100.322" in README


# --- Chaos und App-Texte -----------------------------------------------------------------------------------------------------------------------

def test_tiny_perturbation_grows_for_large_steps():
    g = S.make_game("zaeh")
    x0, y0 = g.starts()
    a = A.run(A.EG, g.matrix(), x0, y0, 150, eta=2.0).gap[:, 0]
    b = A.run(A.EG, g.matrix(), x0 + np.array([1e-15, -1e-15, 0.0]), y0, 150, eta=2.0).gap[:, 0]
    assert np.abs(a - b)[100:].max() > 1e-6


def test_app_names_the_same_percentages_as_the_hand_example():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "73 %" in app and "54 %" in app and "32 %" in app


def test_correction_percentages():
    assert _cell(5, A.OPT, 0.5)["reached"] / 40 == 0.5 and _cell(5, A.OPT, 2.0)["reached"] / 40 == 0.825
    assert "20 von 40 (50 %)" in README and "33 von 40 (82,5 %)" in README
