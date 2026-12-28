"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle steht hier."""

import pytest

import lit_algorithm as A
import lit_constants as C
import lit_evaluation as ev


def _f(hedge, opt, ogda, eg):
    return {A.HEDGE: hedge, A.OPT: opt, A.OGDA: ogda, A.EG: eg}


def test_gap_text():
    assert ev.gap_text(0.529) == "0,529" and ev.gap_text(1e-3) == "0,0010" and ev.gap_text(2.5) == "2,500"
    assert ev.gap_text(0.00128) == "0,0013" and ev.gap_text(0.01) == "0,010"
    assert ev.gap_text(2.5e-4) == "2,5·10⁻⁴" and ev.gap_text(9.99e-5) == "1,0·10⁻⁴"
    assert ev.gap_text(1e-12) == "1,0·10⁻¹²" and ev.gap_text(9e-13) == "unter 10⁻¹²" and ev.gap_text(0.0) == "unter 10⁻¹²" and ev.gap_text(-1e-16) == "unter 10⁻¹²"


def test_count_and_de():
    assert ev.count(10000) == "10.000" and ev.count(100) == "100" and ev.de(0.5, 1) == "0,5"


def test_success_when_optimism_arrives_and_hedge_does_not():
    kind, text = ev.verdict_main(_f(0.5, 1e-14, 1e-14, 1e-14), False, 10000)
    assert kind == "success" and "Der Blick nach vorn stellt das Kreisen ab" in text
    assert "Nach 10.000 Runden" in text and "unter 10⁻¹²" in text and "Hedge noch bei 0,500" in text
    assert "OGDA und Extragradient sind ebenfalls angekommen" in text


def test_success_names_the_methods_that_did_not_arrive():
    kind, text = ev.verdict_main(_f(0.5, 1e-5, 0.25, 1e-5), False, 1000)
    assert kind == "success" and "Extragradient ist ebenfalls angekommen" in text and "OGDA ist nicht angekommen (0,250)" in text


def test_threshold_is_strict_at_one_thousandth():
    assert ev.verdict_main(_f(C.TOL, 1e-5, 1e-5, 1e-5), False, 1000)[0] == "success"      # Hedge genau auf 10⁻³: nicht angekommen
    assert ev.verdict_main(_f(C.TOL * 0.99, 1e-5, 1e-5, 1e-5), False, 1000)[0] == "info"
    assert ev.verdict_main(_f(0.5, C.TOL, 0.5, 0.5), False, 1000)[0] == "warning"


def test_info_when_hedge_arrives_and_saddle_is_named():
    kind, text = ev.verdict_main(_f(0.0, 0.0, 0.0, 0.0), True, 1000)
    assert kind == "info" and "Hier kommt auch Hedge an" in text and "Sattelpunkt" in text and "1.000 Runden" in text
    _, text2 = ev.verdict_main(_f(5e-4, 1e-5, 1e-5, 1e-5), False, 1000)
    assert "Ein reines Gleichgewicht hat dieses Spiel nicht" in text2 and "5,0·10⁻⁴" in text2


def test_warning_when_optimism_fails_but_another_method_arrives():
    kind, text = ev.verdict_main(_f(0.5, 0.41, 1e-8, 0.4), False, 10000)
    assert kind == "warning" and "Optimistisches Hedge ist hier nach 10.000 Runden nicht angekommen" in text and "Lücke 0,410" in text
    assert "OGDA ist ebenfalls angekommen" in text and "Extragradient ist nicht angekommen (0,400)" in text


def test_warning_when_nothing_arrives():
    kind, text = ev.verdict_main(_f(0.5, 0.25, 0.3, 0.36), False, 10000)
    assert kind == "warning" and "keines der vier Verfahren" in text and "kleinste Lücke der letzten Runde ist 0,250" in text
    assert "Hedge 0,500, optimistisches Hedge 0,250" in text


def test_arrival_text():
    r = ev.MethodResult(A.HEDGE, None, None, None, None, None, None)
    assert ev.arrival_text(r, 10000) == "nach 10.000 Runden nicht unter 10⁻³"
    r.since = 1234
    assert ev.arrival_text(r, 10000) == "unter 10⁻³ von Runde 1.234 bis Runde 10.000"


def _rows_e1():
    def row(n, m, eta, reached, no_saddle_reached):
        return {"n": n, "method": m, "eta": eta, "games": 10, "reached": reached, "games_no_saddle": 6, "reached_no_saddle": no_saddle_reached}

    rows = []
    for n in (3, 5):
        rows += [row(n, A.HEDGE, 0.1, 4, 0), row(n, A.HEDGE, 2.0, 4, 1 if n == 5 else 0), row(n, A.HEDGE, 8.0, 4, 0)]
        rows += [row(n, A.OPT, 0.1, 1, 0), row(n, A.OPT, 2.0, 9, 5), row(n, A.OPT, 8.0, 3, 0)]
        rows += [row(n, A.EG, 0.1, 2, 0), row(n, A.EG, 2.0, 8, 4), row(n, A.EG, 8.0, 5, 1)]
        rows += [row(n, A.OGDA, 0.1, 7, 3), row(n, A.OGDA, 2.0, 6, 2), row(n, A.OGDA, 8.0, 0, 0)]
    return rows


def test_verdict_e1_counts():
    kind, text = ev.verdict_e1(_rows_e1())
    assert kind == "info" and "Hedge in 1 von 36 Läufen" in text                      # zwei Größen x drei Schrittweiten x 6 Spiele ohne Sattelpunkt
    assert "Von 10 Spielen 5 × 5" in text and "bei η = 0,1 / beim besten η / bei η = 8,0" in text
    assert "optimistisches Hedge 1 / 9 / 3 (am häufigsten bei η = 2,0)" in text
    assert "Extragradient 2 / 8 / 5 (am häufigsten bei η = 2,0)" in text
    assert "OGDA 7 / 7 / 0 (am häufigsten bei η = 0,1)" in text


def test_e1_rows_split_saddle_games():
    data = {"schritt": [{"n": 3, "seed": s, "saddle": s == 0, "method": A.HEDGE, "eta": 0.5, "gap": g} for s, g in enumerate((0.0, 0.5, 5e-4))]}
    (row,) = ev.e1_rows(data)
    assert (row["games"], row["reached"], row["games_no_saddle"], row["reached_no_saddle"]) == (3, 2, 2, 1)


def test_verdict_e2():
    def r(delta, method, since, peak, round_):
        return {"delta": delta, "method": method, "since": since, "peak_gap": peak, "peak_round": round_}

    rows = [r(0.1, A.OPT, 5000, 0.32, 900), r(0.01, A.OPT, None, 0.45, 12000), r(0.1, A.OGDA, 100, 0.01, 101), r(0.01, A.OGDA, 700, 0.01, 101)]
    kind, text = ev.verdict_e2(rows)
    assert kind == "warning" and "je nach δ auf 0,32 bis 0,45" in text
    assert "zwischen 90 und 120" in text                                               # 0,1·900 = 90 und 0,01·12000 = 120
    assert "Bei 1 von 2 δ liegt die Lücke am Ende der Rechnung (Runde 100.000) noch nicht unter 10⁻³" in text
    assert "OGDA bleibt in allen 2 Spielen ab spätestens Runde 700 bis zum Ende der Rechnung darunter" in text
    rows[3] = r(0.01, A.OGDA, None, 0.01, 101)
    assert "OGDA ist in 1 von 2 Spielen angekommen" in ev.verdict_e2(rows)[1]


def test_verdict_e3():
    last = str(max(C.TOUGH_CHECKPOINTS))
    rows = [{"method": A.OPT, "eta": 0.2, "gaps": {last: 1e-15}}, {"method": A.PRM, "eta": None, "gaps": {last: 0.83}},
            {"method": A.OGDA, "eta": 0.2, "gaps": {last: 1.2}}, {"method": A.HEDGE, "eta": 0.2, "gaps": {last: 1.0}}, {"method": A.RM, "eta": None, "gaps": {last: 0.314}}]
    kind, text = ev.verdict_e3(rows)
    assert kind == "warning" and "Von 3 Läufen mit Blick nach vorn" in text and "Runden 1 unter 10⁻³" in text     # Hedge und RM+ zählen nicht mit
    assert "Angekommen: optimistisches Hedge mit η = 0,20." in text
    assert "vorhersagendes RM+ (gleichzeitig) (Lücke 0,830)" in text and "OGDA mit η = 0,20 (Lücke 1,200)" in text
    assert "Zum Vergleich RM+ ohne Vorhersage: 0,314." in text


@pytest.mark.parametrize("rounds", [1, 5, 100, 101, 1000, 100000])
def test_plot_rounds_start_at_one_and_end_at_the_last_round(rounds):
    points = ev.plot_rounds(rounds)
    assert points[0] == 1 and points[-1] == rounds and list(points) == sorted(set(points)) and len(points) <= 400
