"""Kern gegen Handrechnung auf der Mini-Instanz und kleine Bausteine einzeln (DEMO-PLAYBOOK §1b)."""

import math

import numpy as np
import pytest

import lit_algorithm as A
import lit_scenario as S


def _states(method, mini, rounds, eta=1.0):
    matrix, x0, y0 = mini
    r = A.run(method, matrix, x0, y0, rounds, eta=eta, path_rounds=rounds)
    return r.path_x[:, 0], r.path_y[:, 0]


def test_first_step_is_the_same_for_hedge_and_optimistic_hedge(mini):
    for method in (A.HEDGE, A.OPT):
        xs, ys = _states(method, mini, 2)
        assert xs[1] == pytest.approx((0.75, 0.25))                                   # die Zeile bewegt sich nicht: g_x = (0, 0)
        assert ys[1] == pytest.approx((math.e / (math.e + 1), 1 / (math.e + 1)))     # g_y = (0,5; -0,5): Gewichte exp(+-0,5)


def test_second_step_by_hand_hedge(mini):
    diff = math.tanh(0.5)                                     # p - q der Spalte nach Schritt 1
    a, b = 0.75 * math.exp(-diff), 0.25 * math.exp(diff)
    xs, _ = _states(A.HEDGE, mini, 3)
    assert xs[2] == pytest.approx((a / (a + b), b / (a + b)))
    assert round(xs[2][0], 2) == 0.54                         # Zahl der App: 54 %


def test_second_step_by_hand_optimistic_hedge(mini):
    diff = 2 * math.tanh(0.5)                                 # 2·g2 - g1 mit g1_x = 0
    a, b = 0.75 * math.exp(-diff), 0.25 * math.exp(diff)
    xs, _ = _states(A.OPT, mini, 3)
    assert xs[2] == pytest.approx((a / (a + b), b / (a + b)))
    assert round(xs[2][0], 2) == 0.32                         # Zahl der App: 32 %


def test_hand_example_text_numbers(mini):
    _, ys = _states(A.HEDGE, mini, 2)
    assert round(100 * ys[1][0]) == 73


def test_exploitability_by_hand(mini):
    matrix, x0, y0 = mini
    assert A.exploitability(matrix, x0, y0) == pytest.approx(0.5)        # max(A^T x) = 0,5; min(A y) = 0
    assert A.exploitability(matrix, (0.5, 0.5), (0.5, 0.5)) == 0.0


def test_gap_series_equals_exploitability_of_the_recorded_states(mini):
    matrix, x0, y0 = mini
    for method in (A.HEDGE, A.OPT, A.OGDA, A.EG) + A.RM_METHODS:
        r = A.run(method, matrix, x0, y0, 30, eta=0.7, path_rounds=30)
        for t in (0, 1, 7, 29):
            assert r.gap[t, 0] == pytest.approx(float(A.exploitability(matrix, r.path_x[t, 0], r.path_y[t, 0])), abs=1e-12), method
        assert r.x[0] == pytest.approx(r.path_x[-1, 0]) and r.y[0] == pytest.approx(r.path_y[-1, 0])


def test_average_gap_is_the_gap_of_the_mean_strategy(mini):
    matrix, x0, y0 = mini
    r = A.run(A.HEDGE, matrix, x0, y0, 20, eta=1.0, path_rounds=20, avg_rounds=(1, 5, 20))
    assert r.avg_rounds == (1, 5, 20)
    for i, t in enumerate(r.avg_rounds):
        assert r.avg_gap[i, 0] == pytest.approx(float(A.exploitability(matrix, r.path_x[:t, 0].mean(axis=0), r.path_y[:t, 0].mean(axis=0))))


def test_regret_matching_plus_first_step_by_hand(mini):
    """g_x = (0, 0) -> Regret null -> gleichverteilt; g_y = (0,5; -0,5) -> nur Möglichkeit 1 hat positiven Regret."""
    matrix, x0, y0 = mini
    r = A.run(A.RM, matrix, x0, y0, 2)
    assert r.x[0] == pytest.approx((0.5, 0.5)) and r.y[0] == pytest.approx((1.0, 0.0))
    p = A.run(A.PRM, matrix, x0, y0, 2)
    assert p.x[0] == pytest.approx((0.5, 0.5)) and p.y[0] == pytest.approx((1.0, 0.0))


def test_alternating_column_sees_the_new_row_strategy(mini):
    matrix, x0, y0 = mini
    r = A.run(A.RM_ALT, matrix, x0, y0, 2)
    assert r.x[0] == pytest.approx((0.5, 0.5))                                       # Zeile: Regret null -> gleichverteilt
    assert r.y[0] == pytest.approx((0.5, 0.5))                                       # Spalte sieht schon (0,5; 0,5): g_y = 0


def test_projection_by_hand():
    v = np.array([[0.2, 0.3, 0.5], [1.2, 0.0, 0.0], [0.9, 0.9, -1.0], [0.0, 0.0, 0.0]])
    p = A.project_simplex(v)
    assert p[0] == pytest.approx((0.2, 0.3, 0.5))
    assert p[1] == pytest.approx((1.0, 0.0, 0.0))
    assert p[2] == pytest.approx((0.5, 0.5, 0.0))
    assert p[3] == pytest.approx((1 / 3, 1 / 3, 1 / 3))


def test_saddle_point_detection():
    assert A.has_saddle_point([[0.0, 2.0], [3.0, 1.0]]) is False        # kein Eintrag ist zugleich Spaltenminimum und Zeilenmaximum
    assert A.has_saddle_point([[2.0, 3.0], [1.0, 0.0]]) is True         # (Zeile 2, Spalte 1): kleinster der Spalte, größter der Zeile
    assert A.has_saddle_point([[3.0, 4.0], [1.0, 2.0]]) is True         # Zeile 2 ist dominant, Spalte 2 die beste Antwort
    assert A.has_saddle_point([[1.0, -1.0], [-1.0, 1.0]]) is False      # Gerade oder Ungerade
    assert A.has_saddle_point([[5.0]]) is True


def test_stays_below_from():
    assert A.stays_below_from([1.0, 0.0005, 0.002, 0.0004, 0.0001], 1e-3) == 4
    assert A.stays_below_from([0.0001, 0.0002], 1e-3) == 1
    assert A.stays_below_from([0.0001, 0.002], 1e-3) is None
    assert A.stays_below_from([1.0, 0.0001], 1e-3) == 2
    assert A.stays_below_from([0.001], 1e-3) is None                    # die Schwelle selbst zählt nicht als darunter


def test_scenario_is_deterministic_and_starts_are_strictly_positive():
    for key in S.C.GAMES:
        g1, g2 = S.make_game(key, 13), S.make_game(key, 13)
        assert g1 == g2
        x0, y0 = g1.starts()
        assert x0.min() > 0 and y0.min() > 0 and x0.sum() == pytest.approx(1) and y0.sum() == pytest.approx(1)
    assert S.make_game("zufall3", 1) != S.make_game("zufall3", 2)
    g = S.make_game("zufall5", 3).matrix()
    assert g.shape == (5, 5) and g.min() >= 0 and g.max() < 1


def test_fixed_games_ignore_the_seed():
    for key in ("langsam_0.01", "zaeh"):
        assert S.make_game(key, 1) == S.make_game(key, 999)


def test_bad_input_is_rejected(mini):
    matrix, x0, y0 = mini
    with pytest.raises(ValueError):
        A.run(A.HEDGE, matrix, x0, y0, 0, eta=1.0)
    with pytest.raises(ValueError):
        A.run(A.HEDGE, matrix, x0, y0, 5)
    with pytest.raises(ValueError):
        A.run(A.OPT, matrix, x0, y0, 5, eta=0.0)
    with pytest.raises(ValueError):
        A.run("nix", matrix, x0, y0, 5)
    with pytest.raises(ValueError):
        S.make_game("nix")
