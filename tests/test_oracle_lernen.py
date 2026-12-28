"""Orakel (DEMO-PLAYBOOK §12): unabhängige Rechenwege.

1. Schleifenfassungen ohne NumPy aller acht Verfahren (Hedge und Extragradient in der Summenform statt Schritt für Schritt, OGDA mit Projektion per Bisektion).
2. 2×2 bei kleinem δ gegen eine Rechnung mit `decimal` (40 Stellen).
3. Die exakten Gleichgewichte der Beispielmatrizen und die Lücke gegen ein lineares Programm (scipy, nur in den Tests)."""

import math
from decimal import Decimal, localcontext

import numpy as np
import pytest

import lit_algorithm as A
import lit_scenario as S

linprog = pytest.importorskip("scipy.optimize").linprog


# --- Schleifenfassungen ohne NumPy --------------------------------------------------------------------------------------------------------------

def _gains(M, x, y):
    gx = [-sum(M[i][j] * y[j] for j in range(len(y))) for i in range(len(x))]
    gy = [sum(x[i] * M[i][j] for i in range(len(x))) for j in range(len(y))]
    return gx, gy


def _gap(M, x, y):
    gx, gy = _gains(M, x, y)
    return max(gy) + max(gx)


def _exp_weights(start, score):
    top = max(score)
    w = [s * math.exp(v - top) for s, v in zip(start, score)]
    total = sum(w)
    return [v / total for v in w]


def _project(v):
    """Projektion auf den Simplex per Bisektion auf der Schwelle θ: Σ max(v_i − θ, 0) = 1."""
    lo, hi = min(v) - 1.0, max(v)
    for _ in range(100):
        mid = (lo + hi) / 2
        if sum(max(a - mid, 0.0) for a in v) > 1.0:
            lo = mid
        else:
            hi = mid
    return [max(a - hi, 0.0) for a in v]


def _plus(v):
    return [max(a, 0.0) for a in v]


def _norm(v):
    total = sum(v)
    return [a / total for a in v] if total > 1e-300 else [1.0 / len(v)] * len(v)


def oracle_run(method, M, x0, y0, rounds, eta=0.5):
    """Lücke jeder Runde; Runde 1 ist der Start."""
    x, y = list(x0), list(y0)
    gaps = []
    m, n = len(x0), len(y0)
    Gx, Gy = [0.0] * m, [0.0] * n                # Summen der Gewinne (Hedge, Extragradient) bzw. Regret+ (RM)
    first = _gains(M, x, y)
    hx, hy = list(x0), list(y0)
    old = first
    for t in range(1, rounds + 1):
        gaps.append(_gap(M, x, y))
        gx, gy = _gains(M, x, y)
        if method == A.HEDGE:
            Gx, Gy = [a + b for a, b in zip(Gx, gx)], [a + b for a, b in zip(Gy, gy)]
            x = _exp_weights(x0, [eta * a for a in Gx])
            y = _exp_weights(y0, [eta * a for a in Gy])
        elif method == A.OPT:
            Gx, Gy = [a + b for a, b in zip(Gx, gx)], [a + b for a, b in zip(Gy, gy)]
            x = _exp_weights(x0, [eta * (s + g - g1) for s, g, g1 in zip(Gx, gx, first[0])])
            y = _exp_weights(y0, [eta * (s + g - g1) for s, g, g1 in zip(Gy, gy, first[1])])
        elif method == A.EG:
            probe_x = _exp_weights(x0, [eta * (s + g) for s, g in zip(Gx, gx)])
            probe_y = _exp_weights(y0, [eta * (s + g) for s, g in zip(Gy, gy)])
            kx, ky = _gains(M, probe_x, probe_y)
            Gx, Gy = [a + b for a, b in zip(Gx, kx)], [a + b for a, b in zip(Gy, ky)]
            x = _exp_weights(x0, [eta * a for a in Gx])
            y = _exp_weights(y0, [eta * a for a in Gy])
        elif method == A.OGDA:
            if t > 1:
                hx = _project([h + eta * g for h, g in zip(hx, gx)])
                hy = _project([h + eta * g for h, g in zip(hy, gy)])
                old = (gx, gy)
            x = _project([h + eta * g for h, g in zip(hx, old[0])])
            y = _project([h + eta * g for h, g in zip(hy, old[1])])
        else:
            predictive = method in (A.PRM, A.PRM_ALT)
            rx = [a - sum(p * q for p, q in zip(x, gx)) for a in gx]
            Gx = _plus([q + r for q, r in zip(Gx, rx)])
            new_x = _norm(_plus([q + r for q, r in zip(Gx, rx)]) if predictive else Gx)
            if method in (A.RM_ALT, A.PRM_ALT):
                gy = _gains(M, new_x, y)[1]
            ry = [a - sum(p * q for p, q in zip(y, gy)) for a in gy]
            Gy = _plus([q + r for q, r in zip(Gy, ry)])
            y = _norm(_plus([q + r for q, r in zip(Gy, ry)]) if predictive else Gy)
            x = new_x
    return gaps


METHODS = (A.HEDGE, A.OPT, A.OGDA, A.EG) + A.RM_METHODS


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("key,seed", [("zufall3", 13), ("zufall3", 7), ("zufall5", 4), ("zaeh", 0), ("langsam_0.05", 0)])
def test_core_matches_the_loop_version(method, key, seed):
    game = S.make_game(key, seed)
    x0, y0 = game.starts()
    # Große Schrittweiten machen die Bahnen chaotisch (eine Störung von 1e-15 wächst beim 3×3 mit η = 2 bis Runde 150 auf 1e-3): dort nur 60 Runden vergleichen.
    for eta, rounds in ((0.1, 300), (0.5, 120), (2.0, 60)):
        expected = oracle_run(method, game.A, game.x0, game.y0, rounds, eta)
        got = A.run(method, game.matrix(), x0, y0, rounds, eta=eta).gap[:, 0]
        assert got == pytest.approx(np.array(expected), abs=1e-8), eta
        if method in A.RM_METHODS:
            break


def test_oracle_itself_on_the_hand_example():
    """Das Orakel vorher am Handbeispiel prüfen: nach Schritt 1 bewegt sich nur die Spalte auf 73 %."""
    gaps = oracle_run(A.HEDGE, [[1.0, -1.0], [-1.0, 1.0]], [0.75, 0.25], [0.5, 0.5], 2, eta=1.0)
    p = math.e / (math.e + 1)
    assert gaps[0] == pytest.approx(0.5)
    assert gaps[1] == pytest.approx(0.5 + (2 * p - 1))                # max(Aᵀ x) = 0,5 und min(A y) = -(2p - 1)
    assert gaps[1] == pytest.approx(A.exploitability([[1.0, -1.0], [-1.0, 1.0]], (0.75, 0.25), (p, 1 - p)))


def test_projection_matches_bisection():
    rng = np.random.default_rng(3)
    for _ in range(300):
        v = rng.normal(0.3, 1.0, int(rng.integers(1, 7)))
        assert A.project_simplex(v[None])[0] == pytest.approx(np.array(_project(list(v))), abs=1e-9)


# --- decimal: 2×2 mit kleinem δ ----------------------------------------------------------------------------------------------------------------

def _decimal_optimistic_hedge(delta, eta, rounds):
    with localcontext() as ctx:
        ctx.prec = 40
        half, d, eta = Decimal("0.5"), Decimal(str(delta)), Decimal(str(eta))
        M = [[half + d, half], [Decimal(0), Decimal(1)]]
        x, y = [half, half], [half, half]
        first = None
        Gx, Gy = [Decimal(0)] * 2, [Decimal(0)] * 2
        out = []
        for t in range(1, rounds + 1):
            gx = [-(M[i][0] * y[0] + M[i][1] * y[1]) for i in range(2)]
            gy = [x[0] * M[0][j] + x[1] * M[1][j] for j in range(2)]
            out.append(float(max(gy) + max(gx)))
            first = first or (gx, gy)
            Gx = [a + b for a, b in zip(Gx, gx)]
            Gy = [a + b for a, b in zip(Gy, gy)]
            sx = [eta * (s + g - g1) for s, g, g1 in zip(Gx, gx, first[0])]
            sy = [eta * (s + g - g1) for s, g, g1 in zip(Gy, gy, first[1])]
            ex = [(v - max(sx)).exp() for v in sx]
            ey = [(v - max(sy)).exp() for v in sy]
            x = [e / sum(ex) for e in ex]
            y = [e / sum(ey) for e in ey]
        return out


def test_slow_game_matches_a_decimal_calculation():
    delta, rounds = 0.01, 4000
    expected = _decimal_optimistic_hedge(delta, 0.1, rounds)
    game = S.make_game("langsam_0.01")
    got = A.run(A.OPT, game.matrix(), *game.starts(), rounds, eta=0.1).gap[:, 0]
    for t in (1, 10, 100, 1000, 2000, 4000):
        assert got[t - 1] == pytest.approx(expected[t - 1], rel=1e-6, abs=1e-12), t


# --- Lineares Programm ---------------------------------------------------------------------------------------------------------------------------

def lp_solution(M):
    """Minimax der Verlustmatrix: Zeile minimiert v mit Aᵀx ≤ v, Spalte maximiert w mit A y ≥ w."""
    M = np.asarray(M, float)
    m, n = M.shape
    res = linprog(np.r_[np.zeros(m), 1.0], A_ub=np.c_[M.T, -np.ones(n)], b_ub=np.zeros(n), A_eq=np.r_[np.ones(m), 0.0][None], b_eq=[1.0],
                  bounds=[(0, None)] * m + [(None, None)])
    dual = linprog(np.r_[np.zeros(n), -1.0], A_ub=np.c_[-M, np.ones(m)], b_ub=np.zeros(m), A_eq=np.r_[np.ones(n), 0.0][None], b_eq=[1.0],
                   bounds=[(0, None)] * n + [(None, None)])
    assert res.status == 0 and dual.status == 0
    return res.x[:m], dual.x[:n], res.x[m], dual.x[n]


def _range_of(M, value, coordinate, row=True):
    """Kleinster und größter Wert einer Wahrscheinlichkeit über alle optimalen Strategien: prüft die Eindeutigkeit."""
    M = np.asarray(M, float)
    B = M.T if row else -M
    rhs = np.full(B.shape[0], value + 1e-10 if row else -value + 1e-10)
    out = []
    for sign in (1, -1):
        c = np.zeros(B.shape[1])
        c[coordinate] = sign
        res = linprog(c, A_ub=B, b_ub=rhs, A_eq=np.ones((1, B.shape[1])), b_eq=[1.0], bounds=[(0, None)] * B.shape[1])
        assert res.status == 0
        out.append(res.x[coordinate])
    return out


@pytest.mark.parametrize("key", list(S.C.SLOW_DELTAS) + ["zaeh"])
def test_hardcoded_equilibria_match_the_linear_program_and_are_unique(key):
    game = S.make_game(key)
    x, y, value = S.known_equilibrium(key)
    lx, ly, v, w = lp_solution(game.A)
    assert v == pytest.approx(value, abs=1e-9) and w == pytest.approx(value, abs=1e-9)
    assert lx == pytest.approx(np.array(x), abs=1e-8) and ly == pytest.approx(np.array(y), abs=1e-8)
    for i in range(len(x)):
        assert _range_of(game.A, value, i, True) == pytest.approx([x[i], x[i]], abs=1e-6)
    for j in range(len(y)):
        assert _range_of(game.A, value, j, False) == pytest.approx([y[j], y[j]], abs=1e-6)
    assert A.exploitability(game.A, x, y) == pytest.approx(0.0, abs=1e-12)


def test_gap_is_the_distance_of_both_best_answers_to_the_lp_value():
    for seed in range(40):
        game = S.make_game("zufall3" if seed % 2 else "zufall5", seed)
        _, _, v, _ = lp_solution(game.A)
        x0, y0 = game.starts()
        r = A.run(A.HEDGE, game.matrix(), x0, y0, 50, eta=1.0)
        M = game.matrix()
        over, under = float((r.x[0] @ M).max()) - v, v - float((M @ r.y[0]).min())
        assert over >= -1e-9 and under >= -1e-9 and r.gap[-1, 0] == pytest.approx(over + under, abs=1e-9)


def test_converged_point_is_close_to_the_lp_equilibrium():
    game = S.make_game("zaeh")
    x0, y0 = game.starts()
    r = A.run(A.OPT, game.matrix(), x0, y0, 10000, eta=0.2)
    lx, ly, _, _ = lp_solution(game.A)
    assert r.x[0] == pytest.approx(lx, abs=1e-6) and r.y[0] == pytest.approx(ly, abs=1e-6)


def test_saddle_point_games_have_the_lp_value_at_the_saddle_entry():
    hits = 0
    for seed in range(60):
        game = S.make_game("zufall3", seed)
        M = game.matrix()
        if not A.has_saddle_point(M):
            continue
        hits += 1
        _, _, v, _ = lp_solution(M)
        assert np.any(np.isclose(M, v))
    assert hits >= 10
