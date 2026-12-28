"""Randfälle (DEMO-PLAYBOOK §12): kleinste Spiele, Gleichstände, Nullvektoren, große Schrittweiten."""

import numpy as np
import pytest

import lit_algorithm as A

ALL = (A.HEDGE, A.OPT, A.OGDA, A.EG) + A.RM_METHODS


@pytest.mark.parametrize("method", ALL)
def test_one_by_one_game(method):
    r = A.run(method, [[2.0]], [1.0], [1.0], 20, eta=1.0)
    assert r.x[0] == pytest.approx((1.0,)) and r.y[0] == pytest.approx((1.0,)) and r.gap.max() == 0.0


@pytest.mark.parametrize("method", ALL)
def test_constant_matrix_does_not_move(method):
    x0, y0 = np.array([0.7, 0.3]), np.array([0.2, 0.8])
    r = A.run(method, np.full((2, 2), 0.5), x0, y0, 20, eta=1.0)
    assert np.all(np.abs(r.gap) < 1e-15)
    if method in (A.HEDGE, A.OPT, A.EG, A.OGDA):
        assert r.x[0] == pytest.approx(x0) and r.y[0] == pytest.approx(y0)
    else:                                                       # Regret null: gleichverteilt
        assert r.x[0] == pytest.approx((0.5, 0.5)) and r.y[0] == pytest.approx((0.5, 0.5))


@pytest.mark.parametrize("method", ALL)
def test_one_round_reports_the_start(method):
    x0, y0 = np.array([0.7, 0.3]), np.array([0.2, 0.8])
    r = A.run(method, [[1.0, 0.0], [0.0, 1.0]], x0, y0, 1, eta=1.0, path_rounds=1)
    assert r.path_x[0, 0] == pytest.approx(x0) and r.gap.shape == (1, 1)


@pytest.mark.parametrize("method", ALL)
def test_huge_step_size_stays_on_the_simplex(method):
    r = A.run(method, [[3.0, 0.0, -3.0], [0.0, 3.0, -4.0], [0.0, 0.0, 1.0]], np.full(3, 1 / 3), np.full(3, 1 / 3), 500, eta=50.0, path_rounds=500)
    assert np.isfinite(r.gap).all() and r.gap.min() >= -1e-12
    assert np.all(r.path_x >= 0) and np.all(r.path_y >= 0)
    assert np.allclose(r.path_x.sum(axis=2), 1.0) and np.allclose(r.path_y.sum(axis=2), 1.0)


def test_batch_equals_single_runs():
    rng = np.random.default_rng(1)
    matrices = rng.random((4, 3, 3))
    x0 = rng.dirichlet(np.ones(3), 4)
    y0 = rng.dirichlet(np.ones(3), 4)
    etas = np.array([0.1, 0.5, 2.0, 8.0])
    for method in ALL:
        batch = A.run(method, matrices, x0, y0, 60, eta=etas)
        for i in range(4):
            single = A.run(method, matrices[i], x0[i], y0[i], 60, eta=etas[i])
            assert batch.gap[:, i] == pytest.approx(single.gap[:, 0], abs=1e-9), (method, i)


def test_path_is_limited_to_the_number_of_rounds():
    r = A.run(A.HEDGE, [[1.0, 0.0], [0.0, 1.0]], np.array([0.5, 0.5]), np.array([0.6, 0.4]), 10, eta=1.0, path_rounds=3000)
    assert r.path_x.shape == (10, 1, 2)
