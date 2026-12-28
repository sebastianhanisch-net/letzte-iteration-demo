"""Abbildungen: Spuren, gesperrte Achsen, Untergrenze der Log-Achse, Achsenwahl beim 2×2."""

import lit_algorithm as A
import lit_constants as C
import lit_evaluation as ev
import lit_visualization as V


def _analysis(**kw):
    return ev.analyse(ev.Settings(rounds=1000, **kw))


def test_gap_chart_has_four_methods_and_the_average_with_floored_values():
    fig = V.build_gap(_analysis())
    assert [t.name for t in fig.data] == ["Hedge", "Optimist. Hedge", "OGDA", "Extragradient", "Hedge, Durchschnitt"]
    assert all(min(t.y) >= C.FLOOR for t in fig.data)
    assert fig.layout.xaxis.fixedrange and fig.layout.yaxis.fixedrange and fig.layout.xaxis.type == "log" and fig.layout.yaxis.type == "log"


def test_path_shows_two_row_probabilities_for_three_actions():
    a = _analysis()
    assert V.path_axes(a) == ("Zeile: Anteil Möglichkeit 1", "Zeile: Anteil Möglichkeit 2")
    x, y = V.path_points(a, A.HEDGE)
    assert len(x) == 1000 and (x + y <= 1 + 1e-9).all()


def test_path_of_a_two_by_two_game_shows_one_probability_per_side_and_the_exact_equilibrium():
    a = _analysis(game="langsam_0.01", eta=0.1)
    assert V.path_axes(a) == ("Zeile: Anteil Möglichkeit 1", "Spalte: Anteil Möglichkeit 1")
    point, label = V.marker_point(a)
    d = 0.01
    assert label == "Gleichgewicht (exakt)" and point == (1 / (1 + d), 1 / (2 * (1 + d)))


def test_marker_is_only_a_measured_equilibrium_if_a_method_got_close():
    a = _analysis()
    point, label = V.marker_point(a)
    assert label.startswith("Gleichgewicht (gemessen") and len(point) == 2
    a = _analysis(eta=8.0)
    assert V.marker_point(a) == (None, None)


def test_slow_chart_draws_eight_curves():
    rows = ev.e2_rows(ev.load_data())
    fig = V.build_slow(rows)
    assert len(fig.data) == 8 and fig.layout.yaxis.fixedrange
