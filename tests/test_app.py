"""AppTest-Prüfungen: Start, jedes Preset, jeder Regler an den Rändern, alle Spiele, PDF-Knopf, Permalink."""

import os

import pytest
from streamlit.testing.v1 import AppTest

import lit_constants as C

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _fresh_app(params=None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for k, v in (params or {}).items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _metrics(at):
    return {m.label: m.value for m in at.metric}


def test_app_loads_with_the_default_case():
    at = _fresh_app()
    assert list(_metrics(at)) == ["Hedge", "Optimist. Hedge", "OGDA", "Extragradient"]
    assert _metrics(at)["Hedge"] == "0,514" and _metrics(at)["OGDA"] == "unter 10⁻¹²"
    assert any("Der Blick nach vorn stellt das Kreisen ab" in s.value for s in at.success)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_runs_and_shows_four_gaps(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception and len(at.metric) == 4
    assert not at.warning or all("fehlen" not in w.value for w in at.warning)


@pytest.mark.parametrize("game", list(C.GAMES))
def test_every_game_runs(game):
    at = _fresh_app()
    at.sidebar.selectbox(key="game_select").set_value(game).run()
    assert not at.exception and len(at.metric) == 4
    seed = at.sidebar.number_input(key="seed_input")
    assert seed.disabled == (game not in C.RANDOM_GAMES)


@pytest.mark.parametrize("state_key,value", [
    ("eta_slider", C.ETAS[0]), ("eta_slider", C.ETAS[-1]), ("rounds_slider", C.ROUNDS[0]), ("rounds_slider", C.ROUNDS[-1]),
])
def test_every_slider_at_its_ends(state_key, value):
    at = _fresh_app()
    at.sidebar.select_slider(key=state_key).set_value(value).run()
    assert not at.exception, [str(e) for e in at.exception]


@pytest.mark.parametrize("seed", [0, C.SEED_MAX])
def test_seed_at_its_ends(seed):
    at = _fresh_app()
    at.sidebar.number_input(key="seed_input").set_value(seed).run()
    assert not at.exception


def test_new_game_button_changes_the_seed():
    at = _fresh_app()
    before = at.sidebar.number_input(key="seed_input").value
    button = next(b for b in at.sidebar.button if b.label.startswith("🎲"))
    for _ in range(3):
        button.click().run()
        if at.sidebar.number_input(key="seed_input").value != before:
            break
        button = next(b for b in at.sidebar.button if b.label.startswith("🎲"))
    assert not at.exception and at.sidebar.number_input(key="seed_input").value != before


def test_pdf_button_offers_a_download():
    at = _fresh_app()
    at.button(key="pdf_make").click().run()
    assert not at.exception
    assert [e for e in at.get("download_button")]


def test_permalink_values_are_applied_and_bad_values_ignored():
    at = _fresh_app({"game": "zaeh", "eta": "0.2", "rounds": "3000", "seed": "abc"})
    assert at.sidebar.selectbox(key="game_select").value == "zaeh"
    assert at.sidebar.select_slider(key="eta_slider").value == 0.2 and at.sidebar.select_slider(key="rounds_slider").value == 3000
    at = _fresh_app({"game": "nix", "eta": "0.3", "rounds": "5"})
    assert at.sidebar.selectbox(key="game_select").value == C.DEFAULT_GAME
    assert at.sidebar.select_slider(key="eta_slider").value == C.DEFAULT_ETA


def test_the_three_experiments_are_shown():
    at = _fresh_app()
    titles = [s.value for s in at.subheader]
    for n in (1, 2, 3):
        assert any(t.startswith(f"🔬 Experiment {n}") for t in titles), titles


def test_missing_data_file_warns_instead_of_failing(monkeypatch, tmp_path):
    import streamlit as st

    import lit_evaluation as ev

    st.cache_data.clear()
    monkeypatch.setattr(ev, "DATA_FILE", tmp_path / "fehlt.json")
    try:
        at = _fresh_app()
        assert any("Messreihen" in w.value for w in at.warning)
    finally:
        st.cache_data.clear()
