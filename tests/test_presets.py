"""Presets: vollständig, gültige Werte, erstes Preset = Standardeinstellungen; jedes Preset zeigt das, was sein Name sagt."""

import pytest

import lit_algorithm as A
import lit_constants as C
import lit_evaluation as ev
import lit_presets as P


def _settings(name):
    preset = C.PRESETS[name]
    base = ev.Settings()
    return ev.Settings(preset.get("game", base.game), preset.get("seed", base.seed), preset.get("eta", base.eta), preset.get("rounds", base.rounds))


def test_every_preset_has_help():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    assert all(C.PRESET_HELP.values())


def test_preset_values_are_valid():
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert P.parse_value(spec, str(value)) == value, (name, key)


def test_first_preset_equals_the_default_settings():
    assert _settings(next(iter(C.PRESETS))) == ev.Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_values_are_clamped_or_rejected():
    seed = P.SETTING_SPECS["seed_input"]
    assert P.parse_value(seed, "-5") == 0 and P.parse_value(seed, "99999999") == C.SEED_MAX and P.parse_value(seed, "x") is None
    eta = P.SETTING_SPECS["eta_slider"]
    assert P.parse_value(eta, "0.5") == 0.5 and P.parse_value(eta, "0.3") is None and P.parse_value(eta, "abc") is None
    assert P.parse_value(P.SETTING_SPECS["rounds_slider"], "30000") == 30000 and P.parse_value(P.SETTING_SPECS["rounds_slider"], "5") is None
    assert P.parse_value(P.SETTING_SPECS["game_select"], "zaeh") == "zaeh" and P.parse_value(P.SETTING_SPECS["game_select"], "x") is None


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_each_preset_shows_what_its_name_and_help_say(name):
    a = ev.analyse(_settings(name))
    gaps = {m: a.results[m].final for m in ev.MAIN_METHODS}
    there = {m for m in gaps if gaps[m] < C.TOL}
    if name == "Kreisen abstellen":
        assert not a.saddle and there == {A.OPT, A.OGDA, A.EG}
    elif name == "Schritt zu groß":
        assert not a.saddle and not there and _settings(name).eta == 8.0
    elif name == "Sattelpunkt: auch Hedge kommt an":
        assert a.saddle and A.HEDGE in there
    elif name == "Langsames 2 × 2":
        assert gaps[A.OPT] > 0.1 and gaps[A.OGDA] < C.TOL and A.HEDGE not in there
    elif name == "Zähes 3 × 3":
        assert A.OPT in there and A.OGDA not in there and A.HEDGE not in there
    else:
        raise AssertionError(f"Preset ohne Prüfung: {name}")
