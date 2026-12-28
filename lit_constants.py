"""Konstanten: Spiele, Regler-Grenzen, Schwellen, Farben und Presets."""

# Spiele: Schlüssel -> Anzeigename. Zufallsspiele haben Einträge gleichverteilt in [0, 1); die übrigen sind feste Beispielmatrizen.
RANDOM_GAMES = {"zufall3": 3, "zufall5": 5}
SLOW_DELTAS = {"langsam_0.1": 0.1, "langsam_0.05": 0.05, "langsam_0.01": 0.01, "langsam_0.005": 0.005}
TOUGH_MATRIX = ((3.0, 0.0, -3.0), (0.0, 3.0, -4.0), (0.0, 0.0, 1.0))
GAMES = {
    "zufall3": "Zufallsspiel 3 × 3",
    "zufall5": "Zufallsspiel 5 × 5",
    "langsam_0.1": "Langsames 2 × 2, δ = 0,1",
    "langsam_0.05": "Langsames 2 × 2, δ = 0,05",
    "langsam_0.01": "Langsames 2 × 2, δ = 0,01",
    "langsam_0.005": "Langsames 2 × 2, δ = 0,005",
    "zaeh": "Zähes 3 × 3",
}

ETAS = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)
ROUNDS = (1000, 3000, 10000, 30000)
DEFAULT_GAME, DEFAULT_ETA, DEFAULT_ROUNDS = "zufall3", 0.5, 10000
SEED_MAX, DEFAULT_SEED = 999999, 13

TOL = 1e-3                  # „angekommen“: Lücke unter 10⁻³
FLOOR = 1e-16               # Untergrenze der logarithmischen Achse (kleinere Werte werden dort gezeichnet)
PATH_ROUNDS = 3000          # Runden des Wegbilds

# Messreihen (tools/make_tables.py): Seeds der Zufallsspiele, Schrittweiten, Rundenzahlen
GRID_SEEDS = tuple(range(1000, 1040))
GRID_ETAS = (0.1, 0.5, 2.0, 8.0)
GRID_ROUNDS = 10000
SLOW_ETA = 0.1
SLOW_ROUNDS = 100000
TOUGH_ETAS = (0.05, 0.2)
TOUGH_CHECKPOINTS = (100, 1000, 10000, 100000)

COLOR_HEDGE = "#c0504d"
COLOR_OPT = "#2F6B65"
COLOR_OGDA = "#4c78a8"
COLOR_EG = "#d98c10"
COLOR_EQ = "#222222"

METHOD_NAMES = {
    "hedge": "Hedge",
    "opt": "Optimistisches Hedge",
    "ogda": "OGDA (Gradientenabstieg)",
    "eg": "Extragradient",
    "rm": "Regret Matching+",
    "rm_alt": "Regret Matching+, abwechselnd",
    "prm": "Vorhersagendes RM+",
    "prm_alt": "Vorhersagendes RM+, abwechselnd",
}
SHORT_NAMES = {"hedge": "Hedge", "opt": "Optimist. Hedge", "ogda": "OGDA", "eg": "Extragradient"}
COLORS = {"hedge": COLOR_HEDGE, "opt": COLOR_OPT, "ogda": COLOR_OGDA, "eg": COLOR_EG}

_P = {"game": DEFAULT_GAME, "seed": DEFAULT_SEED, "eta": DEFAULT_ETA, "rounds": DEFAULT_ROUNDS}
PRESETS = {
    "Kreisen abstellen": dict(_P),
    "Schritt zu groß": dict(_P, eta=8.0),
    "Sattelpunkt: auch Hedge kommt an": dict(_P, seed=2),
    "Langsames 2 × 2": {"game": "langsam_0.01", "eta": 0.1, "rounds": DEFAULT_ROUNDS},
    "Zähes 3 × 3": {"game": "zaeh", "eta": 0.2, "rounds": DEFAULT_ROUNDS},
}
PRESET_HELP = {
    "Kreisen abstellen": "Zufallsspiel 3 × 3 ohne Sattelpunkt, Schrittweite 0,5: Hedge kreist; optimistisches Hedge, OGDA und Extragradient kommen an.",
    "Schritt zu groß": "Dasselbe Spiel mit Schrittweite 8: Bei diesem Spiel kommt dann keines der vier Verfahren an.",
    "Sattelpunkt: auch Hedge kommt an": "Ein Zufallsspiel mit reinem Gleichgewicht: Hier braucht es keinen Blick nach vorn.",
    "Langsames 2 × 2": "Beispiel aus Cai u. a. (2024) mit δ = 0,01: optimistisches Hedge ist nach 10.000 Runden noch weit weg.",
    "Zähes 3 × 3": "Beispiel aus Cai u. a. (2025) mit Schrittweite 0,2: OGDA kreist weiter, optimistisches Hedge kommt an.",
}
