"""Rechnet die Messreihen der drei Experimente und schreibt data/lit_messungen.json (deterministisch: SplitMix64, feste Zufalls-Seeds).

Aufruf: python tools/make_tables.py  (einige Minuten)."""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lit_algorithm as A  # noqa: E402
import lit_constants as C  # noqa: E402
from lit_evaluation import DATA_FILE, MAIN_METHODS, plot_rounds  # noqa: E402
from lit_scenario import make_game  # noqa: E402


def experiment_schritt(seeds=C.GRID_SEEDS, etas=C.GRID_ETAS, rounds=C.GRID_ROUNDS) -> list:
    """Experiment 1: je Zufallsspiel, Verfahren und Schrittweite die Lücke der letzten Runde (alle Spiele einer Größe im Stapel)."""
    rows = []
    for key, n in C.RANDOM_GAMES.items():
        games = [make_game(key, s) for s in seeds]
        saddle = [A.has_saddle_point(g.matrix()) for g in games]
        matrices = np.array([g.A for g in games] * len(etas), float)
        x0 = np.array([g.x0 for g in games] * len(etas), float)
        y0 = np.array([g.y0 for g in games] * len(etas), float)
        eta = np.repeat(etas, len(games))
        for method in MAIN_METHODS:
            gap = A.run(method, matrices, x0, y0, rounds, eta=eta).gap[-1]
            for i, e in enumerate(etas):
                for j, s in enumerate(seeds):
                    rows.append({"n": n, "seed": s, "saddle": saddle[j], "method": method, "eta": float(e), "gap": float(gap[i * len(seeds) + j])})
    return rows


def experiment_langsam(rounds=C.SLOW_ROUNDS, eta=C.SLOW_ETA) -> list:
    """Experiment 2: die 2×2-Familie, optimistisches Hedge gegen OGDA; alle vier δ im Stapel."""
    keys = list(C.SLOW_DELTAS)
    games = [make_game(k) for k in keys]
    matrices = np.array([g.A for g in games], float)
    x0 = np.array([g.x0 for g in games], float)
    y0 = np.array([g.y0 for g in games], float)
    points = plot_rounds(rounds)
    rows = []
    for method in (A.OPT, A.OGDA):
        gap = A.run(method, matrices, x0, y0, rounds, eta=eta).gap
        for j, key in enumerate(keys):
            g = gap[:, j]
            late = g[100:]                                    # ab Runde 101: die erste Annäherung an das Gleichgewicht liegt davor
            peak = int(np.argmax(late))
            rows.append({"delta": C.SLOW_DELTAS[key], "method": method, "since": A.stays_below_from(g, C.TOL), "peak_gap": float(late[peak]), "peak_round": peak + 101,
                         "final": float(g[-1]), "points": [[t, float(g[t - 1])] for t in points]})
    return rows


def experiment_zaeh(checkpoints=C.TOUGH_CHECKPOINTS, etas=C.TOUGH_ETAS) -> list:
    """Experiment 3: das zähe 3×3; Verfahren mit Schrittweite je η (OGDA zusätzlich innerhalb der bewiesenen Schranke η = 0,02), Regret Matching ohne."""
    game = make_game("zaeh")
    matrix = game.matrix()
    x0, y0 = game.starts()
    rounds = max(checkpoints)
    runs = [(m, e) for m in MAIN_METHODS for e in etas] + [(A.OGDA, 0.02)] + [(m, None) for m in A.RM_METHODS]
    rows = []
    for method, eta in runs:
        gap = A.run(method, matrix, x0, y0, rounds, eta=eta).gap[:, 0]
        late = gap[1000:]
        rows.append({"method": method, "eta": eta, "gaps": {str(t): float(gap[t - 1]) for t in checkpoints}, "since": A.stays_below_from(gap, C.TOL),
                     "min_after_1000": float(late.min()), "max_after_1000": float(late.max())})
    return rows


def main():
    start = time.time()
    data = {"schritt": experiment_schritt()}
    print(f"Experiment 1: {time.time() - start:.0f} s", flush=True)
    data["langsam"] = experiment_langsam()
    print(f"Experiment 2: {time.time() - start:.0f} s", flush=True)
    data["zaeh"] = experiment_zaeh()
    print(f"Experiment 3: {time.time() - start:.0f} s", flush=True)
    data["meta"] = {"grid_seeds": list(C.GRID_SEEDS), "grid_etas": list(C.GRID_ETAS), "grid_rounds": C.GRID_ROUNDS, "slow_eta": C.SLOW_ETA, "slow_rounds": C.SLOW_ROUNDS, "tol": C.TOL}
    DATA_FILE.parent.mkdir(exist_ok=True)
    DATA_FILE.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"Geschrieben: {DATA_FILE} ({DATA_FILE.stat().st_size} Byte), {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
