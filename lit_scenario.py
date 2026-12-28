"""Die Spiele der Demo: Zufallsspiele (SplitMix64, plattformfest) und zwei feste Beispielmatrizen aus der Literatur.

A[i, j] ist, was die Zeile an die Spalte zahlt."""

from dataclasses import dataclass

import numpy as np

import lit_constants as C
from lit_rng import SplitMix64, exact_log


@dataclass(frozen=True)
class Game:
    key: str
    A: tuple                          # Zeilen der Matrix
    x0: tuple                         # Start der Zeile
    y0: tuple                         # Start der Spalte

    def matrix(self) -> np.ndarray:
        return np.array(self.A, float)

    def starts(self):
        return np.array(self.x0, float), np.array(self.y0, float)


def _zelle(*teile: int) -> int:
    """Unabhängiger Zufallsstrom je (Zufalls-Seed, Zweck, Größe)."""
    g = SplitMix64(1)
    for t in teile:
        g = SplitMix64(g.next_u64() ^ t)
    return g.next_u64()


def random_matrix(n: int, seed: int) -> tuple:
    g = SplitMix64(_zelle(seed, n, 1))
    return tuple(tuple(g.random() for _ in range(n)) for _ in range(n))


def random_start(n: int, g: SplitMix64) -> tuple:
    """Gleichverteilt auf dem Simplex (normierte Exponentialzahlen)."""
    w = [-exact_log(1.0 - g.random()) for _ in range(n)]
    s = sum(w)
    return tuple(v / s for v in w)


def uniform(n: int) -> tuple:
    return (1.0 / n,) * n


def slow_matrix(delta: float) -> tuple:
    """Die 2×2-Familie aus Cai u. a. (2024)."""
    return ((0.5 + delta, 0.5), (0.0, 1.0))


def make_game(key: str, seed: int = C.DEFAULT_SEED) -> Game:
    """Zufallsspiele nutzen den Zufalls-Seed für Matrix und Start; die Beispielmatrizen starten gleichverteilt (wie in den Quellen)."""
    if key in C.RANDOM_GAMES:
        n = C.RANDOM_GAMES[key]
        g = SplitMix64(_zelle(seed, n, 2))
        x0 = random_start(n, g)
        y0 = random_start(n, g)
        return Game(key, random_matrix(n, seed), x0, y0)
    if key in C.SLOW_DELTAS:
        return Game(key, slow_matrix(C.SLOW_DELTAS[key]), uniform(2), uniform(2))
    if key == "zaeh":
        return Game(key, C.TOUGH_MATRIX, uniform(3), uniform(3))
    raise ValueError(f"Unbekanntes Spiel: {key}")


def known_equilibrium(key: str):
    """Exaktes Gleichgewicht (x*, y*, Wert) der festen Beispiele (im Orakel-Test gegen ein lineares Programm geprüft); sonst None."""
    if key in C.SLOW_DELTAS:
        d = C.SLOW_DELTAS[key]
        x = (1 / (1 + d), d / (1 + d))
        y = (1 / (2 * (1 + d)), (1 + 2 * d) / (2 * (1 + d)))
        return x, y, (1 + 2 * d) / (2 * (1 + d))
    if key == "zaeh":
        return (1 / 12, 1 / 12, 5 / 6), (1 / 3, 5 / 12, 1 / 4), 0.25
    return None
