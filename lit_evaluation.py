"""Kennzahlen, Verdikt-Texte und die Auswertung der vorgerechneten Messreihen."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import lit_algorithm as A
import lit_constants as C
from lit_scenario import Game, known_equilibrium, make_game

DATA_FILE = Path(__file__).resolve().parent / "data" / "lit_messungen.json"
MAIN_METHODS = (A.HEDGE, A.OPT, A.OGDA, A.EG)


@dataclass(frozen=True)
class Settings:
    game: str = C.DEFAULT_GAME
    seed: int = C.DEFAULT_SEED
    eta: float = C.DEFAULT_ETA
    rounds: int = C.DEFAULT_ROUNDS


@dataclass
class MethodResult:
    method: str
    gap: np.ndarray            # (T,)
    since: int | None          # erste Runde, ab der die Lücke bis zum Ende unter TOL bleibt
    path_x: np.ndarray         # (K, m)
    path_y: np.ndarray         # (K, n)
    x: np.ndarray
    y: np.ndarray

    @property
    def final(self) -> float:
        return float(self.gap[-1])


@dataclass
class Analysis:
    settings: Settings
    game: Game
    saddle: bool
    results: dict                  # Verfahren -> MethodResult
    avg_rounds: tuple
    avg_gap: np.ndarray            # Lücke des Durchschnitts von Hedge an avg_rounds
    equilibrium: tuple | None      # (x*, y*, Wert), nur für die festen Beispiele bekannt


def plot_rounds(rounds: int) -> tuple:
    """Runden für die logarithmischen Bilder: jede bis 100, danach geometrisch (Faktor 1,03), die letzte immer."""
    out = list(range(1, min(100, rounds) + 1))
    t = 100.0
    while t < rounds:
        t *= 1.03
        out.append(min(int(t), rounds))
    out.append(rounds)
    return tuple(sorted(set(out)))


def analyse(settings: Settings) -> Analysis:
    game = make_game(settings.game, settings.seed)
    matrix = game.matrix()
    x0, y0 = game.starts()
    points = plot_rounds(settings.rounds)
    results, avg_gap = {}, None
    for method in MAIN_METHODS:
        run = A.run(method, matrix, x0, y0, settings.rounds, eta=settings.eta, path_rounds=C.PATH_ROUNDS, avg_rounds=points if method == A.HEDGE else ())
        gap = run.gap[:, 0]
        results[method] = MethodResult(method, gap, A.stays_below_from(gap, C.TOL), run.path_x[:, 0], run.path_y[:, 0], run.x[0], run.y[0])
        if method == A.HEDGE:
            avg_gap = run.avg_gap[:, 0]
    return Analysis(settings, game, A.has_saddle_point(matrix), results, points, avg_gap, known_equilibrium(settings.game))


# --- Zahlen als Text -----------------------------------------------------------------------------------------------------------------------

_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def de(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def count(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def gap_text(value: float) -> str:
    """Lücke als Text: ab 0,01 mit drei, ab 0,001 mit vier Nachkommastellen, darunter als Zehnerpotenz, unter 10⁻¹² nur noch als Grenze."""
    if value < 1e-12:
        return "unter 10⁻¹²"
    if value >= 0.01:
        return de(value, 3)
    if value >= 1e-3:
        return de(value, 4)
    exp = int(np.floor(np.log10(value)))
    mantissa = value / 10 ** exp
    if round(mantissa, 1) >= 10:
        mantissa, exp = mantissa / 10, exp + 1
    return f"{de(mantissa, 1)}·10{str(exp).translate(_SUP)}"


def arrival_text(result: MethodResult, rounds: int) -> str:
    if result.since is None:
        return f"nach {count(rounds)} Runden nicht unter 10⁻³"
    return f"unter 10⁻³ von Runde {count(result.since)} bis Runde {count(rounds)}"


# --- Verdikte (reine Funktionen: (Art, Text)) ---------------------------------------------------------------------------------------------


def verdict_main(final: dict, saddle: bool, rounds: int) -> tuple[str, str]:
    """`final`: Verfahren -> Lücke der letzten Runde. Angekommen heißt: unter TOL."""
    names = {m: C.SHORT_NAMES[m] for m in final}
    hedge, opt = final[A.HEDGE], final[A.OPT]
    others_there = [names[m] for m in (A.OGDA, A.EG) if final[m] < C.TOL]
    others_not = [names[m] for m in (A.OGDA, A.EG) if final[m] >= C.TOL]
    tail = ""
    if others_there:
        tail += f" {' und '.join(others_there)} {'sind' if len(others_there) > 1 else 'ist'} ebenfalls angekommen."
    if others_not:
        tail += f" {' und '.join(others_not)} {'sind' if len(others_not) > 1 else 'ist'} nicht angekommen ({', '.join(gap_text(final[m]) for m in (A.OGDA, A.EG) if final[m] >= C.TOL)})."
    r = count(rounds)
    if hedge < C.TOL:
        why = "Das Spiel hat ein reines Gleichgewicht (Sattelpunkt): Dorthin läuft auch Hedge." if saddle else "Ein reines Gleichgewicht hat dieses Spiel nicht; unter 10⁻³ liegt Hedge hier trotzdem."
        return "info", f"**Hier kommt auch Hedge an** (Lücke {gap_text(hedge)} nach {r} Runden). {why} Optimistisches Hedge: {gap_text(opt)}.{tail}"
    if opt < C.TOL:
        return "success", f"**Der Blick nach vorn stellt das Kreisen ab:** Nach {r} Runden liegt optimistisches Hedge bei {gap_text(opt)}, Hedge noch bei {gap_text(hedge)}.{tail}"
    if others_there:
        return "warning", f"**Optimistisches Hedge ist hier nach {r} Runden nicht angekommen** (Lücke {gap_text(opt)}, Hedge {gap_text(hedge)}).{tail}"
    best = min(final.values())
    return "warning", f"**Hier ist nach {r} Runden keines der vier Verfahren angekommen:** Die kleinste Lücke der letzten Runde ist {gap_text(best)} (Hedge {gap_text(hedge)}, optimistisches Hedge {gap_text(opt)})."


def e1_rows(data: dict) -> list:
    """Je Größe, Verfahren und Schrittweite: Zahl der Spiele mit letzter Runde unter TOL, mit und ohne Sattelpunkt."""
    rows = {}
    for r in data["schritt"]:
        key = (r["n"], r["method"], r["eta"])
        e = rows.setdefault(key, {"n": r["n"], "method": r["method"], "eta": r["eta"], "games": 0, "reached": 0, "games_no_saddle": 0, "reached_no_saddle": 0})
        ok = r["gap"] < C.TOL
        e["games"] += 1
        e["reached"] += ok
        if not r["saddle"]:
            e["games_no_saddle"] += 1
            e["reached_no_saddle"] += ok
    return [rows[k] for k in sorted(rows, key=lambda k: (k[0], MAIN_METHODS.index(k[1]), k[2]))]


def _cell(rows, n, method, eta):
    return next(r for r in rows if r["n"] == n and r["method"] == method and r["eta"] == eta)


def verdict_e1(rows: list) -> tuple[str, str]:
    """Nennt für die größte Größe je Verfahren mit Blick nach vorn die kleinste, die beste und die größte Schrittweite."""
    sizes = sorted({r["n"] for r in rows})
    etas = sorted({r["eta"] for r in rows})
    big = max(sizes)
    hedge = [r for r in rows if r["method"] == A.HEDGE]
    parts = []
    for m, name in ((A.OPT, "optimistisches Hedge"), (A.EG, "Extragradient"), (A.OGDA, "OGDA")):
        best = max(etas, key=lambda e: _cell(rows, big, m, e)["reached"])
        parts.append(f"{name} {_cell(rows, big, m, etas[0])['reached']} / {_cell(rows, big, m, best)['reached']} / {_cell(rows, big, m, etas[-1])['reached']} (am häufigsten bei η = {de(best, 1)})")
    games = _cell(rows, big, A.OPT, etas[0])["games"]
    text = (f"**Die Schrittweite entscheidet mit.** Ohne Sattelpunkt ist Hedge in {sum(r['reached_no_saddle'] for r in hedge)} von {sum(r['games_no_saddle'] for r in hedge)} Läufen angekommen "
            f"(alle Größen und Schrittweiten). Von {games} Spielen {big} × {big} kommen an, bei η = {de(etas[0], 1)} / beim besten η / bei η = {de(etas[-1], 1)}: {'; '.join(parts)}. "
            f"Dieselbe Zahl η ist bei OGDA ein anderer Schritt als bei den multiplikativen Verfahren.")
    return "info", text


def e2_rows(data: dict) -> list:
    return data["langsam"]


def verdict_e2(rows: list) -> tuple[str, str]:
    opt = sorted([r for r in rows if r["method"] == A.OPT], key=lambda r: -r["delta"])
    ogda = sorted([r for r in rows if r["method"] == A.OGDA], key=lambda r: -r["delta"])
    not_there = [r for r in opt if r["since"] is None]
    products = [r["delta"] * r["peak_round"] for r in opt]
    text = (f"**Optimismus kann sehr spät kommen.** Nach Runde 100 steigt die Lücke von optimistischem Hedge noch einmal, je nach δ auf {de(min(r['peak_gap'] for r in opt), 2)} bis "
            f"{de(max(r['peak_gap'] for r in opt), 2)}. Bei den {len(opt)} gemessenen δ liegt δ mal Runde dieser Spitze zwischen {de(min(products), 0)} und {de(max(products), 0)}: je kleiner δ, desto später. ")
    if not_there:
        text += f"Bei {len(not_there)} von {len(opt)} δ liegt die Lücke am Ende der Rechnung (Runde {count(C.SLOW_ROUNDS)}) noch nicht unter 10⁻³; auch bei den übrigen ist nur bis dorthin geprüft. "
    ogda_since = [r["since"] for r in ogda if r["since"] is not None]
    if len(ogda_since) == len(ogda):
        text += f"OGDA bleibt in allen {len(ogda)} Spielen ab spätestens Runde {count(max(ogda_since))} bis zum Ende der Rechnung darunter."
    else:
        text += f"OGDA ist in {len(ogda_since)} von {len(ogda)} Spielen angekommen."
    return "warning", text


def e3_rows(data: dict) -> list:
    return data["zaeh"]


FORWARD = (A.OPT, A.OGDA, A.PRM, A.PRM_ALT)   # Verfahren mit Blick nach vorn (Extragradient zählt nicht dazu)


def run_label(method: str, eta) -> str:
    name = {A.OGDA: "OGDA", A.OPT: "optimistisches Hedge", A.PRM: "vorhersagendes RM+ (gleichzeitig)", A.PRM_ALT: "vorhersagendes RM+ (abwechselnd)"}.get(method, C.METHOD_NAMES[method])
    return name if eta is None else f"{name} mit η = {de(eta, 2)}"


def verdict_e3(rows: list) -> tuple[str, str]:
    """Nur die Läufe mit Blick nach vorn; nennt, welche nach der letzten Rundenzahl unter 10⁻³ liegen und welche nicht (mit RM+ ohne Vorhersage als Vergleich)."""
    last = str(max(C.TOUGH_CHECKPOINTS))
    forward = [r for r in rows if r["method"] in FORWARD]
    there = [r for r in forward if r["gaps"][last] < C.TOL]
    stuck = [r for r in forward if r["gaps"][last] >= C.TOL]
    text = f"**Optimismus ist nicht gleich Optimismus.** Von {len(forward)} Läufen mit Blick nach vorn liegen nach {count(int(last))} Runden {len(there)} unter 10⁻³."
    if there:
        text += " Angekommen: " + ", ".join(run_label(r["method"], r["eta"]) for r in there) + "."
    if stuck:
        text += " Nicht angekommen: " + ", ".join(f"{run_label(r['method'], r['eta'])} (Lücke {gap_text(r['gaps'][last])})" for r in stuck) + "."
    plain = [r for r in rows if r["method"] == A.RM]
    if plain:
        text += f" Zum Vergleich RM+ ohne Vorhersage: {gap_text(plain[0]['gaps'][last])}."
    return "warning", text


def load_data() -> dict | None:
    if not DATA_FILE.exists():
        return None
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))
