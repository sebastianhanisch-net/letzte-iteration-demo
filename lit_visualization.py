"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import lit_algorithm as A
import lit_constants as C
from lit_evaluation import MAIN_METHODS


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=400):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)", separators=",.")
    return lock_axes(fig)


def _floor(values):
    return np.maximum(np.asarray(values, float), C.FLOOR)


_DASH = {A.HEDGE: "solid", A.OPT: "solid", A.OGDA: "dash", A.EG: "dot"}
_WIDTH = {A.HEDGE: 2.5, A.OPT: 3.0, A.OGDA: 2.0, A.EG: 2.0}


def build_gap(a):
    """Lücke der letzten Runde über die Runden (log-log), dazu gestrichelt der Durchschnitt von Hedge."""
    rounds = np.array(a.avg_rounds)
    fig = go.Figure()
    for m in MAIN_METHODS:
        gap = a.results[m].gap
        fig.add_trace(go.Scatter(x=rounds, y=_floor(gap[rounds - 1]), mode="lines", name=C.SHORT_NAMES[m], line=dict(color=C.COLORS[m], width=_WIDTH[m], dash=_DASH[m]),
                                 hovertemplate="Runde %{x}: %{y:.1e}<extra>" + C.SHORT_NAMES[m] + "</extra>"))
    fig.add_trace(go.Scatter(x=rounds, y=_floor(a.avg_gap), mode="lines", name="Hedge, Durchschnitt", line=dict(color=C.COLOR_HEDGE, width=1.5, dash="longdash"),
                             hovertemplate="Runde %{x}: %{y:.1e}<extra>Durchschnitt von Hedge</extra>"))
    fig.add_hline(y=C.TOL, line=dict(color="rgba(128,128,128,0.7)", width=1, dash="dot"), annotation_text="10⁻³", annotation_position="bottom left")
    fig.update_xaxes(type="log", title_text="Runde")
    fig.update_yaxes(type="log", title_text="Lücke der Runde", exponentformat="power")
    return _base(fig)


def path_axes(a) -> tuple[str, str]:
    """Achsen des Wegbilds: die ersten zwei Wahrscheinlichkeiten der Zeile; beim 2×2 je die erste Möglichkeit beider Seiten (sonst wäre der Weg eine Strecke)."""
    if len(a.game.x0) == 2:
        return "Zeile: Anteil Möglichkeit 1", "Spalte: Anteil Möglichkeit 1"
    return "Zeile: Anteil Möglichkeit 1", "Zeile: Anteil Möglichkeit 2"


def path_points(a, method):
    r = a.results[method]
    if len(a.game.x0) == 2:
        return r.path_x[:, 0], r.path_y[:, 0]
    return r.path_x[:, 0], r.path_x[:, 1]


def marker_point(a):
    """Gleichgewichtsmarke: exakt bei den festen Beispielen; sonst der letzte Punkt eines Verfahrens mit Lücke unter 10⁻⁶; sonst keine."""
    two = len(a.game.x0) == 2
    if a.equilibrium is not None:
        x, y, _ = a.equilibrium
        return (x[0], y[0] if two else x[1]), "Gleichgewicht (exakt)"
    good = [a.results[m] for m in MAIN_METHODS if a.results[m].final < 1e-6]
    if not good:
        return None, None
    best = min(good, key=lambda r: r.final)
    return (float(best.x[0]), float(best.y[0]) if two else float(best.x[1])), "Gleichgewicht (gemessen, Lücke unter 10⁻⁶)"


def build_path(a):
    fig = go.Figure()
    for m in (A.HEDGE, A.OPT):
        px, py = path_points(a, m)
        fig.add_trace(go.Scatter(x=px, y=py, mode="lines", name=C.SHORT_NAMES[m], line=dict(color=C.COLORS[m], width=1.5 if m == A.HEDGE else 2.5),
                                 hovertemplate="%{x:.3f} / %{y:.3f}<extra>" + C.SHORT_NAMES[m] + "</extra>"))
    start_x, start_y = path_points(a, A.HEDGE)
    fig.add_trace(go.Scatter(x=[start_x[0]], y=[start_y[0]], mode="markers", name="Start", marker=dict(symbol="circle-open", size=11, color=C.COLOR_EQ, line=dict(width=2))))
    point, label = marker_point(a)
    if point is not None:
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers", name=label, marker=dict(symbol="star", size=14, color=C.COLOR_EQ)))
    title_x, title_y = path_axes(a)
    fig.update_xaxes(range=[-0.02, 1.02], title_text=title_x, gridcolor="rgba(128,128,128,0.2)")
    fig.update_yaxes(range=[-0.02, 1.02], title_text=title_y, gridcolor="rgba(128,128,128,0.2)")
    return _base(fig, 440)


def build_slow(rows):
    """Experiment 2: Lücke der letzten Runde für vier δ; optimistisches Hedge durchgezogen, OGDA gestrichelt."""
    colors = {0.1: "#9ecae1", 0.05: "#6baed6", 0.01: "#3182bd", 0.005: "#08519c"}
    fig = go.Figure()
    for r in rows:
        opt = r["method"] == A.OPT
        xs, ys = zip(*r["points"])
        delta = f"{r['delta']:g}".replace(".", ",")
        fig.add_trace(go.Scatter(x=list(xs), y=_floor(ys), mode="lines", name=f"{'Optimist. Hedge' if opt else 'OGDA'}, δ = {delta}",
                                 line=dict(color=colors[r["delta"]] if opt else colors[r["delta"]], width=2.5 if opt else 1.5, dash="solid" if opt else "dot"),
                                 hovertemplate="Runde %{x}: %{y:.1e}<extra></extra>"))
    fig.add_hline(y=C.TOL, line=dict(color="rgba(128,128,128,0.7)", width=1, dash="dot"), annotation_text="10⁻³", annotation_position="bottom left")
    fig.update_xaxes(type="log", title_text="Runde")
    fig.update_yaxes(type="log", title_text="Lücke der Runde", exponentformat="power")
    return _base(fig, 440)
