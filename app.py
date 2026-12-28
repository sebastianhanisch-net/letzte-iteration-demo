"""Kreisen abstellen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei Lerner spielen dasselbe Matrixspiel Runde für Runde gegeneinander. Bei Hedge kreist die Strategie der letzten Runde um das Gleichgewicht; die Demo zeigt, ob und wann ein Blick nach vorn
(optimistisches Hedge, optimistischer Gradientenabstieg) bzw. ein Probeschritt (Extragradient) das Kreisen abstellt.

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import lit_algorithm as A
import lit_constants as C
import lit_evaluation as ev
from lit_layout import dunkles_design, kopf_css
from lit_pdf_export import bericht
from lit_presets import (
    SETTING_SPECS,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from lit_visualization import build_gap, build_path, build_slow

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Kreisen abstellen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner="Spiele die Runden …", max_entries=20)
def _analysis(settings):
    return ev.analyse(settings)


@st.cache_data(show_spinner=False)
def _data():
    return ev.load_data()


def _show(verdict):
    kind, text = verdict
    getattr(st, kind)(text)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in lit_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🌀 Kreisen abstellen")
st.markdown(
    """
**Zwei Spieler wählen gleichzeitig eine Möglichkeit; die Zeile zahlt, die Spalte kassiert, und beide lernen Runde für Runde aus dem Ergebnis.** Das Ziel ist das **Gleichgewicht**: ein Paar von Mischungen, bei dem keiner durch Abweichen
gewinnt. In den hier gemessenen Zufallsspielen ohne reines Gleichgewicht **kreist** ein einfacher Lerner (**Hedge**) nur darum, statt anzukommen. Die Frage: **Lässt sich das Kreisen der letzten Runde abstellen?** Kurz: oft ja, mit einem Blick nach vorn; aber nicht mit jedem Verfahren, nicht mit jeder
Schrittweite und nicht garantiert schnell.

Weiter unten: **🔬 drei Experimente** (Schrittweite, langsames 2 × 2, zähes 3 × 3), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert Kreisen abstellen", expanded=True):
    st.markdown(
        """
| Begriff | Was er hier bedeutet |
|---|---|
| **Mischung** | Jede Seite spielt jede Möglichkeit mit einer Wahrscheinlichkeit, zum Beispiel 3 von 4 Mal die erste. |
| **Lücke** (Ausbeutbarkeit) | Wie viel beide Seiten zusammen gewinnen könnten, wenn jede genau auf die Mischung der anderen antwortet. Null genau im Gleichgewicht. |
| **Hedge** | Wahrscheinlichkeit proportional zum Startwert mal exp(η · Summe aller bisherigen Gewinne). Die **Schrittweite η** sagt, wie stark neue Ergebnisse wiegen. |
| **Optimistisches Hedge** | Wie Hedge, aber jeder Schritt rechnet mit „zweimal der neue Gewinn minus der vorige“: als Vorhersage, dass die nächste Runde ähnlich ausfällt (Blick nach vorn). Der erste Schritt gleicht Hedge. |
| **OGDA** | Optimistischer Gradientenabstieg: derselbe Blick nach vorn, aber die Schritte liegen auf den Wahrscheinlichkeiten selbst; was aus dem gültigen Bereich ragt, wird abgeschnitten (Projektion). |
| **Extragradient** | Erst ein Probeschritt, dann der echte Schritt mit den Gewinnen des Probepunkts; er braucht zwei Auswertungen je Runde und ist **kein** Regret-Verfahren. |
| **Letzte Runde / Durchschnitt** | Die Mischung der Runde t selbst bzw. das Mittel aller Mischungen bis Runde t. |

**Von Hand, „Gerade oder Ungerade“:** Die Zeile zahlt 1, wenn beide dasselbe wählen, sonst bekommt sie 1. Start: Zeile (0,75; 0,25), Spalte (0,5; 0,5), η = 1. Schritt 1 ist bei Hedge und optimistischem Hedge gleich: die Spalte geht auf 73 % für Möglichkeit 1,
die Zeile bewegt sich noch nicht. Nach Schritt 2 trennen sie sich: Hedge setzt die Zeile auf 54 % für Möglichkeit 1, optimistisches Hedge auf 32 %, weil es auf den neuesten Gewinn schon vorausgreift.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    game_key = st.selectbox("Spiel", list(C.GAMES), format_func=C.GAMES.get, key="game_select", help="Zufallsspiele haben Einträge gleichverteilt in [0, 1); die zwei Beispielspiele stammen aus der Literatur.")
    fest = game_key not in C.RANDOM_GAMES
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, disabled=fest, help="Wirkt bei Zufallsspielen: Matrix und Start. Die Beispielspiele sind fest und starten gleichverteilt.")
    st.button("🎲 Neues Zufallsspiel", width="stretch", on_click=randomize_seed, disabled=fest)
    eta = st.select_slider("Schrittweite η", C.ETAS, key="eta_slider", format_func=lambda v: ev.de(v, 2).rstrip("0").rstrip(","), help="Wie stark neue Ergebnisse wiegen. Alle vier Verfahren benutzen dieselbe Schrittweite.")
    rounds = st.select_slider("Runden", C.ROUNDS, key="rounds_slider", format_func=ev.count, help="Bei 30.000 Runden dauert die Rechnung einige Sekunden.")

sync_query_params({key: st.session_state[key] for key in SETTING_SPECS})

settings = ev.Settings(game_key, int(seed), float(eta), int(rounds))
a = _analysis(settings)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
saddle_text = "hat ein reines Gleichgewicht (Sattelpunkt)" if a.saddle else "hat kein reines Gleichgewicht"
st.caption(f"Spiel: {C.GAMES[settings.game]}, {saddle_text}. Schrittweite η = {ev.de(settings.eta, 2).rstrip('0').rstrip(',')}, {ev.count(settings.rounds)} Runden. Lücke der Strategien der letzten Runde; 0 = Gleichgewicht.")
for col, method in zip(st.columns(4), ev.MAIN_METHODS):
    res = a.results[method]
    col.metric(C.SHORT_NAMES[method], ev.gap_text(res.final), help=f"Lücke der letzten Runde; {C.METHOD_NAMES[method]}.")
    col.caption(ev.arrival_text(res, settings.rounds))
st.plotly_chart(build_gap(a), width="stretch", key="gap_chart")
st.caption(f"Beide Achsen logarithmisch; Werte unter 10⁻¹⁶ sind dort gezeichnet. Lang gestrichelt: der Durchschnitt aller Mischungen von Hedge, Lücke nach {ev.count(settings.rounds)} Runden {ev.gap_text(float(a.avg_gap[-1]))}.")
if st.button("📄 PDF erstellen", key="pdf_make"):
    zeilen = [("Spiel", C.GAMES[settings.game])]
    if settings.game in C.RANDOM_GAMES:
        zeilen.append(("Zufalls-Seed", str(settings.seed)))
    zeilen += [("Schrittweite", ev.de(settings.eta, 2)), ("Runden", ev.count(settings.rounds))]
    zeilen += [(C.METHOD_NAMES[m], f"Lücke {ev.gap_text(a.results[m].final)}, {ev.arrival_text(a.results[m], settings.rounds)}") for m in ev.MAIN_METHODS]
    st.session_state["pdf_bytes"] = (settings, bericht("Kreisen abstellen", zeilen, ev.verdict_main({m: a.results[m].final for m in ev.MAIN_METHODS}, a.saddle, settings.rounds)[1]))
pdf = st.session_state.get("pdf_bytes")
if pdf and pdf[0] == settings:
    st.download_button("⬇️ PDF herunterladen", pdf[1], file_name="letzte-iteration-demo.pdf", mime="application/pdf", key="pdf_download")

st.markdown("**Der Weg der Mischung**")
st.plotly_chart(build_path(a), width="stretch", key="path_chart")
st.caption(f"Die ersten {ev.count(min(C.PATH_ROUNDS, settings.rounds))} Runden von Hedge und optimistischem Hedge. " + ("Beim 2 × 2 steht hier je die erste Möglichkeit beider Seiten." if len(a.game.x0) == 2 else "Nur die ersten zwei Möglichkeiten der Zeile; die übrigen ergänzen auf 100 %."))
with st.expander("Das Spiel in Zahlen"):
    st.dataframe([{"": f"Zeile {i + 1}", **{f"Spalte {j + 1}": ev.de(v, 3) for j, v in enumerate(row)}, "Start Zeile": ev.de(a.game.x0[i], 3)} for i, row in enumerate(a.game.A)], hide_index=True, width="stretch")
    st.caption("Eintrag: was die Zeile an die Spalte zahlt. Start der Spalte: " + "; ".join(ev.de(v, 3) for v in a.game.y0) + ".")
    if a.equilibrium is not None:
        x, y, value = a.equilibrium
        st.caption("Exaktes Gleichgewicht: Zeile (" + "; ".join(ev.de(v, 3) for v in x) + "), Spalte (" + "; ".join(ev.de(v, 3) for v in y) + f"), Wert {ev.de(value, 3)}.")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Lässt sich das Kreisen abstellen?")
_show(ev.verdict_main({m: a.results[m].final for m in ev.MAIN_METHODS}, a.saddle, settings.rounds))
st.markdown(
    """
**Was bewiesen ist, mit Voraussetzungen** (die Messungen oben gehören nicht dazu, sie zeigen nur einzelne Spiele):

| Verfahren | Aussage aus der Literatur |
|---|---|
| Hedge | Hat das Spiel ein Gleichgewicht, in dem alle Möglichkeiten gespielt werden, und startet man woanders, kommt Hedge ihm mit genauen Rückmeldungen nie beliebig nah (Mertikopoulos u. a. 2019, Korollar). |
| Optimistisches Hedge | Bei genau einem Gleichgewicht, Einträgen in [−1, 1], gleichverteiltem Start und η ≤ 1/8 konvergiert die letzte Runde; wie schnell, hängt vom Spiel ab (Wei u. a. 2021, Satz 3). |
| OGDA | Konvergiert bei η ≤ 1/(8L) auch bei mehreren Gleichgewichten; L ist die größte Singulärzahl der Matrix (Wei u. a. 2021, Sätze 5 und 8). |
| Extragradient | Konvergiert in jedem Matrixspiel bei genügend kleiner Schrittweite (Mertikopoulos u. a. 2019), ist aber kein Regret-Verfahren: gegen beliebige Gegner kann sein Regret linear wachsen (Wei u. a. 2021, § 2). |
"""
)

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

data = _data()
if data is None:
    st.warning("Die vorgerechneten Messreihen (data/lit_messungen.json) fehlen; sie entstehen mit `python tools/make_tables.py`. Die Experimente zeigen sie.")
else:
    st.subheader("🔬 Experiment 1: Die Schrittweite entscheidet mit")
    st.caption(f"Zufallsspiele mit Zufallsstart, je Größe {len(C.GRID_SEEDS)} Spiele, {ev.count(C.GRID_ROUNDS)} Runden. Gezählt: letzte Runde mit Lücke unter 10⁻³. "
               "„ohne Sattelpunkt“: nur die Spiele ohne reines Gleichgewicht.")
    rows1 = ev.e1_rows(data)
    sizes = sorted({r["n"] for r in rows1})
    etas = sorted({r["eta"] for r in rows1})
    table1 = []
    for m in ev.MAIN_METHODS:
        for e in etas:
            row = {"Verfahren": C.METHOD_NAMES[m], "η": ev.de(e, 1)}
            for n in sizes:
                c = next(r for r in rows1 if r["n"] == n and r["method"] == m and r["eta"] == e)
                row[f"{n} × {n}: angekommen"] = f"{c['reached']} von {c['games']}"
                row[f"{n} × {n}: ohne Sattelpunkt"] = f"{c['reached_no_saddle']} von {c['games_no_saddle']}"
            table1.append(row)
    st.dataframe(table1, hide_index=True, width="stretch", height=38 * (len(table1) + 1))
    _show(ev.verdict_e1(rows1))

    st.subheader("🔬 Experiment 2: Ein 2 × 2, in dem es sehr lange dauert")
    st.markdown("Die Matrix ist **[[0,5 + δ; 0,5], [0; 1]]** (Cai u. a. 2024): im Gleichgewicht spielt die Zeile fast immer die erste Möglichkeit, je kleiner δ, desto mehr. Gleichverteilter Start, η = 0,1.")
    rows2 = ev.e2_rows(data)
    st.plotly_chart(build_slow(rows2), width="stretch", key="slow_chart")
    st.dataframe([{"δ": f"{r['delta']:g}".replace(".", ","), "Verfahren": C.SHORT_NAMES[r["method"]],
                   "größte Lücke nach Runde 100": ev.de(r["peak_gap"], 3), "in Runde": ev.count(r["peak_round"]),
                   "unter 10⁻³ bis zum Ende ab Runde": "nicht bis " + ev.count(C.SLOW_ROUNDS) if r["since"] is None else ev.count(r["since"])} for r in rows2], hide_index=True, width="stretch")
    _show(ev.verdict_e2(rows2))
    st.info("Bewiesen, hier nicht nachgerechnet: Für optimistisches FTRL (auch mit Entropie, also eine Form des optimistischen Hedge) mit konstanter Schrittweite η ≤ 1/(4L), gleichverteiltem Start und genügend kleinem δ gibt es eine späte Runde "
            "(mindestens von der Größenordnung 1/(η·L·δ)), in der die Lücke mindestens so groß ist wie eine Konstante ohne δ (Cai u. a. 2024, Satz 1; L ist eine Konstante des Verfahrens). Die Demo rechnet eine verwandte Form, die sich im ersten Schritt unterscheidet; "
            "ihre Zahlen oben sind eine eigene Messung.")

    st.subheader("🔬 Experiment 3: Optimismus ist nicht gleich Optimismus")
    st.markdown(
        "Die Matrix ist **[[3; 0; −3], [0; 3; −4], [0; 0; 1]]** (Cai u. a. 2025). Regret Matching+ braucht keine Schrittweite; das **vorhersagende** RM+ rechnet den letzten Regret als Blick nach vorn dazu, gleichzeitig oder abwechselnd. "
        "Die Einträge reichen bis 4: Der Satz zum optimistischen Hedge (Einträge in [−1, 1]) gilt hier nicht unmittelbar. Der Satz zu OGDA verlangt η ≤ 1/(8L) = 0,021; darunter liegt nur der Lauf mit η = 0,02."
    )
    rows3 = ev.e3_rows(data)
    st.dataframe([{"Verfahren": C.METHOD_NAMES[r["method"]], "η": "–" if r["eta"] is None else ev.de(r["eta"], 2),
                   **{f"nach {ev.count(t)}": ev.gap_text(r["gaps"][str(t)]) for t in C.TOUGH_CHECKPOINTS}} for r in rows3], hide_index=True, width="stretch", height=38 * (len(rows3) + 1))
    _show(ev.verdict_e3(rows3))
    st.info("Aus der Literatur: In diesem Spiel bleibt die Lücke von Regret Matching+, abwechselndem RM+ und vorhersagendem RM+ auch nach 100.000 Runden in der Größenordnung 10⁻¹ (numerische Beobachtung von Cai u. a. 2025, kein Satz); abwechselndes vorhersagendes RM+ kommt in ihren Rechnungen dort an (ebenfalls kein Satz). "
            "Regret Matching+ konvergiert bei einem strikten Gleichgewicht (Satz 1 ebenda), und zwei Abwandlungen, Extragradient RM+ und Smooth Predictive RM+, konvergieren bei genügend kleiner Schrittweite in jedem Matrixspiel (Sätze 2 und 5); diese beiden sind hier nicht gebaut.")

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Volle Rückmeldung** | Beide Seiten sehen, was jede Möglichkeit gebracht hätte. Wer nur sein eigenes Ergebnis erfährt, braucht andere Verfahren; hier nicht gemessen. |
| **Nullsumme** | Was die eine Seite zahlt, kassiert die andere. In anderen Spielen sagt diese Demo nichts. |
| **Matrixspiel ohne aufeinanderfolgende Züge** | Spiele mit Spielbaum und verdeckter Information haben eigene Verfahren; hier nicht gebaut. |
| **Beide nutzen dasselbe Verfahren** | Gegen einen Gegner, der anders lernt oder ausnutzt, gelten die Zahlen nicht. |
| **Die gemessenen Spiele** | Zufallsspiele 3 × 3 und 5 × 5 mit gleichverteilten Einträgen und zwei Beispielmatrizen. Andere Spiele können sich anders verhalten. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Spiel.** Matrix $A$ (Zeile × Spalte). Die Zeile wählt die Mischung $x$ und will $x^\top A y$ klein halten, die Spalte wählt $y$ und will es groß haben. Gewinne je Möglichkeit: $g_x = -Ay$ und $g_y = A^\top x$.

**Lücke (Ausbeutbarkeit).** $\mathrm{gap}(x,y) = \max_j (A^\top x)_j - \min_i (Ay)_i \ge 0$, null genau im Gleichgewicht.

**Hedge.** $x_{t+1} \propto x_t \cdot \exp(\eta\, g_x^t)$. **Optimistisches Hedge** (mit Vorhersage): $x_{t+1} \propto x_t \cdot \exp\big(\eta\,(2g_x^t - g_x^{t-1})\big)$, mit $g^0 = g^1$ (der erste Schritt gleicht Hedge). Für $y$ entsprechend.

**Extragradient.** Probeschritt $x' \propto x_t \exp(\eta\, g_x(y_t))$ (ebenso $y'$), dann $x_{t+1} \propto x_t \exp(\eta\, g_x(y'))$.

**OGDA** mit zwei Folgen: $x_t = \Pi(\hat x_t + \eta\, g^{t-1})$, $\hat x_{t+1} = \Pi(\hat x_t + \eta\, g^t)$; $\Pi$ ist die euklidische Projektion auf den Simplex.

**Regret Matching+.** $R_{t+1} = [R_t + r_t]^+$ mit dem momentanen Regret $r_t = g^t - \langle g^t, x_t\rangle \mathbf 1$; $x_{t+1} \propto R_{t+1}$. **Vorhersagend:** $x_{t+1} \propto [R_{t+1} + r_t]^+$. Ist der Vektor null: gleichverteilt. **Abwechselnd:** die Spalte sieht schon $x_{t+1}$.

**Literatur.** Mertikopoulos, Lecouat, Zenati, Foo, Chandrasekhar, Piliouras: *Optimistic Mirror Descent in Saddle-Point Problems: Going the Extra (Gradient) Mile*, ICLR 2019 (arXiv 1807.02629).
Wei, Lee, Zhang, Luo: *Linear Last-iterate Convergence in Constrained Saddle-point Optimization*, ICLR 2021 (arXiv 2006.09517).
Cai, Farina, Grand-Clément, Kroer, Lee, Luo, Zheng: *Fast Last-Iterate Convergence of Learning in Games Requires Forgetful Algorithms*, NeurIPS 2024 (arXiv 2406.10631).
Dieselben Autoren: *Last-Iterate Convergence Properties of Regret-Matching Algorithms in Games*, ICLR 2025 (arXiv 2311.00676).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Spieltheorie: von Nash bis Myerson-Satterthwaite](https://sebastianhanisch.net/konzepte-spieltheorie.html)."
)
