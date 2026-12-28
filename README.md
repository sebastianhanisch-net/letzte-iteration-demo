# Kreisen abstellen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-letzte-iteration-demo.streamlit.app/)**

Konzepte-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“, ein Einzelstück zur Spieltheorie. Sie schließt an die Demo `nullsummenspiel-demo` an: Dort findet der **Durchschnitt** der Lernverfahren das Gleichgewicht, die **letzte Runde** meist nicht. Hier lautet die Frage:

**Lässt sich das Kreisen der letzten Runde abstellen?**

## Warum dieses Problem

Wer mit Hedge (multiplikativen Gewichten) lernt, kommt in den hier gemessenen Zufallsspielen ohne reines Gleichgewicht am Ende nicht an, sondern kreist darum: Die Lücke der letzten Runde bleibt groß, obwohl der Durchschnitt aller Runden klein wird. Gemessen im Standardfall der App (Zufallsspiel 3 × 3, Zufalls-Seed 13, η = 0,5, 10.000 Runden): Lücke von Hedge 0,514, Lücke seines Durchschnitts 0,0047. Zwischen Runde 1.000 und 10.000 schwankt die Lücke von Hedge zwischen 0,116 und 0,810.

Die kurze Antwort: **oft ja, mit einem Blick nach vorn; aber nicht mit jedem Verfahren, nicht mit jeder Schrittweite und nicht garantiert schnell.**

## Modell

Zwei Spieler wählen gleichzeitig; A[i, j] ist, was die Zeile an die Spalte zahlt. Beide sehen nach jeder Runde, was jede Möglichkeit gebracht hätte, und aktualisieren gleichzeitig (Ausnahme: die abwechselnde Variante von Regret Matching+). Die **Lücke** (Ausbeutbarkeit) ist max(Aᵀx) − min(Ay); sie ist null genau im Gleichgewicht. „Angekommen“ heißt hier: Lücke der letzten Runde unter 10⁻³.

Die Formeln stehen im Expander **📐 Mathematische Formulierung** der App und in `lit_algorithm.py`.

| Verfahren | Kurz | Schrittweite |
|---|---|---|
| Hedge | Wahrscheinlichkeit ∝ Start · exp(η · Summe der Gewinne) | ja |
| Optimistisches Hedge | wie Hedge, je Schritt mit 2 · neuer minus voriger Gewinn; der erste Schritt gleicht Hedge | ja |
| OGDA | optimistischer Gradientenabstieg mit Projektion auf den Simplex | ja |
| Extragradient | Probeschritt, dann Schritt mit dem dort gemessenen Gewinn; zwei Auswertungen je Runde, kein Regret-Verfahren | ja |
| Regret Matching+ (auch vorhersagend, abwechselnd) | nur im Experiment 3 | nein |

## Methodik

- Runde 1 ist der Start. Zufallsspiele: Einträge gleichverteilt in [0, 1), Start zufällig (SplitMix64, `lit_rng.py`). Die zwei Beispielmatrizen starten gleichverteilt, wie in den Quellen.
- Die Messreihen der Experimente sind mit `tools/make_tables.py` vorgerechnet (`data/lit_messungen.json`); `tests/test_claims.py` rechnet eine Probe nach.
- Experiment 1: 40 Zufalls-Seeds (1000 bis 1039) je Größe (3 × 3 und 5 × 5), 10.000 Runden, η = 0,1 / 0,5 / 2 / 8. Experiment 2: vier δ, 100.000 Runden, η = 0,1. Experiment 3: ein 3 × 3, 100.000 Runden.

## Befunde (gemessen, keine Behauptungen)

### Mini-Instanz von Hand

„Gerade oder Ungerade“, Start Zeile (0,75; 0,25), Spalte (0,5; 0,5), η = 1: Schritt 1 ist bei Hedge und optimistischem Hedge gleich (die Spalte geht auf 73 % für Möglichkeit 1, die Zeile bewegt sich nicht). Nach Schritt 2 steht die Zeile bei Hedge auf 54 % für Möglichkeit 1, bei optimistischem Hedge auf 32 % (`tests/test_algorithm.py`).

### Experiment 1: Die Schrittweite entscheidet mit

Spiele mit letzter Runde unter 10⁻³ (von 40). Bei 3 × 3 haben 15 von 40 Spielen einen **Sattelpunkt** (reines Gleichgewicht), bei 5 × 5 keines.

| Verfahren | η | 3 × 3 (von 40) | davon ohne Sattelpunkt (von 25) | 5 × 5 (von 40) |
|---|---|---|---|---|
| Hedge | 0,1 | 15 | 0 | 0 |
| Hedge | 0,5 | 15 | 0 | 0 |
| Hedge | 2,0 | 15 | 0 | 0 |
| Hedge | 8,0 | 15 | 0 | 0 |
| Optimistisches Hedge | 0,1 | 15 | 0 | 1 |
| Optimistisches Hedge | 0,5 | 36 | 21 | 20 |
| Optimistisches Hedge | 2,0 | 37 | 22 | 33 |
| Optimistisches Hedge | 8,0 | 16 | 1 | 2 |
| OGDA | 0,1 | 37 | 22 | 36 |
| OGDA | 0,5 | 40 | 25 | 40 |
| OGDA | 2,0 | 18 | 3 | 2 |
| OGDA | 8,0 | 15 | 0 | 0 |
| Extragradient | 0,1 | 15 | 0 | 1 |
| Extragradient | 0,5 | 36 | 21 | 19 |
| Extragradient | 2,0 | 39 | 24 | 36 |
| Extragradient | 8,0 | 20 | 5 | 10 |

- **Hedge** ist in 0 von 260 Läufen ohne Sattelpunkt angekommen (3 × 3 und 5 × 5, alle vier Schrittweiten). Angekommen ist es nur in Spielen mit Sattelpunkt.
- **Zu klein** heißt: in 10.000 Runden nicht fertig (optimistisches Hedge bei η = 0,1 im 5 × 5: 1 von 40). **Zu groß** heißt: es kommt wieder selten an (η = 8: 2 von 40).
- Dieselbe Zahl η ist bei OGDA ein anderer Schritt als bei den multiplikativen Verfahren. Die Zahlen vergleichen Verfahren nur an diesen vier Werten, nicht jedes bei seiner besten Schrittweite.
- Gegenprobe mit den Zufalls-Seeds 5000 bis 5039 (Scratch-Lauf, nicht im Repo): Hedge ohne Sattelpunkt wieder 0; 5 × 5 optimistisches Hedge bei η = 0,5 in 23 statt 20 und bei η = 2 in 33 von 40. Die Zahlen gelten deshalb nur für diese Spiele, nicht auf die letzte Stelle.

### Experiment 2: Ein 2 × 2, in dem es sehr lange dauert

A = [[0,5 + δ; 0,5], [0; 1]] (Cai u. a. 2024), η = 0,1, gleichverteilter Start.

| δ | Verfahren | größte Lücke nach Runde 100 | in Runde | unter 10⁻³ bis Runde 100.000 ab Runde |
|---|---|---|---|---|
| 0,1 | Optimistisches Hedge | 0,425 | 548 | 52.244 |
| 0,05 | Optimistisches Hedge | 0,458 | 1.055 | 99.884 |
| 0,01 | Optimistisches Hedge | 0,485 | 5.199 | nicht bis 100.000 |
| 0,005 | Optimistisches Hedge | 0,489 | 10.388 | nicht bis 100.000 |
| 0,1 | OGDA | 0,103 | 130 | 3.119 |
| 0,05 | OGDA | 0,053 | 226 | 3.095 |
| 0,01 | OGDA | 0,011 | 995 | 2.763 |
| 0,005 | OGDA | 0,005 | 1.957 | 3.232 |

„Ab Runde“ gilt nur bis zum Ende der Rechnung: Länger gerechnet steigt die Lücke des optimistischen Hedge bei δ = 0,05 wieder über 10⁻³ (0,00165 in Runde 100.322).

Bei diesen vier δ liegt δ mal Runde der späten Spitze des optimistischen Hedge zwischen 52 und 55, die Höhe der Spitze bei 0,42 bis 0,49. Die späte Spitze ist also fast gleich hoch und kommt umso später, je kleiner δ.

### Experiment 3: Optimismus ist nicht gleich Optimismus

A = [[3; 0; −3], [0; 3; −4], [0; 0; 1]] (Cai u. a. 2025). Lücke der letzten Runde:

| Verfahren | η | nach 100 | nach 1.000 | nach 10.000 | nach 100.000 |
|---|---|---|---|---|---|
| Hedge | 0,05 | 0,907 | 3,712 | 1,133 | 5,000 |
| Hedge | 0,20 | 0,979 | 1,000 | 1,000 | 1,000 |
| Optimistisches Hedge | 0,05 | 0,872 | 0,503 | 0,013 | unter 10⁻¹² |
| Optimistisches Hedge | 0,20 | 0,162 | 0,0013 | unter 10⁻¹² | unter 10⁻¹² |
| OGDA (Gradientenabstieg) | 0,05 | 0,065 | 3,8·10⁻⁶ | unter 10⁻¹² | unter 10⁻¹² |
| OGDA (Gradientenabstieg) | 0,20 | 0,844 | 0,844 | 0,844 | 0,844 |
| Extragradient | 0,05 | 0,872 | 0,497 | 0,013 | unter 10⁻¹² |
| Extragradient | 0,20 | 0,194 | 0,0016 | unter 10⁻¹² | unter 10⁻¹² |
| OGDA (Gradientenabstieg) | 0,02 | 0,247 | 0,042 | 2,6·10⁻⁹ | unter 10⁻¹² |
| Regret Matching+ | – | 0,946 | 0,942 | 0,344 | 0,314 |
| Regret Matching+, abwechselnd | – | 0,234 | 0,313 | 0,093 | 0,125 |
| Vorhersagendes RM+ | – | 0,246 | 1,050 | 0,944 | 0,829 |
| Vorhersagendes RM+, abwechselnd | – | 1,2·10⁻⁵ | unter 10⁻¹² | unter 10⁻¹² | unter 10⁻¹² |

Die Vorhersage stellt bei gleichzeitigem Regret Matching+ das Kreisen hier nicht ab: Nach 100.000 Runden liegt die Lücke bei 0,829 (ohne Vorhersage 0,314); beides sind Einzelrunden schwankender Reihen. Vorhersagend und abwechselnd liegt sie schon nach 100 Runden bei 1,2·10⁻⁵. OGDA mit η = 0,2 bleibt in einem Zyklus (Lücke zwischen 0,46 und 1,52 nach Runde 1.000); die vier gleichen Werte 0,844 sind Stichproben desselben Zyklus. Die Einträge dieser Matrix reichen bis 4: Der Satz zum optimistischen Hedge (Einträge in [−1, 1]) gilt hier nicht unmittelbar. Der Satz zu OGDA verlangt η ≤ 1/(8L) = 0,021; darunter liegt nur der Lauf mit η = 0,02, und er kommt an.

## Befunde und Korrekturen gegenüber dem Plan

Plan und Vormessung liegen nicht in diesem Repo (`lernen-in-spielen-planung`). Alle Zahlen dieser README sind neu gemessen (andere Zufalls-Seeds, SplitMix64 auch für den Start).

- **OGDA „hängt“ nicht bei 1,44.** Die Vormessung las in mehreren Stichproben denselben Wert 1,44; tatsächlich läuft OGDA mit η = 0,2 in einem Zyklus mit Lücke zwischen 0,46 und 1,52. Die Vormessung zählte die Runden um eins versetzt, hier liegen die Stichproben bei 0,844.
- **In den Zufallsspielen kreist Hedge nur ohne reines Gleichgewicht.** Im 3 × 3 haben 15 von 40 Zufallsspielen einen Sattelpunkt; dort kommt Hedge an.
- **Die Vormessung war bei optimistischem Hedge auf 5 × 5 zu günstig:** η = 0,5 dort 15 von 20 (75 %), hier 20 von 40 (50 %); η = 2 dort 18 von 20 (90 %), hier 33 von 40 (82,5 %). Die Richtung bleibt.
- **OGDA (neu gemessen auf Zufallsspielen)** ist bei η = 0,5 in allen 80 Spielen angekommen, bei η = 2 aber nur in 18 (3 × 3) bzw. 2 (5 × 5).
- Die 2 × 2- und 3 × 3-Werte der Vormessung (RM+ 0,31, vorhersagend 0,83, vorhersagend abwechselnd 0, optimistisches Hedge bei δ = 0,01 nach 10.000 Runden 0,41) sind bestätigt.
- Das Wegbild zeigt beim 2 × 2 je die erste Möglichkeit beider Seiten (die ersten zwei Wahrscheinlichkeiten der Zeile wären dort eine Strecke).
- Die App bietet höchstens 30.000 Runden (Rechenzeit); vorgerechnet sind Experiment 1 mit 10.000, Experiment 2 und 3 mit 100.000 Runden.

## Was bewiesen ist (Literatur, hier nicht nachgerechnet)

- Hedge: In bilinearen Spielen mit innerem Gleichgewicht kommt einfacher Mirror Descent (also auch Hedge) von einem anderen Start mit genauen Rückmeldungen nie beliebig nah heran (Mertikopoulos u. a., ICLR 2019, Korollar; arXiv 1807.02629).
- Optimistisches Hedge: Bei eindeutigem Gleichgewicht, Einträgen in [−1, 1], gleichverteiltem Start und η ≤ 1/8 konvergiert die letzte Runde, mit spielabhängigen Konstanten; OGDA konvergiert bei η ≤ 1/(8L) auch ohne Eindeutigkeit (Wei u. a., ICLR 2021, Sätze 3, 5 und 8; arXiv 2006.09517).
- Für optimistisches FTRL gibt es in der 2 × 2-Familie bei η ≤ 1/(4L), gleichverteiltem Start und kleinem δ eine späte Runde mit einer von δ unabhängigen Lücke (Cai u. a., NeurIPS 2024, Satz 1; arXiv 2406.10631).
- Extragradient konvergiert in jedem bilinearen Spiel bei genügend kleiner Schrittweite (Mertikopoulos u. a. 2019), hat aber gegen beliebige Gegner linearen Regret (Wei u. a. 2021, § 2).
- Regret Matching+ und vorhersagendes RM+ bleiben in der 3 × 3-Matrix in der Größenordnung 10⁻¹ (numerische Beobachtung, kein Satz); RM+ konvergiert bei striktem Gleichgewicht, Extragradient RM+ und Smooth Predictive RM+ bei genügend kleiner Schrittweite in jedem Matrixspiel (Cai u. a., ICLR 2025, Sätze 1, 2 und 5; arXiv 2311.00676). Die beiden letzten sind hier nicht gebaut.

## Ehrliche Grenzen

- Nullsummen-Matrixspiele mit voller Rückmeldung; keine Spielbäume, keine Bandit-Rückmeldung, keine allgemeinen Spiele.
- Die Schrittweite ist konstant und wird nicht angepasst.
- Die Zahlen gelten für die genannten Spiele, Starts und Rundenzahlen. „Angekommen“ ist eine Schwelle (10⁻³), kein Beweis.
- Bei großen Schrittweiten können die Bahnen sehr empfindlich sein: Im zähen 3 × 3 (Extragradient, η = 2) wächst eine Störung des Starts von 10⁻¹⁵ innerhalb von 150 Runden auf eine messbare Größe. Einzelne Zahlen dort können auf anderer Hardware abweichen.

## Verifikation

- **Kern gegen Handrechnung** auf der Mini-Instanz (`tests/test_algorithm.py`), Randfälle (`tests/test_edge_cases.py`).
- **Orakel** (`tests/test_oracle_lernen.py`): Schleifenfassungen ohne NumPy aller acht Verfahren (Hedge und Extragradient in Summenform, OGDA mit Projektion per Bisektion), eine `decimal`-Rechnung für das 2 × 2 bei δ = 0,01 (40 Stellen) und ein lineares Programm (scipy, nur in den Tests) für die exakten Gleichgewichte, ihre Eindeutigkeit und die Lücke.
- **Aussagen** (`tests/test_claims.py`): Zahlen der README und der App gegen die Messdatei und eine Neurechnung einer Probe.
- **Oberfläche:** AppTest für jedes Preset, jedes Spiel, die Reglerränder, PDF und Permalink; Layout, Footer, Laufzeit-Importe, `modul_frisch`.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App |
| `lit_algorithm.py` | Die Lernverfahren (NumPy, im Stapel), Lücke, Projektion, Sattelpunkt |
| `lit_constants.py` | Spiele, Regler, Schwellen, Presets |
| `lit_evaluation.py` | Kennzahlen, Verdikte, Auswertung der Messreihen |
| `lit_layout.py` | Fester Kopf (Stylesheet) |
| `lit_pdf_export.py` | PDF-Bericht |
| `lit_presets.py` | Permalink, Presets, Zufalls-Seed |
| `lit_rng.py` | SplitMix64 (plattformfest) |
| `lit_scenario.py` | Zufallsspiele und Beispielmatrizen |
| `lit_visualization.py` | Plotly-Abbildungen |
| `modul_frisch.py` | Hilfsmodule nach einem Update neu laden |
| `tools/make_tables.py` | Messreihen rechnen |
| `data/lit_messungen.json` | Vorgerechnete Messreihen |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy |
| `tests/` | Prüfungen |

## Bewusst nicht umgesetzt

- Keine Regret-Schranken (siehe `nullsummenspiel-demo` und `noregret-demo`), keine Spielbäume, kein Chaos bei großer Schrittweite als eigenes Thema.
- Keine Extragradient- oder Smooth-Varianten von Regret Matching.
- Keine angepassten oder abnehmenden Schrittweiten.

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 17360
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Messreihen neu rechnen (einige Minuten): `python tools/make_tables.py`.

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Spieltheorie: von Nash bis Myerson-Satterthwaite](https://sebastianhanisch.net/konzepte-spieltheorie.html).
