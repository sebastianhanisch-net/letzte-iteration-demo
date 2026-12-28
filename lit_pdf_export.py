"""PDF-Bericht der aktuellen Einstellung (fpdf2, Standardschrift). Erst auf Klick erzeugt."""

from fpdf import FPDF

# Zeichen, die die Standardschrift (Latin-1) nicht kennt
ERSATZ = {
    "→": "->", "−": "-", "–": "-", "„": '"', "“": '"', "…": "...", "≥": ">=", "≤": "<=", "δ": "delta", "η": "eta", "·": "*", "×": "x",
    "⁻": "^-", "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
}


def latin1(text: str) -> str:
    for alt, neu in ERSATZ.items():
        text = text.replace(alt, neu)
    return text.encode("latin-1", "replace").decode("latin-1")


def bericht(titel: str, zeilen: list, verdikt: str) -> bytes:
    """`zeilen`: Liste (Bezeichnung, Wert); `verdikt`: Text (Markdown-Fettdruck wird entfernt)."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, latin1(titel), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for name, wert in zeilen:
        pdf.multi_cell(0, 6, latin1(f"{name}: {wert}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.multi_cell(0, 6, latin1(verdikt.replace("**", "")), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, latin1("Demo von Sebastian Hanisch, sebastianhanisch.net. Lücke = Ausbeutbarkeit der Strategien der letzten Runde; die Zahlen gelten für die "
                                "gezeigte Einstellung."), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())
