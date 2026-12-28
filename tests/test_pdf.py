"""PDF-Bericht: entsteht auch mit Sonderzeichen aus Verdikt und Zehnerpotenzen."""

from lit_pdf_export import bericht, latin1


def test_latin1_replaces_the_characters_the_standard_font_does_not_know():
    assert latin1("η = 0,5 · 10⁻³ ≥ δ → ×") == "eta = 0,5 * 10^-3 >= delta -> x"
    assert latin1("„Lücke“ – ok") == '"Lücke" - ok'


def test_report_is_a_pdf():
    data = bericht("Kreisen abstellen", [("Spiel", "Zufallsspiel 3 × 3"), ("Lücke", "2,5·10⁻⁵")], "**Der Blick** nach vorn: unter 10⁻¹².")
    assert data.startswith(b"%PDF") and len(data) > 500
