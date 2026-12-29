"""Entwurf G3: Entwurf G mit Kabelfach, etwas grösser, mit Alubutyl auf dem Blech gerechnet.

Gegenüber G: Seitenwand 40 mm weiter rechts, dritte Rippe rechts vom Chassis. Keine Tasche unter der Blende:
Sie brächte mit sicherem Ausbau nur 1 bis 2 l und macht den Bau heikel.
Alles ausser den Werten unten kommt aus entwurf_g.py.

Aufruf: poetry run python entwurf_g3.py          (Prüfungen, Export und Bilder nach export_g3/)
        poetry run python entwurf_g3.py pruefen  (nur Prüfungen)
"""

import sys

import entwurf_g as g

g.NAME = "g3"
g.OUT = g.HIER / "export_g3"
g.ALUBUTYL = 2  # mm
g.RECHTS = 280  # Aussenseite der Seitenwand, G: 240
g.SPULE_D = 240  # grösste Kabelspule, die flach neben die Box passt
g.XCS = [-35]  # Chassis wie bei G, damit die Rippen gleichmässig stützen
g.MASSE = (-362, 326, -90)  # statt der Beule der Schaumstoffwanne: einfacher zu laminieren, Kabel bleibt frei
g.RIPPEN = (*g.RIPPEN, 150)  # Rippe rechts vom Chassis (steifigkeit.py)

if __name__ == "__main__":
    g.main(sys.argv[1] if len(sys.argv) > 1 else "")
