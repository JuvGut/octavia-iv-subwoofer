"""Entwurf H: wie Entwurf G, aber breiter für das volle Volumen (Ziel 35.4 l netto), ohne Kabelfach.

Alles ausser den Werten unten kommt aus entwurf_g.py.

Aufruf: poetry run python entwurf_h.py          (Prüfungen, Export und Bilder nach export_h/)
        poetry run python entwurf_h.py pruefen  (nur Prüfungen)
"""

import sys

import entwurf_g as g

g.NAME = "h"
g.OUT = g.HIER / "export_h"
g.RECHTS = 410  # Aussenseite der Seitenwand
g.RIPPEN = (-205, -345, 150)  # dritte Rippe rechts vom Chassis, die Schallwand ist dort länger
g.STUETZEN = [*g.STUETZEN, (150, 85)]

if __name__ == "__main__":
    g.main(sys.argv[1] if len(sys.argv) > 1 else "")
