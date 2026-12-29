"""Entwurf I: wie Entwurf H, aber mittig. Links und rechts bleibt gleich viel Platz, das Chassis sitzt in der Mitte.

Alles ausser den Werten unten kommt aus entwurf_g.py.

Aufruf: poetry run python entwurf_i.py          (Prüfungen, Export und Bilder nach export_i/)
        poetry run python entwurf_i.py pruefen  (nur Prüfungen)
"""

import sys

import entwurf_g as g

g.NAME = "i"
g.OUT = g.HIER / "export_i"
MITTE = 30  # Mitte der Mulde auf Höhe der Schallwand (x -470 bis 530)
HALB = 380  # halbe Breite der Box
g.LINKS_WAND, g.RECHTS = MITTE - HALB, MITTE + HALB
g.XCS = [MITTE]
g.XS = [MITTE]
g.RIPPEN = (MITTE - 180, MITTE + 180)
g.STUETZEN = [(MITTE + v * x, y) for v in (-1, 1) for x, y in ((355, 100), (355, 330), (180, 395), (180, 85))] + [(MITTE, 405)]

if __name__ == "__main__":
    g.main(sys.argv[1] if len(sys.argv) > 1 else "")
