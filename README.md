# 12-Zoll-Subwoofer in der Ladekabelmulde, Skoda Octavia Combi iV

Ein JL Audio 12W6 (v1) unter dem Ladeboden eines Octavia Combi iV (Plug-in-Hybrid, 2022), in einer GFK-Wanne, die in der Mulde laminiert wird. Rechts bleibt ein Fach für das Typ-2-Kabel. Stand 29.12.2026: geplant und im 3D-Scan geprüft, **noch nicht gebaut**.

![Box in der gescannten Mulde](bilder/ansicht_mulde.jpg)

**[Ganze Beschreibung mit drehbarem 3D-Modell](https://juvgut.github.io/octavia-iv-subwoofer/)**. Die Seite läuft auch ohne Internet: [index.html](index.html) herunterladen und im Browser öffnen.

| | Entwurf G3 |
|---|---|
| Volumen netto | 30.0 l geschlossen, mit 2 mm Alubutyl auf dem Blech (JL empfiehlt 35.4 l) |
| Qtc | 1.10, gerechnet |
| Schallwand | 748 x 378 mm, 41.5 mm unter dem Ladeboden |
| Rand am Chassis | 18 mm an der knappsten Stelle |
| Gewicht ohne Chassis | ca. 10.2 kg |
| Kabelfach | 25 cm breit, Spule bis 24 cm Durchmesser und 11.8 cm Höhe |

## Inhalt

- `modell/scan/`: 3D-Scan der Mulde und der Schaumstoffwanne als STL, in mm. x quer, y = 0 Heckblech (+y nach vorne), z = 0 Unterkante Ladeboden
- `modell/export_g3/`: GFK-Schale (STL), Holzteile und Chassis (STEP), ganze Box (USDZ, auf dem Mac mit Leertaste ansehen), Prüfprotokoll
- `modell/*.py`: parametrisches Modell. Entwurf G3 steht in `entwurf_g3.py`, der gemeinsame Code in `entwurf_g.py`. `entwurf_h.py` und `entwurf_i.py` sind breitere Varianten ohne Kabelfach, `steifigkeit.py` rechnet Verformung und Eigenfrequenzen

## Selber rechnen

```bash
cd modell
poetry install
poetry run python entwurf_g3.py pruefen   # nur Prüfungen
poetry run python entwurf_g3.py           # dazu Bilder und 3D-Dateien nach export_g3/
poetry run python steifigkeit.py g3       # Steifigkeit
```

Die Parameter stehen oben in `entwurf_g.py` (Wandstärke, Luft, Lage) und in `modell.py` (Chassis). Für ein anderes Chassis dort Durchmesser, Ausschnitt, Einbautiefe und Magnet ändern.

## Bitte beachten

- Gemessen an einem einzigen Fahrzeug. In der Mitte ca. 5 mm genau, seitlich ca. 15 mm. Am eigenen Auto nachmessen.
- Offen sind Befestigung, Höhe des Massebolzens vorne links und die Korbform des 12W6 (angenommen).
- Privates Projekt ohne Gewähr. Der Octavia iV hat ein Hochvoltsystem: orange Kabel nicht anfassen, nicht blind ins Blech bohren.
- Marken gehören ihren Inhabern. Kein Zusammenhang mit Skoda oder JL Audio.
