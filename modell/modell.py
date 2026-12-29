"""Parametrisches Modell: Subwoofer-Gehäuse (Entwurf D) in der Kofferraummulde.

Alle Masse in mm. Nullpunkt: Mitte der Mulde (x), Hinterkante der Mulde (y),
Unterkante Ladeboden (z = 0, nach unten negativ). +y zeigt nach vorne.

Aufruf: poetry run python modell.py
"""

from math import atan, degrees, hypot, sqrt
from pathlib import Path

from build123d import (
    Align,
    Box,
    Color,
    Compound,
    Cone,
    Cylinder,
    Plane,
    Polygon,
    Pos,
    Rectangle,
    export_gltf,
    export_step,
    export_stl,
    fillet,
    loft,
)

OUT = Path(__file__).parent / "export"

# ---------------------------------------------------------------- Parameter
# Mulde: aus dem 3D-Scan des eigenen Autos (scan/, 28.12.2026), Tiefe total von Hand gemessen
# (Höhe der Schaumstoffwanne). Unsicherheit ca. 5 mm, Breiten und linke Ecke ca. 15 mm.
# Alle Tiefen ab Unterkante Ladeboden, Innenmasse des Blechs. Die Mulde ist hier symmetrisch.
# Längen ab Kunststoffblende der Ladekante (46 mm vor dem Heckblech), nicht ab Heckblech:
# nur was davor liegt, lässt sich senkrecht einsetzen.
# Ebene: (Tiefe, Breite, Länge vorne-hinten, Radius der vorderen Ecken)
TIEFE_TOTAL = 320
RAND_OBEN = (0, 1015, 474, 15)
RAND_MITTE = (60, 1015, 399, 15)
RAND_UNTEN = (125, 1015, 319, 15)  # Blech steigt nach vorne an
STUFE_OBEN = (130, 825, 304, 150)
STUFE_UNTEN = (195, 740, 274, 130)
TIEF_OBEN = (205, 594, 257, 110)
TIEF_UNTEN = (TIEFE_TOTAL, 520, 194, 90)

# Gehäuse
SPIEL = 5  # Luft oder Filz zum Blech
LUFT_OBEN = 45  # Oberkante Schallwand bis Ladeboden
T = 19  # MDF
STREBEN_LITER_RESERVE = 0.3  # Leim, Klötze, Terminal

# JL 12W6 v1, laut Datenblatt
CHASSIS_D = 311.15
AUSSCHNITT_D = 280.98
EINBAUTIEFE = 142.87
GESAMTTIEFE = 165.1
MAGNET_D = 165.1
XMAX = 11.1
CHASSIS_LITER = 2.403
POLKERN_LUFT = 19

# Annahmen (nicht gemessen)
LADEBODEN_DICKE = 12
KOFFERRAUM_LAENGE = 1000
KOFFERRAUM_HOEHE = 460  # Ladeboden bis Abdeckung, laut skoda-octavia-iv.de
BODEN_VORNE_TIEFE = 58  # angehobenes Blech vor der Mulde
MASSEBOLZEN = (-427, 352)  # Massekabel links, aus Foto

MDF = Color(0.76, 0.60, 0.42)
MULTIPLEX = Color(0.90, 0.80, 0.60)
SCHWARZ = Color(0.12, 0.12, 0.12)
METALL = Color(0.55, 0.57, 0.60)
BLECH = Color(0.62, 0.66, 0.72, 0.45)
TEPPICH = Color(0.25, 0.27, 0.32, 0.30)

UNTEN = (Align.CENTER, Align.CENTER, Align.MIN)
Z0 = -(TIEFE_TOTAL - SPIEL)  # Unterseite Boden
Z1 = -LUFT_OBEN  # Oberseite Schallwand
HOEHE = Z1 - Z0


def quader(x0, x1, y0, y1, z0, z1):
    return Pos((x0 + x1) / 2, (y0 + y1) / 2, z0) * Box(
        x1 - x0, y1 - y0, z1 - z0, align=UNTEN
    )


def rechteck(x0, x1, y0, y1, z):
    return Plane.XY.offset(z) * Pos((x0 + x1) / 2, (y0 + y1) / 2) * Rectangle(
        x1 - x0, y1 - y0
    )


# Wände des Gehäuses: Normale im Grundriss (nx, ny). Reihenfolge im Gegenuhrzeigersinn.
W = 1 / sqrt(2)
NORMALEN = {
    "Hinterwand": (0, -1),
    "Seite rechts": (1, 0),
    "Ecke rechts": (W, W),
    "Vorderwand": (0, 1),
    "Ecke links": (-W, W),
    "Seite links": (-1, 0),
}


def _abstaende(ebene):
    """Abstand jeder Wand vom Nullpunkt, eingepasst in eine Ebene der Mulde."""
    _, breite, laenge, radius = ebene
    x, y = breite / 2 - SPIEL, laenge - SPIEL
    ecke = (x + y - radius) * W
    return {
        "Hinterwand": -SPIEL, "Seite rechts": x, "Seite links": x,
        "Vorderwand": y, "Ecke rechts": ecke, "Ecke links": ecke,
    }


def wand(name):
    """(Abstand am Boden, Neigung): folgt der Mulde vom Boden bis zur Stufe."""
    u, o = _abstaende(TIEF_UNTEN)[name], _abstaende(TIEF_OBEN)[name]
    h = TIEF_UNTEN[0] - SPIEL - TIEF_OBEN[0]
    return u, (o - u) / h


def vieleck(z, versatz=None):
    """Eckpunkte des Umrisses auf Höhe z. versatz: Name -> Mass nach innen."""
    versatz = versatz or {}
    linien = []
    for n, (nx, ny) in NORMALEN.items():
        c, m = wand(n)
        linien.append((nx, ny, c + m * (z - Z0) - versatz.get(n, 0)))
    pkt = []
    for i, (a1, b1, c1) in enumerate(linien):
        a2, b2, c2 = linien[(i + 1) % len(linien)]
        d = a1 * b2 - a2 * b1
        pkt.append(((c1 * b2 - c2 * b1) / d, (a1 * c2 - a2 * c1) / d))
    return pkt


def flaeche(z, versatz=None):
    return Plane.XY.offset(z) * Polygon(*vieleck(z, versatz), align=None)


def trog(z0, z1, versatz=None):
    return loft([flaeche(z0, versatz), flaeche(z1, versatz)])


def halbe_breite(z):
    c, m = wand("Seite rechts")
    return c + m * (z - Z0)


def laenge(z):
    c, m = wand("Vorderwand")
    return c + m * (z - Z0)


def dicke(name):
    """Horizontale Dicke einer schrägen Wand."""
    return T * hypot(1, wand(name)[1])


def ebene_flaeche(e, plus=0):
    tiefe, breite, lng, radius = e
    f = rechteck(-breite / 2 - plus, breite / 2 + plus, -plus, lng + plus, -tiefe)
    vorne = f.vertices().sort_by(lambda v: v.Y)[-2:]
    return fillet(vorne, radius + plus)


def bau_mulde():
    """Blechmulde als dünne Schale, mit gerundeten vorderen Ecken."""

    def tiefer(e, d):
        return (e[0] + d, *e[1:])

    def koerper(p):
        k = loft([ebene_flaeche(RAND_MITTE, p), ebene_flaeche(RAND_OBEN, p)])
        k += loft([ebene_flaeche(tiefer(RAND_UNTEN, p), p), ebene_flaeche(RAND_MITTE, p)])
        k += loft([ebene_flaeche(tiefer(STUFE_UNTEN, p), p), ebene_flaeche(STUFE_OBEN, p)])
        k += loft([ebene_flaeche(tiefer(TIEF_UNTEN, p), p), ebene_flaeche(TIEF_OBEN, p)])
        return k

    innen = koerper(0)
    return innen, koerper(2) - innen


def bau_gehaeuse():
    zb, zs = Z0 + T, Z1 - T
    alle = {n: dicke(n) for n in NORMALEN}
    boden = trog(Z0, zb)
    rest = trog(zb, zs)
    innen = trog(zb, zs, alle)
    waende = {}
    # Reihenfolge = Stoss: frühere Wände laufen durch
    for n in ("Hinterwand", "Vorderwand", "Seite links", "Seite rechts",
              "Ecke links", "Ecke rechts"):
        nx, ny = NORMALEN[n]
        c, m = wand(n)
        # Halbraum ausserhalb der Innenfläche als grosser schräger Quader
        flach = Plane(
            origin=(nx * (c - alle[n]), ny * (c - alle[n]), Z0),
            x_dir=(-ny, nx, 0),
            z_dir=(nx, ny, -m),
        )
        halbraum = flach * Box(3000, 3000, 1000, align=UNTEN)
        waende[n] = rest & halbraum
        rest = rest - halbraum

    cy = (SPIEL + laenge(Z1)) / 2
    schallwand = trog(zs, Z1) - Pos(0, cy, zs - 1) * Cylinder(
        AUSSCHNITT_D / 2, T + 2, align=UNTEN
    )
    # Leisten zwischen Vorder- und Hinterwand, links und rechts vom Magneten
    z_l = Z1 - EINBAUTIEFE + 20
    streben = [
        quader(x - T / 2, x + T / 2, -50, 500, z_l - 20, z_l + 20) & innen
        for x in (-(MAGNET_D / 2 + 25), MAGNET_D / 2 + 25)
    ]
    pfosten = quader(185, 185 + T, cy - 60, cy - 20, Z0, Z1) & innen
    teile = {"Boden": boden, **waende, "Schallwand": schallwand,
             "Strebe links": streben[0], "Strebe rechts": streben[1], "Pfosten": pfosten}
    return teile, innen, cy


def bau_chassis(cy):
    """Hüllform. Korbverlauf und Flanschdicke sind Annahmen."""
    o = Pos(0, cy, Z1)
    nach_unten = (Align.CENTER, Align.CENTER, Align.MAX)
    korb_h = 85
    flansch = o * Cylinder(CHASSIS_D / 2, 6, align=UNTEN)
    sicke = o * Pos(0, 0, 6) * (
        Cylinder(135, GESAMTTIEFE - EINBAUTIEFE - 6, align=UNTEN)
        - Pos(0, 0, 4) * Cone(60, 112, 30, align=UNTEN)
    )
    korb = o * Cone(MAGNET_D / 2, AUSSCHNITT_D / 2 - 3, korb_h, align=nach_unten)
    magnet = o * Pos(0, 0, -korb_h) * Cylinder(
        MAGNET_D / 2, EINBAUTIEFE - korb_h, align=nach_unten
    )
    return {"Flansch": flansch, "Sicke und Membran": sicke, "Korb": korb, "Magnet": magnet}


def bau_umgebung():
    """Stützen, Kabelfächer, Ladeboden, vereinfachter Kofferraum."""
    x1 = halbe_breite(Z1)
    y0, y1 = SPIEL, vieleck(Z1)[1][1]  # bis zum Beginn der schrägen Ecke
    teile = {}
    # Stützen auf den Seitenwänden, mit Durchlässen für den Schall
    for name, xs in (("links", -x1), ("rechts", x1 - T)):
        s = quader(xs, xs + T, y0, y1, Z1, 0)
        n = 3
        for i in range(n):
            yc = y0 + (i + 0.5) * (y1 - y0) / n
            b = (y1 - y0) / n * 0.32
            s -= quader(xs - 1, xs + T + 1, yc - b, yc + b, Z1 + 8, -12)
        teile[f"Stütze Box {name}"] = s
    # Kabelfächer auf der seitlichen Stufe
    zt = -RAND_UNTEN[0]
    xk = halbe_breite(zt + 9) + SPIEL
    xa = RAND_UNTEN[1] / 2 - SPIEL
    ya, yb = SPIEL, RAND_UNTEN[2] - SPIEL
    for name, v in (("links", -1), ("rechts", 1)):
        a, b = sorted((v * xk, v * xa))
        platte = quader(a, b, ya, yb, zt, zt + 9)
        a, b = sorted((v * (xa - 15), v * xa))
        wange = quader(a, b, ya, yb, zt + 9, 0)
        if v < 0:  # Massebolzen bleibt frei zugänglich
            frei = Pos(*MASSEBOLZEN, zt - 1) * Cylinder(35, 200, align=UNTEN)
            platte, wange = platte - frei, wange - frei
        teile[f"Kabelfach Boden {name}"] = platte
        teile[f"Stütze aussen {name}"] = wange
    fach = (xa - 15 - xk) * (yb - ya) * (-zt - 9) / 1e6
    print(f"Kabelfach je {xa - 15 - xk:.0f} x {yb - ya:.0f} x {-zt - 9:.0f} mm")
    ladeboden = quader(
        -RAND_OBEN[1] / 2, RAND_OBEN[1] / 2, 30, KOFFERRAUM_LAENGE,
        0, LADEBODEN_DICKE,
    )
    w = 15
    b = RAND_OBEN[1] / 2
    seiten = [
        quader(v * b - (w if v < 0 else 0), v * b + (w if v > 0 else 0),
               0, KOFFERRAUM_LAENGE, 0, KOFFERRAUM_HOEHE)
        for v in (-1, 1)
    ]
    boden_vorne = quader(-b, b, RAND_OBEN[2] + 2, KOFFERRAUM_LAENGE,
                         -BODEN_VORNE_TIEFE - 2, -BODEN_VORNE_TIEFE)
    batterie = quader(-428, -209, 512, 840, -115, -15)
    bolzen = Pos(*MASSEBOLZEN, -RAND_UNTEN[0]) * Cylinder(8, 25, align=UNTEN)
    lehne = quader(-b, b, KOFFERRAUM_LAENGE, KOFFERRAUM_LAENGE + w, -122, KOFFERRAUM_HOEHE)
    raum = {"Seite links": seiten[0], "Seite rechts": seiten[1],
            "Boden vorne": boden_vorne, "Rückbank": lehne}
    technik = {"Abdeckung (vermutlich 12-V-Batterie)": batterie, "Massebolzen": bolzen}
    return teile, ladeboden, raum, technik, fach


def gruppe(name, teile, farbe):
    kinder = []
    for n, t in teile.items():
        c = Compound(t.solids())
        c.label, c.color = n, farbe
        kinder.append(c)
    return Compound(label=name, children=kinder)


def liter(koerper):
    return koerper.volume / 1e6


def ueberschneidung(a, b):
    r = a & b
    try:
        return sum(s.volume for s in r.solids()) / 1000 if r is not None else 0.0
    except AttributeError:
        return 0.0


def zuschnitt(holz):
    """Rohmasse: Hüllmass jeder Platte in ihrer eigenen Ebene."""
    zeilen = []
    for n, t in holz.items():
        if n in NORMALEN:
            nx, ny = NORMALEN[n]
            m = wand(n)[1]
            pl = Plane(origin=(0, 0, 0), x_dir=(-ny, nx, 0), z_dir=(nx, ny, -m))
            g = pl.to_local_coords(Compound(t.solids())).bounding_box().size
        else:
            g = t.bounding_box().size
        zeilen.append((n, *sorted((g.X, g.Y, g.Z), reverse=True)))
    return zeilen


def main():
    OUT.mkdir(exist_ok=True)
    mulde_innen, blech = bau_mulde()
    holz, innen, cy = bau_gehaeuse()
    chassis = bau_chassis(cy)
    umgebung, ladeboden, raum, technik, fach = bau_umgebung()

    brutto = liter(innen)
    streben = sum(liter(holz[n]) for n in ("Strebe links", "Strebe rechts", "Pfosten"))
    netto = brutto - streben - CHASSIS_LITER - STREBEN_LITER_RESERVE
    aussen = trog(Z0, Z1)
    ueberstand = (aussen.volume - (aussen & mulde_innen).volume) / 1000

    print(f"Aussen: Höhe {HOEHE:.0f}, unten {2 * halbe_breite(Z0):.0f} x {laenge(Z0) - SPIEL:.0f}, "
          f"oben {2 * halbe_breite(Z1):.0f} x {laenge(Z1) - SPIEL:.0f} mm")
    print("Neigung zur Senkrechten: " + ", ".join(
        f"{n} {degrees(atan(wand(n)[1])):.1f}" for n in ("Seite links", "Vorderwand", "Ecke links")))
    print(f"Brutto {brutto:.1f} l, Streben {streben:.2f} l, NETTO {netto:.1f} l")
    print(f"Kabelfach: 2 x {fach:.1f} l")
    print("\nPrüfungen (müssen 0 oder positiv sein)")
    print(f"  Box ausserhalb der Mulde: {ueberstand:.1f} cm3 (soll 0)")
    rand = min(c + m * HOEHE - ny * cy for (c, m), ny in
               ((wand(n), NORMALEN[n][1]) for n in NORMALEN)) - CHASSIS_D / 2
    print(f"  Schmalster Rand Chassis bis Aussenkante: {rand:.0f} mm (mind. ca. 28)")
    print(f"  Luft unter Magnet: {(Z1 - EINBAUTIEFE) - (Z0 + T):.0f} mm "
          f"(mind. {POLKERN_LUFT})")
    hub = LUFT_OBEN - (GESAMTTIEFE - EINBAUTIEFE) - XMAX
    print(f"  Luft über Sicke bei vollem Hub: {hub:.0f} mm (inkl. Gitter, mind. 8)")
    for n in ("Korb", "Magnet"):
        for m, h in holz.items():
            v = ueberschneidung(chassis[n], h)
            if v > 0.01:
                print(f"  KOLLISION {n} mit {m}: {v:.1f} cm3")
    print("\nZuschnitt Rohteile, 19 mm MDF (mm, vor dem Anschrägen)")
    for n, a, b, d in zuschnitt(holz):
        print(f"  {n}: {a:.0f} x {b:.0f} (Hülldicke {d:.0f})")

    g_box = gruppe("Gehäuse", holz, MDF)
    g_ch = gruppe("JL 12W6 v1", chassis, SCHWARZ)
    g_um = gruppe("Stützen und Kabelfächer", umgebung, MULTIPLEX)
    g_mu = gruppe("Mulde (geschätzt)", {"Blech": blech}, BLECH)
    g_ra = gruppe("Kofferraum (vereinfacht)", raum | technik | {"Ladeboden": ladeboden}, TEPPICH)

    export_step(Compound(label="Subwoofer", children=[g_box, g_ch]), OUT / "subwoofer.step")
    alles = Compound(label="Kofferraum mit Subwoofer",
                     children=[gruppe("Gehäuse", holz, MDF), gruppe("JL 12W6 v1", chassis, SCHWARZ),
                               g_um, g_mu, g_ra])
    export_step(alles, OUT / "kofferraum_mit_subwoofer.step")
    export_gltf(alles, OUT / "kofferraum_mit_subwoofer.glb", binary=True)
    export_stl(Compound(Compound(label="s", children=[gruppe("a", holz, MDF),
               gruppe("b", chassis, SCHWARZ)]).solids()), OUT / "subwoofer.stl")
    return {"holz": holz, "chassis": chassis, "umgebung": umgebung, "blech": blech,
            "ladeboden": ladeboden, "raum": raum, "technik": technik}


if __name__ == "__main__":
    main()
