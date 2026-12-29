"""Entwurf F: Box aus drei Stockwerken, geprüft gegen den 3D-Scan der Mulde.

Koordinaten wie scan/mulde_scan.stl: x quer, y = 0 Heckblech (+y nach vorne), z = 0 Unterkante
Ladeboden. Chassis und Material kommen aus modell.py, die Mulde direkt aus dem Scan.
Nur die untere Vorderwand ist schräg, alle anderen Wände stehen senkrecht.

Aufruf: poetry run python entwurf_f.py          (Prüfungen, Zuschnitt, Export und Bilder nach export_f/)
        poetry run python entwurf_f.py pruefen  (nur Prüfungen und Zuschnitt)
"""

import sys
from math import cos, hypot, radians, sin
from pathlib import Path

import modell as m
import numpy as np
import vtk
from build123d import Align, Box, Compound, Cone, Cylinder, Plane, Polygon, Pos, export_gltf, export_step, export_stl, loft
from scipy.ndimage import distance_transform_edt, label, map_coordinates
from vtk.util.numpy_support import vtk_to_numpy

HIER = Path(__file__).parent
OUT = HIER / "export_f"
SCAN = HIER / "scan" / "mulde_scan.stl"
UNTEN = (Align.CENTER, Align.CENTER, Align.MIN)
T = m.T

# ---------------------------------------------------------------- Parameter (mm)
XC = 0  # Mitte Chassis quer
HINTEN = 48  # Aussenseite Rückwand. Die Blende der Ladekante steht bis ca. 46 vor
HOBEL_AB = 190  # ab diesem Abstand von XC wird die Rückwand aussen schräg abgehobelt (Blende ist gewölbt)
HOBEL_STEIGUNG = 0.085  # mm pro mm
DREHUNG = 0.5  # Grad, der Scan liegt leicht verdreht zur Blende
LUFT_OBEN = 41.5  # Oberkante Schallwand bis Ladeboden
LUFT_MAGNET = 5
FRAESUNG = 10  # Tiefe der Ausfräsung in der mittleren Vorderwand hinter dem Magneten
RING_U, RING_O = 9, 12  # Dicke der Zwischenböden (Multiplex)
LEISTE = (10, 25)  # Dichtleiste aussen an der mittleren Vorderwand: Dicke, Höhe
FALZ = 4  # Vertiefung im unteren Zwischenboden unter dem Magneten
Z_BODEN = -311  # 9 mm über dem Blech, vorne ist der Übergang zum Boden rund
Z_RING_U = -193  # Unterseite unterer Zwischenboden, knapp über der unteren Blechstufe
Z_RING_O = -113  # Unterseite oberer Zwischenboden, knapp über der oberen Blechstufe
Z1 = -LUFT_OBEN
ZS = Z1 - T
# Grundrisse aussen: links, rechts, vorne, Eckschräge links, Eckschräge rechts (Mass entlang x und y)
UNTEN_B = dict(l=-172, r=290, v=229, el=85, er=85)  # am Boden
UNTEN_O = dict(l=-172, r=290, v=307, el=85, er=85)  # unter dem unteren Zwischenboden
MITTE = dict(l=-272, r=380, v=315, el=110, er=80, hobel_l=0.2)
RING = dict(MITTE, v=312, kerbe=(-225, 24))  # unterer Zwischenboden, hinten links ausgeklinkt (Blech steht dort vor)
OBEN = dict(l=-385, r=392, v=365, el=60, er=60)  # unten
OBEN_O = dict(OBEN, v=425)  # oben, Vorderwand schräg nach aussen
DECKEL_V = OBEN_O["v"]

def grundriss(g, d=0.0, dv=None):
    """Eckpunkte im Gegenuhrzeigersinn, d = Mass nach innen, dv = Mass vorne."""
    dv = d if dv is None else dv
    l, r, v, h = g["l"] + d, g["r"] - d, g["v"] - dv, HINTEN + d
    el, er = (max(g[k] - (2 - 2 ** 0.5) * d, 1) for k in ("el", "er"))  # Eckschräge parallel nach innen
    ecken = [(r, v - er), (r - er, v), (l + el, v), (l, v - el)]
    if d:  # Innenseite der Rückwand ist gerade
        return [(l, h), (r, h), *ecken]
    a, b = XC - HOBEL_AB, XC + HOBEL_AB
    hinten = lambda x: h + max(0, abs(x - XC) - HOBEL_AB) * (g.get("hobel_l", HOBEL_STEIGUNG) if x < XC else HOBEL_STEIGUNG)
    knick = [(x, h) for x in (a, b) if l < x < r]
    if "kerbe" in g:
        x, tief = g["kerbe"]
        knick = [(x, h + tief), (x, h), knick[-1]]
        return [(l, h + tief), *knick, (r, hinten(r)), *ecken]
    return [(l, hinten(l)), *knick, (r, hinten(r)), *ecken]

STEIGUNG_O = (OBEN_O["v"] - OBEN["v"]) / (ZS - Z_RING_O)


def oben_bei(z):
    """Grundriss des oberen Stockwerks auf Höhe z."""
    return dict(OBEN, v=OBEN["v"] + STEIGUNG_O * (min(z, ZS) - Z_RING_O))


def flaeche(g, z, d=0.0, dv=None):
    return Plane.XY.offset(z) * Polygon(*grundriss(g, d, dv), align=None)


def prisma(g, z0, z1, d=0.0, g1=None, dv=None):
    return loft([flaeche(g, z0, d, dv), flaeche(g1 or g, z1, d, dv)])


def waende(aussen, innen, g, name, d_vorne):
    """Zerlegt den Ring in Platten. Rück- und Vorderwand laufen durch."""
    ring, teile = aussen - innen, {}
    gross = 2000
    schnitte = {
        "Rückwand": Pos(0, HINTEN + T - gross / 2, 0) * Box(gross, gross, gross),
        "Seite links": Pos(g["l"] + T - gross / 2, 0, 0) * Box(gross, gross, gross),
        "Seite rechts": Pos(g["r"] - T + gross / 2, 0, 0) * Box(gross, gross, gross),
    }
    for n, s in schnitte.items():
        teile[f"{n} {name}"] = ring & s
        ring = ring - s
    # Vorderwand zwischen den Eckschrägen, Rest sind die Ecken
    mitte = Pos((g["l"] + g["el"] + g["r"] - g["er"]) / 2, 0, 0) * Box(g["r"] - g["er"] - g["l"] - g["el"], gross, gross)
    teile[f"Vorderwand {name}"] = ring & mitte
    ring = ring - mitte
    for s in ring.solids():
        seite = "links" if s.center().X < XC else "rechts"
        teile[f"Ecke {seite} {name}"] = s
    return teile


def bau():
    d_schraeg = T * hypot(1, (UNTEN_O["v"] - UNTEN_B["v"]) / (Z_RING_U - Z_BODEN))
    zb = Z_BODEN + T
    f = (zb - Z_BODEN) / (Z_RING_U - Z_BODEN)
    g_zb = dict(UNTEN_B, v=UNTEN_B["v"] + f * (UNTEN_O["v"] - UNTEN_B["v"]))
    innen_v = MITTE["v"] - T + FRAESUNG
    cy = innen_v - LUFT_MAGNET - m.MAGNET_D / 2

    a_u = prisma(g_zb, zb, Z_RING_U, g1=UNTEN_O)
    i_u = prisma(g_zb, zb, Z_RING_U, T, g1=UNTEN_O, dv=d_schraeg)
    zru, zro = Z_RING_U + RING_U, Z_RING_O + RING_O
    a_m, i_m = prisma(MITTE, zru, Z_RING_O), prisma(MITTE, zru, Z_RING_O, T)
    g_zro = oben_bei(zro)
    d_oben = T * hypot(1, STEIGUNG_O)
    a_o, i_o = prisma(g_zro, zro, ZS, g1=OBEN_O), prisma(g_zro, zro, ZS, T, g1=OBEN_O, dv=d_oben)

    holz = {"Boden": prisma(UNTEN_B, Z_BODEN, zb, g1=g_zb)}
    holz |= waende(a_u, i_u, UNTEN_O, "unten", d_schraeg)
    loch_u = prisma(UNTEN_O, Z_RING_U, zru, T, dv=d_schraeg)
    falz = Pos(XC, cy, zru - FALZ) * Cylinder(m.MAGNET_D / 2 + 6, 50, align=UNTEN)
    ring_u = prisma(RING, Z_RING_U, zru) - loch_u
    holz["Zwischenboden unten"] = ring_u - falz
    holz |= waende(a_m, i_m, MITTE, "mitte", T)
    fraes = Pos(XC, 0, zru) * Pos(0, MITTE["v"] - T + FRAESUNG / 2, 0) * Box(
        170, FRAESUNG, Z_RING_O - zru, align=UNTEN)
    # Freiraum für den schrägen Korb (Korbform ist angenommen), aussen mit einer Leiste abgedichtet
    r_k = lambda z: m.MAGNET_D / 2 + (m.AUSSCHNITT_D / 2 - 3 - m.MAGNET_D / 2) * (z - Z1 + 85) / 85 + 3
    kegel = Pos(XC, cy, Z1 - 85) * Cone(r_k(Z1 - 85), r_k(zro), zro - Z1 + 85, align=UNTEN)
    leiste = m.quader(XC - 110, XC + 110, MITTE["v"], MITTE["v"] + LEISTE[0], Z_RING_O - LEISTE[1], Z_RING_O)
    fraes = fraes + (kegel & prisma(MITTE, zru, Z_RING_O))
    fraes = fraes & a_m
    holz["Vorderwand mitte"] = holz["Vorderwand mitte"] - fraes
    holz["Dichtleiste vorne"] = leiste - kegel
    loch_o = prisma(MITTE, Z_RING_O, zro, T) + (kegel & prisma(OBEN, Z_RING_O, zro))
    holz["Zwischenboden oben"] = prisma(OBEN, Z_RING_O, zro, g1=g_zro) - loch_o
    holz |= waende(a_o, i_o, OBEN, "oben", d_oben)
    deckel = dict(OBEN, v=DECKEL_V)
    schallwand = prisma(deckel, ZS, Z1) - Pos(XC, cy, ZS - 1) * Cylinder(m.AUSSCHNITT_D / 2, T + 2, align=UNTEN)
    holz["Schallwand"] = schallwand
    # Klotz deckt die Ausklinkung des unteren Zwischenbodens innen ab
    holz["Klotz hinten links"] = m.quader(MITTE["l"] + T, RING["kerbe"][0] + 20, HINTEN + T, HINTEN + 2 * T, zru, zru + T)
    for n, v in (("links", -1), ("rechts", 1)):
        x = XC + v * (m.MAGNET_D / 2 + 25)
        holz[f"Strebe {n}"] = m.quader(x - T / 2, x + T / 2, 0, 600, zru, zru + 40) & i_m

    m.Z1, alt = Z1, m.Z1
    chassis = {n: Pos(XC, 0, 0) * t for n, t in m.bau_chassis(cy).items()}
    m.Z1 = alt
    luftraum = [i_u, loch_u, i_m, fraes, loch_o, i_o, falz & ring_u, kegel & (leiste + a_m)]
    return holz, chassis, luftraum, cy


# ---------------------------------------------------------------- Scan
R = 2.0  # Raster der Höhenkarte
X0, X1, Y0, Y1 = -560, 620, -40, 560


def hoehenkarte(k=1.0):
    """Höchster Punkt des Blechs je Rasterpunkt, von oben gesehen (Blende zählt mit). k: Massstabsfehler."""
    r = vtk.vtkSTLReader()
    r.SetFileName(str(SCAN))
    r.Update()
    ort = vtk.vtkStaticCellLocator()
    ort.SetDataSet(r.GetOutput())
    ort.BuildLocator()
    xs, ys = np.arange(X0, X1, R), np.arange(Y0, Y1, R)
    c, s = cos(radians(DREHUNG)), sin(radians(DREHUNG))
    h = np.full((len(xs), len(ys)), 100.0)
    t, p, pc, sub, zelle = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3, vtk.mutable(0), vtk.mutable(0)
    for i, x0 in enumerate(xs):
        for j, y0 in enumerate(ys):
            x, y = x0 / k, y0 / k
            u, w = c * (x - 40) - s * y + 40.13, s * (x - 40) + c * y + .17
            if ort.IntersectWithLine((u, w, 59), (u, w, -345), 1e-3, t, p, pc, sub, zelle):
                h[i, j] = p[2]
    # Zollstock am Boden entfernen (liegt nur für den Scan dort)
    a, b, c, d = (int((v - o) / R) for v, o in ((-90, X0), (200, X0), (150, Y0), (205, Y0)))
    ausschnitt = h[a:b, c:d]
    ausschnitt[(ausschnitt > -318) & (ausschnitt < -275)] = -320
    return h


def rand(g, d_schritt=4.0):
    pkt = np.array(grundriss(g))
    namen = ["Rückwand"] * (len(pkt) - 5) + ["Seite rechts", "Ecke rechts", "Vorderwand", "Ecke links", "Seite links"]
    for n, p, q in zip(namen, pkt, np.roll(pkt, -1, 0)):
        k = max(2, int(np.hypot(*(q - p)) / d_schritt))
        yield n, p + (q - p) * np.linspace(0, 1, k)[:, None]


def abstaende(h):
    """Waagrechter Abstand Wand zu Blech je Stockwerk. Negativ = Kollision."""
    lagen = [("unten", z, dict(UNTEN_B, v=UNTEN_B["v"] + (z - Z_BODEN) / (Z_RING_U - Z_BODEN) * (UNTEN_O["v"] - UNTEN_B["v"])))
             for z in np.linspace(Z_BODEN, Z_RING_U, 12)]
    lagen += [("Ring unten", z, RING) for z in np.linspace(Z_RING_U, Z_RING_U + RING_U, 4)]
    lagen += [("mitte", z, MITTE) for z in np.linspace(Z_RING_U + RING_U, Z_RING_O, 8)]
    lagen += [("Leiste", z, dict(MITTE, l=XC - 110, r=XC + 110, v=MITTE["v"] + LEISTE[0], el=1, er=1))
              for z in np.linspace(Z_RING_O - LEISTE[1], Z_RING_O, 4)]
    lagen += [("oben", z, oben_bei(z)) for z in np.linspace(Z_RING_O, ZS, 6)] + [("Schallwand", z, dict(OBEN, v=DECKEL_V)) for z in (ZS, Z1)]
    erg = {}
    for lage, z, g in lagen:
        voll = h > z
        d = (distance_transform_edt(~voll) - distance_transform_edt(voll)) * R
        for n, p in rand(g):
            w = map_coordinates(d, [(p[:, 0] - X0) / R, (p[:, 1] - Y0) / R], order=1)
            k = int(w.argmin())
            alt = erg.get((lage, n), (1e9,))
            if w[k] < alt[0]:
                erg[lage, n] = (float(w[k]), tuple(p[k].round()), round(float(z)))
    return erg


def unterseite(h):
    """Senkrechte Luft unter den drei waagrechten Flächen: Median und Minimum."""
    from matplotlib.path import Path as MP
    xs, ys = np.meshgrid(np.arange(X0, X1, R), np.arange(Y0, Y1, R), indexing="ij")
    pkt = np.c_[xs.ravel(), ys.ravel()]
    drin = lambda g: MP(grundriss(g)).contains_points(pkt).reshape(h.shape)
    u, mi, o = drin(UNTEN_B), drin(MITTE), drin(OBEN)
    for n, k, z in (("Boden", u, Z_BODEN), ("Zwischenboden unten", drin(RING) & ~drin(UNTEN_O), Z_RING_U), ("Zwischenboden oben", o & ~mi, Z_RING_O)):
        w = z - h[k]
        print(f"  {n}: Median {np.median(w):.0f}, kleinste 1 % {np.quantile(w, .01):.0f} mm, Kollision auf {100 * (w < 0).mean():.1f} % der Fläche")


def dichtheit(holz, cy, r=2.0):
    """Rastert das Holz und füllt die Umgebung mit Luft. Der Ausschnitt ist verschlossen."""
    ursprung, n = (-420.13, 20.17, -330.11), (430, 220, 156)
    voll = np.zeros(n[::-1], bool)
    deckel = Pos(XC, cy, ZS) * Cylinder(m.AUSSCHNITT_D / 2 + 1, T, align=UNTEN)
    for t in [*holz.values(), deckel]:
        for k in t.solids():
            pkt, dreiecke = k.tessellate(0.2, 0.1)
            vp, vc = vtk.vtkPoints(), vtk.vtkCellArray()
            for p in pkt:
                vp.InsertNextPoint(p.X, p.Y, p.Z)
            for d in dreiecke:
                vc.InsertNextCell(3, d)
            pd = vtk.vtkPolyData()
            pd.SetPoints(vp)
            pd.SetPolys(vc)
            st = vtk.vtkPolyDataToImageStencil()
            st.SetInputData(pd)
            st.SetOutputOrigin(ursprung)
            st.SetOutputSpacing(r, r, r)
            st.SetOutputWholeExtent(0, n[0] - 1, 0, n[1] - 1, 0, n[2] - 1)
            bild = vtk.vtkImageStencilToImage()
            bild.SetInputConnection(st.GetOutputPort())
            bild.SetInsideValue(1)
            bild.SetOutsideValue(0)
            bild.SetOutputScalarTypeToUnsignedChar()
            bild.Update()
            voll |= vtk_to_numpy(bild.GetOutput().GetPointData().GetScalars()).reshape(n[::-1]) > 0
    luft, _ = label(~voll)
    i, j, k = (int((v - o) / r) for v, o in zip((XC, 150, -270), ursprung))
    innen = luft[k, j, i]
    return bool(innen and innen != luft[0, 0, 0]), float((luft == innen).sum() * r ** 3 / 1e6)


def main(export):
    holz, chassis, luftraum, cy = bau()
    raum = luftraum[0]
    for t in luftraum[1:]:
        raum = raum + t
    streben = sum(m.liter(holz[n]) for n in ("Strebe links", "Strebe rechts", "Klotz hinten links"))
    brutto = m.liter(raum)
    netto = brutto - streben - m.CHASSIS_LITER - m.STREBEN_LITER_RESERVE
    r = m.CHASSIS_D / 2
    print(f"Mitte Chassis x {XC}, y {cy:.1f}")
    print(f"Brutto {brutto:.1f} l, NETTO {netto:.1f} l, Holz {sum(map(m.liter, holz.values())) * .75:.1f} kg")
    print(f"Rand am Chassis: hinten {cy - r - HINTEN:.0f}, vorne {DECKEL_V - cy - r:.0f}, links {XC - r - OBEN['l']:.0f}, rechts {OBEN['r'] - XC - r:.0f} mm")
    print(f"Ausschnitt bis Innenseite: Rückwand {cy - m.AUSSCHNITT_D / 2 - HINTEN - T:.0f}, Vorderwand oben {OBEN_O['v'] - T * hypot(1, STEIGUNG_O) - cy - m.AUSSCHNITT_D / 2:.0f} mm")
    print(f"Magnet: bis Zwischenboden {Z1 - m.EINBAUTIEFE - (Z_RING_U + RING_U - FALZ):.1f}, bis Boden {Z1 - m.EINBAUTIEFE - Z_BODEN - T:.0f} mm")
    print(f"Luft über Sicke bei vollem Hub: {LUFT_OBEN - (m.GESAMTTIEFE - m.EINBAUTIEFE) - m.XMAX:.1f} mm (mind. 8)")
    teile, treffer = list(holz.items()), 0
    for i, (a, s) in enumerate(teile):
        for b, t in [*teile[i + 1:], *((k, chassis[k]) for k in ("Korb", "Magnet"))]:
            if (v := m.ueberschneidung(s, t)) > .05:
                treffer += 1
                print(f"KOLLISION {a} mit {b}: {v:.1f} cm3")
    print(f"Kollisionen untereinander: {treffer}")

    dicht, v_innen = dichtheit(holz, cy)
    print(f"Dichtheit: {'dicht' if dicht else 'UNDICHT'}, Innenraum im Raster {v_innen:.1f} l (Gegenprobe zu brutto minus Streben)")

    h = hoehenkarte()
    print("Abstand zum Scan (mm, waagrecht, engste Stelle x/y/z)")
    for (lage, n), (w, p, z) in abstaende(h).items():
        print(f"  {lage:10s} {n:13s} {w:5.0f}   bei {p[0]:.0f}/{p[1]:.0f}/{z}{'   <-- KOLLISION' if w < 0 else ''}")
    print("Luft unter den waagrechten Flächen")
    unterseite(h)

    for k in (0.98, 0.99, 1.01):
        w = abstaende(hoehenkarte(k))
        (lage, n), e = min(w.items(), key=lambda a: a[1][0])
        print(f"Mulde mit Faktor {k}: kleinster Abstand {e[0]:.0f} mm ({n} {lage})")

    print("Zuschnitt (mm, Hüllmass)")
    for n, t in holz.items():
        c = Compound(t.solids())
        if n in ("Vorderwand unten", "Vorderwand oben"):
            s = STEIGUNG_O if n.endswith("oben") else (UNTEN_O["v"] - UNTEN_B["v"]) / (Z_RING_U - Z_BODEN)
            c = Plane(origin=(0, 0, 0), x_dir=(1, 0, 0), z_dir=(0, 1, -s)).to_local_coords(c)
        if n.startswith("Ecke"):
            v = -1 if "links" in n else 1
            c = Plane(origin=(0, 0, 0), x_dir=(v, -1, 0), z_dir=(v, 1, 0)).to_local_coords(c)
        g = c.bounding_box().size
        a, b, d = sorted((g.X, g.Y, g.Z), reverse=True)
        print(f"  {n}: {a:.0f} x {b:.0f} x {d:.0f}, Körper {len(t.solids())}")
    if export:
        ausgabe(holz, chassis)


def ausgabe(holz, chassis):
    import bilder as b
    OUT.mkdir(exist_ok=True)
    b.OUT = OUT
    box = lambda: [m.gruppe("Gehäuse F", holz, m.MDF), m.gruppe("JL 12W6 v1", chassis, m.SCHWARZ)]
    export_step(Compound(label="Entwurf F", children=box()), OUT / "subwoofer_f.step")
    export_gltf(Compound(label="Entwurf F", children=box()), OUT / "subwoofer_f.glb", binary=True)
    export_stl(Compound([s for g in box() for s in g.solids()]), OUT / "subwoofer_f.stl")

    class Scan:
        """Scan so gedreht, wie er geprüft wurde, für bilder.aktor."""

        def __init__(self):
            r = vtk.vtkSTLReader()
            r.SetFileName(str(SCAN))
            t = vtk.vtkTransform()
            t.Translate(40, 0, 0)
            t.RotateZ(-DREHUNG)
            t.Translate(-40, 0, 0)
            f = vtk.vtkTransformFilter()
            f.SetTransform(t)
            f.SetInputConnection(r.GetOutputPort())
            f.Update()
            self.pd = f.GetOutput()

        def tessellate(self, *_):
            from types import SimpleNamespace as P
            pd = self.pd
            pkt = [P(X=p[0], Y=p[1], Z=p[2]) for p in (pd.GetPoint(i) for i in range(pd.GetNumberOfPoints()))]
            return pkt, [[pd.GetCell(i).GetPointId(j) for j in range(3)] for i in range(pd.GetNumberOfCells())]

    scan, h, ch = Scan(), list(holz.values()), list(chassis.values())
    ziel = (0, 220, -170)
    b.bild("1_box.png", [(h, b.HOLZ, 1), (ch, b.DUNKEL, 1)], (700, 1300, 500), ziel, zoom=1.3)
    b.bild("2_box_offen.png", [([t for n, t in holz.items() if n != "Schallwand"], b.HOLZ, 1)], (500, -800, 1000), ziel, zoom=1.15)
    b.bild("3_in_mulde.png", [(h, b.HOLZ, 1), (ch, b.DUNKEL, 1), ([scan], b.STAHL, 1)], (300, 900, 1300), ziel, zoom=1.2)
    b.bild("4_laengsschnitt.png", [(h, b.HOLZ, 1), (ch, b.DUNKEL, 1), ([scan], b.STAHL, 1)], (2000, 220, -170), ziel,
           schnitt=((0, 0, 0), (-1, 0, 0)), zoom=1.4)
    b.bild("5_querschnitt.png", [(h, b.HOLZ, 1), (ch, b.DUNKEL, 1), ([scan], b.STAHL, 1)], (0, -2000, -170), ziel,
           schnitt=((0, 200, 0), (0, 1, 0)), zoom=1.0)


if __name__ == "__main__":
    main("pruefen" not in sys.argv)
