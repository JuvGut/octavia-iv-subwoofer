"""Entwurf G: GFK-Wanne, in der Mulde laminiert, mit MDF-Schallwand, Seitenwand und Rippen.

Koordinaten wie scan/mulde_scan.stl: x quer, y = 0 Heckblech (+y nach vorne), z = 0 Unterkante
Ladeboden. Die Aussenform folgt dem Scan: massgebend ist je Punkt die höhere Fläche aus Blech
und Unterseite der Schaumstoffwanne, dazu SPALT. Hinten begrenzt die Blende der Ladekante.

Aufruf: poetry run python entwurf_g.py          (Prüfungen, Export und Bilder nach export_g/)
        poetry run python entwurf_g.py pruefen  (nur Prüfungen)
        poetry run python entwurf_g.py breite   (Vergleich: Lage der Seitenwand, Volumen, Kabelfach)
"""

import sys
from math import pi, sqrt
from pathlib import Path

import contourpy
import entwurf_f as f
import modell as m
import numpy as np
import vtk
from build123d import Align, Compound, Cone, Cylinder, Plane, Polygon, Pos, export_step, extrude
from scipy.ndimage import binary_erosion, binary_opening, distance_transform_edt as edt, gaussian_filter, label, map_coordinates, maximum_filter
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

HIER = Path(__file__).parent
NAME = "g"
OUT = HIER / "export_g"
UNTEN = (Align.CENTER, Align.CENTER, Align.MIN)
T = m.T

# ---------------------------------------------------------------- Parameter (mm)
ALUBUTYL = 0  # Dämmung auf dem Blech, noch nicht im Scan (Vielfaches von 2). Die Blende bleibt frei
MASSE = None  # Glatte Stufe über Massebolzen und Kabel vorne links: (x rechts, y hinten, z). None: Beule der Schaumstoffwanne
BOLZEN = (-398, 362, -115)  # Massebolzen im Scan, ca. 20 über dem Blech. Der Scan glättet, vor dem Bau nachmessen
SPALT = 3  # Filz oder Schaumfolie zwischen Blech und GFK, vor dem Laminieren eingelegt
WAND = 5  # GFK, ca. 5 Lagen Matte 450 g/m2
HINTEN = 48  # Aussenseite hinten. Die Blende steht bis ca. 46 vor
VORNE = 425
LINKS = -485
RECHTS = 240  # Aussenseite der Seitenwand, rechts davon ist das Kabelfach (Entwurf H: 410)
LUFT_OBEN = 41.5
Z1 = -LUFT_OBEN
ZS = Z1 - T
LEIMLEISTE = 20  # Breite und Höhe der Leiste unter der Schallwand
LUFT_MAGNET, LUFT_KORB = 5, 3
LINKS_WAND = None  # Aussenseite einer linken Seitenwand (Entwurf I), None: Schale läuft links bis zum Blech
XCS = range(-120, 61, 5)  # mögliche Lagen der Chassismitte
RIPPEN = (-205, -345)  # Mitte der Querrippen neben dem Chassis
STEG = 45  # stehen bleibender Rand der Rippen
TASCHE = None  # Hohlraum unter der Blende nutzen: (x links, x rechts, y hinten, z oben), aussen gemessen. None: keine
TASCHE_LUFT = 6  # Luft zum Blech in der Tasche
WEG_LUFT = 4  # Luft beim Herausheben, für Tasche und Schale
WEG_ZIEL = 4  # angestrebte Luft, sobald die Box etwas angehoben ist (am Anfang gilt WEG_LUFT)
SPULE_D = 280  # Ladekabel aufgerollt, aus Foto
DICHTE_GFK = 1.5

R = f.R
X, Y = np.arange(f.X0, f.X1, R), np.arange(f.Y0, f.Y1, R)
XX, YY = np.meshgrid(X, Y, indexing="ij")
Z = np.arange(-332, -38, R)


def karten():
    """Höhenkarten im gleichen, um DREHUNG gedrehten Raster: Blech von oben, Wanne von unten."""
    blech = f.hoehenkarte()
    r = vtk.vtkSTLReader()
    r.SetFileName(str(HIER / "scan" / "schaumstoffwanne.stl"))
    r.Update()
    o = vtk.vtkStaticCellLocator()
    o.SetDataSet(r.GetOutput())
    o.BuildLocator()
    c, s = np.cos(np.radians(f.DREHUNG)), np.sin(np.radians(f.DREHUNG))
    wanne = np.full(XX.shape, 100.0)
    t, p, pc, sub, zelle = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3, vtk.mutable(0), vtk.mutable(0)
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            u, w = c * (x - 40) - s * y + 40.13, s * (x - 40) + c * y + .17
            if o.IntersectWithLine((u, w, -345), (u, w, 0), 1e-3, t, p, pc, sub, zelle) and p[2] < -20:
                wanne[i, j] = p[2]
    if MASSE:
        weg = (XX > -450) & (XX < -340) & (YY > 312) & (YY < 440)
        wanne = np.where(weg, np.minimum(wanne, blech), wanne)  # Beule der Wanne entfernen
        stufe = MASSE[2] - np.maximum(np.clip(XX - MASSE[0], 0, None), np.clip(MASSE[1] - YY, 0, None))  # Rand 45 Grad
        wanne = np.where((stufe > -140) & (wanne < 50), np.maximum(wanne, stufe), wanne)
    if ALUBUTYL:
        n = round(ALUBUTYL / R)
        dick = maximum_filter(blech, footprint=np.hypot(*np.mgrid[-n:n + 1, -n:n + 1]) <= n) + ALUBUTYL
        blech = np.where((YY > HINTEN + 6) & (blech < 50), np.minimum(dick, np.where(dick > 60, blech, dick)), blech)
    return blech, wanne


def massstab(h, k):
    """Mulde waagrecht um Faktor k gestreckt (Tiefe ist von Hand bestätigt)."""
    return map_coordinates(h, [(XX / k - f.X0) / R, (YY / k - f.Y0) / R], order=1, cval=100)


def hinten_frei(h, z=None):
    """Freier Raum unter der Blende: Strahlen aus der Mulde nach hinten bis zum Heckblech."""
    z = Z if z is None else z
    r = vtk.vtkSTLReader()
    r.SetFileName(str(f.SCAN))
    r.Update()
    o = vtk.vtkStaticCellLocator()
    o.SetDataSet(r.GetOutput())
    o.BuildLocator()
    c, s = np.cos(np.radians(f.DREHUNG)), np.sin(np.radians(f.DREHUNG))
    um = lambda x, y: (c * (x - 40) - s * y + 40.13, s * (x - 40) + c * y + .17)
    frei = np.zeros((len(X), len(Y), len(z)), bool)
    j0 = Schale.ij(0, 120)[1]
    t, p, pc, sub, zelle = vtk.mutable(0.0), [0.0] * 3, [0.0] * 3, vtk.mutable(0), vtk.mutable(0)
    for i, x in enumerate(X):
        for k, zz in enumerate(z):
            if h[i, j0] < zz and o.IntersectWithLine((*um(x, 120), zz), (*um(x, -60), zz), 1e-3, t, p, pc, sub, zelle):
                y = 120 - 180 * float(t)
                frei[i, :, k] = (Y > y + ALUBUTYL) & (Y <= 120)
    return frei


def voll3d(h, z=None):
    """Belegter Raum (Blech, Blende, Schaumstoff), mit Hohlraum unter der Blende, falls TASCHE gesetzt ist."""
    z = Z if z is None else z
    voll = h[:, :, None] >= z
    if TASCHE:
        if len(z) not in _FREI:
            _FREI[len(z)] = hinten_frei(h, z)
        voll = voll & ~_FREI[len(z)]
    return voll


_FREI = {}


class Schale:
    """Aussenform, Hohlraum und Abstandsfelder im Voxelraster."""

    def __init__(self, h, rechts=RECHTS):
        self.rechts = rechts
        self.links = -9999 if LINKS_WAND is None else LINKS_WAND
        voll = h[:, :, None] >= Z
        weit = edt(~voll) * R > SPALT + R / 2  # Abstand zum Blech im Raum
        hoehe = np.where(weit.any(2), Z[weit.argmax(2)], 100.0)
        # Laminat gleicht Kanten aus, darf aber nie unter die Grenzfläche
        glatt = np.maximum(hoehe, gaussian_filter(np.minimum(hoehe, 0), 2.5))
        grund = (glatt < ZS) & (YY >= HINTEN) & (YY <= VORNE) & (XX >= LINKS)
        grund = binary_opening(grund, np.hypot(*np.mgrid[-15:16, -15:16]) <= 15)
        bild, _ = label(grund)
        grund = bild == bild[self.ij(0, 200)]
        self.hoehe = np.where(grund, glatt, 100.0)
        aussen = self.hoehe[:, :, None] <= Z  # nach oben offen: Schallwand schliesst ab
        if TASCHE:
            if "tasche" not in _FREI:
                _FREI["tasche"] = tasche(aussen & ((XX < rechts) & (XX >= self.links))[:, :, None], h)
            aussen = aussen | _FREI["tasche"]
        # Abstand zur Aussenseite, innen positiv. Die Fläche liegt eine halbe Rasterweite neben der Voxelmitte
        self.d = np.where(aussen, edt(aussen) - .5, .5 - edt(~aussen)) * R
        breit = (XX < rechts) & (XX >= self.links)
        self.aussen = aussen & breit[:, :, None]
        self.innen = (self.d > WAND) & ((XX < rechts - T) & (XX >= self.links + T))[:, :, None] & (Z < ZS)
        self.grund = grund & breit

    @staticmethod
    def ij(x, y):
        return int(round((x - f.X0) / R)), int(round((y - f.Y0) / R))

    def tiefe(self, x, y, z):
        """Abstand zur GFK-Innenseite und zur Seitenwand, positiv = frei."""
        a = map_coordinates(self.d, [(x - f.X0) / R, (y - f.Y0) / R, (z - Z[0]) / R], order=1)
        return np.minimum(np.minimum(a - WAND, self.rechts - T - x), x - self.links - T)


def liter(maske):
    return maske.sum() * R ** 3 / 1e6


def korb_r(z):
    """Angenommene Korbform wie modell.bau_chassis."""
    return m.MAGNET_D / 2 + (m.AUSSCHNITT_D / 2 - 3 - m.MAGNET_D / 2) * (z - Z1 + 85) / 85


def lage_chassis(s):
    """Sucht die Mitte mit dem grössten Rand am Korbflansch, bei freiem Magneten und Korb."""
    w = np.linspace(0, 2 * pi, 72, endpoint=False)
    rand = (edt(np.pad(s.grund, 1))[1:-1, 1:-1] - .5) * R  # Kante liegt eine halbe Rasterweite neben der Zellmitte
    best = (-1e9,)
    for xc in XCS:
        for cy in np.arange(195, 260):
            r = map_coordinates(rand, [[(xc + 155.6 * np.cos(a) - f.X0) / R for a in w],
                                       [(cy + 155.6 * np.sin(a) - f.Y0) / R for a in w]], order=1).min()
            if r <= best[0]:
                continue
            zm = np.arange(Z1 - m.EINBAUTIEFE, Z1 - 84, 4)
            lm = min(s.tiefe(xc + m.MAGNET_D / 2 * np.cos(w), cy + m.MAGNET_D / 2 * np.sin(w), np.full(72, z)).min() for z in zm)
            lk = min(s.tiefe(xc + korb_r(z) * np.cos(w), cy + korb_r(z) * np.sin(w), np.full(72, z)).min()
                     for z in np.arange(Z1 - 84, ZS, 4))
            if lm >= LUFT_MAGNET and lk >= LUFT_KORB:
                best = (r, xc, float(cy), lm, lk)
    return best


def kabelfach(h, rechts):
    """Platz für eine flach liegende Kabelspule rechts der Box: (Höhe bis Ladeboden, x, y)."""
    n = int(SPULE_D / 2 / R)
    kreis = np.hypot(*np.mgrid[-n:n + 1, -n:n + 1]) <= n
    best = (-1e9, 0, 0)
    for x in np.arange(rechts + SPULE_D / 2 + 3, 420, 6):
        for y in np.arange(HINTEN + SPULE_D / 2, 340, 8):
            i, j = Schale.ij(x, y)
            a = h[i - n:i + n + 1, j - n:j + n + 1]
            if a.shape == kreis.shape and (luft := -a[kreis].max()) > best[0]:
                best = (float(luft), float(x), float(y))
    fach = np.clip(-10 - h, 0, None) * ((XX > rechts + 3) & (YY > HINTEN) & (YY < VORNE) & (h < -40))
    return best, fach.sum() * R * R / 1e6


def umriss(maske, a, b, tol=0.8):
    """Grösste Kontur einer Maske als vereinfachtes Vieleck."""
    linien = contourpy.contour_generator(b, a, np.pad(maske, 0).astype(float)).lines(0.5)
    p = max(linien, key=len)[:-1][:, ::-1]

    def rdp(q):
        if len(q) < 3:
            return q
        v = q[-1] - q[0]
        e = np.abs(v[0] * (q[:, 1] - q[0, 1]) - v[1] * (q[:, 0] - q[0, 0])) / (np.hypot(*v) or 1)
        k = int(e.argmax())
        return q[[0, -1]] if e[k] < tol else np.r_[rdp(q[:k + 1])[:-1], rdp(q[k:])]

    k = len(p) // 2
    p = np.r_[rdp(p[:k + 1])[:-1], rdp(np.r_[p[k:], p[:1]])[:-1]]
    return [tuple(map(float, q)) for q in p]


def bau(s, xc, cy):
    holz = {}
    deckel = extrude(Plane.XY.offset(ZS) * Polygon(*umriss(s.grund, X, Y), align=None), T, dir=(0, 0, 1))
    holz["Schallwand"] = deckel - Pos(xc, cy, ZS - 1) * Cylinder(m.AUSSCHNITT_D / 2, T + 2, align=UNTEN)

    def platte(x, dicke=T, nur_vorne=True):
        """Querplatte, passt über die ganze Dicke in den Hohlraum."""
        i0, i1 = Schale.ij(x - dicke / 2, 0)[0], Schale.ij(x + dicke / 2, 0)[0]
        profil = ((s.d[i0:i1 + 1] > WAND) & (Z < ZS)).all(0)
        if TASCHE and nur_vorne:  # sonst lässt sich das Teil nicht von oben einsetzen
            profil = profil & (Y >= HINTEN + WAND)[:, None]
        return profil, Plane(origin=(x - dicke / 2, 0, 0), x_dir=(0, 1, 0), z_dir=(1, 0, 0))

    def koerper(profil, ebene, dicke=T):
        k = extrude(ebene * Polygon(*umriss(profil, Y, Z, 0.4), align=None), dicke, dir=(1, 0, 0))
        return k & m.quader(-900, 900, -200, 900, -400, ZS)

    profil, ebene = platte(s.rechts - T / 2)
    holz["Seitenwand rechts"] = koerper(profil, ebene)
    if LINKS_WAND is not None:
        holz["Seitenwand links"] = koerper(*platte(LINKS_WAND + T / 2))
    frei = Pos(xc, cy, Z1 - 85) * Cone(m.MAGNET_D / 2 + 8, m.AUSSCHNITT_D / 2 + 5, 85, align=UNTEN) + Pos(xc, cy, Z1 - m.EINBAUTIEFE - m.POLKERN_LUFT) * Cylinder(
        m.MAGNET_D / 2 + 8, m.EINBAUTIEFE + m.POLKERN_LUFT - 85, align=UNTEN)
    for n, x in enumerate(RIPPEN, 1):
        profil, ebene = platte(x)
        loch = edt(np.pad(profil, 1))[1:-1, 1:-1] * R > STEG
        k = koerper(profil, ebene)
        if loch.sum() * R * R > 1500:
            k = k - koerper(loch, ebene)
        holz[f"Rippe {n}"] = k - frei
    # Versteifung der flachen Rückwand und des Bodens hinter dem Magneten
    for n, x in (("links", xc - 60), ("rechts", xc + 60)):
        profil, ebene = platte(x, nur_vorne=False)
        holz[f"Winkelrippe {n}"] = (koerper(profil, ebene) & m.quader(-900, 900, 0, 900, -400, Z1 - 85)) - (
            m.quader(-900, 900, HINTEN + WAND + 40, 900, -280, 0)) - frei

    # Leimleiste ringsum unter der Schallwand
    oben = s.d[:, :, int(np.searchsorted(Z, ZS - LEIMLEISTE))] > WAND
    oben &= (XX < s.rechts - T) & (XX >= s.links + T)
    leiste2d = oben & (edt(oben) * R <= LEIMLEISTE) & (np.hypot(XX - xc, YY - cy) > m.AUSSCHNITT_D / 2 + 3)
    leiste = leiste2d[:, :, None] & (Z >= ZS - LEIMLEISTE) & (Z < ZS)

    m.Z1, alt = Z1, m.Z1
    chassis = {n: Pos(xc, 0, 0) * t for n, t in m.bau_chassis(cy).items()}
    m.Z1 = alt
    return holz, chassis, leiste


STUETZEN = [(-435, 230), (-345, 90), (-345, 395), (-205, 395), (0, 405), (150, 395), (None, 330), (None, 100)]  # None: über der Seitenwand


def stuetzen():
    """Klötze auf der Schallwand, tragen den Ladeboden (die Schaumstoffwanne fällt weg)."""
    return {f"Stütze {i}": m.quader(x - 20, x + 20, y - 12, y + 12, Z1, 0) for i, (x, y) in enumerate(stuetz_lage(), 1)}


def stuetz_lage():
    return [(RECHTS - 24 if x is None else x, y) for x, y in STUETZEN]


# ---------------------------------------------------------------- Netze
def netz(feld, lo=(f.X0, f.Y0, Z[0])):
    """Fläche feld = 0 (innen positiv) als PolyData."""
    b = vtk.vtkImageData()
    b.SetDimensions(*feld.shape)
    b.SetSpacing(R, R, R)
    b.SetOrigin(*lo)
    b.GetPointData().SetScalars(numpy_to_vtk(feld.ravel(order="F").astype(np.float32), deep=1))
    c = vtk.vtkFlyingEdges3D()
    c.SetInputData(b)
    c.SetValue(0, 0.0)
    c.ComputeNormalsOff()
    c.Update()
    return c.GetOutput()


def netz_schale(s):
    d = gaussian_filter(s.d, 0.8)
    feld = np.minimum(np.minimum(d, WAND - d), np.minimum(np.minimum(s.rechts - XX, XX - s.links)[:, :, None], ZS - Z))
    feld[:, :, -1] = -1
    return netz(feld)


def netz_maske(maske):
    return netz(gaussian_filter(maske.astype(float), 0.6) - 0.5)


def polydata(form):
    pkt, dreiecke = form.tessellate(0.2, 0.1)
    vp, vc = vtk.vtkPoints(), vtk.vtkCellArray()
    for p in pkt:
        vp.InsertNextPoint(p.X, p.Y, p.Z)
    for d in dreiecke:
        vc.InsertNextCell(3, d)
    pd = vtk.vtkPolyData()
    pd.SetPoints(vp)
    pd.SetPolys(vc)
    return pd


def raster(pd):
    """Voxel (gleiches Raster wie Z) innerhalb eines geschlossenen Netzes."""
    n = (len(X), len(Y), len(Z))
    st = vtk.vtkPolyDataToImageStencil()
    st.SetInputData(pd)
    st.SetOutputOrigin(f.X0 + .13, f.Y0 + .17, Z[0] + .11)
    st.SetOutputSpacing(R, R, R)
    st.SetOutputWholeExtent(0, n[0] - 1, 0, n[1] - 1, 0, n[2] - 1)
    b = vtk.vtkImageStencilToImage()
    b.SetInputConnection(st.GetOutputPort())
    b.SetInsideValue(1)
    b.SetOutsideValue(0)
    b.SetOutputScalarTypeToUnsignedChar()
    b.Update()
    return vtk_to_numpy(b.GetOutput().GetPointData().GetScalars()).reshape(n, order="F") > 0


def raster_form(form):
    return np.any([raster(polydata(k)) for k in form.solids()], axis=0)


def dicht(schale, teile, xc, cy):
    """Flutet von aussen. Der Ausschnitt ist verschlossen. Gibt (dicht, Innenraum in l) zurück."""
    voll = schale.copy()
    for t in teile:
        voll |= t
    k = raster_form(Pos(xc, cy, ZS) * Cylinder(m.AUSSCHNITT_D / 2 + 2, T, align=UNTEN))
    luft, _ = label(~np.pad(voll | k, 1))
    i, j = Schale.ij(xc, cy)
    innen = luft[i + 1, j + 1, int((-290 - Z[0]) / R) + 1]
    return bool(innen and innen != luft[0, 0, 0]), liter(luft == innen)


def rechne(h, rechts=RECHTS):
    s = Schale(h, rechts)
    r, xc, cy, lm, lk = lage_chassis(s)
    return s, r, xc, cy, lm, lk


HUB, VOR = np.arange(0, 340, 4), np.arange(0, 72, 2)  # Heben und Schieben nach vorne


def luftfeld(h):
    """Abstand zum Blech, nach oben über die Ladekante hinaus verlängert."""
    z = np.arange(Z[0], 62, R)
    return edt(np.pad(~voll3d(h, z), ((0, 0), (0, 0), (0, 200)), constant_values=True)) * R


def wegkarte(box, luft):
    """Kleinste Luft der Box für jede Kombination aus Hub und Schub."""
    i, j, k = np.nonzero(box & ~binary_erosion(box))
    return np.array([[luft[i, np.minimum(j + dy // 2, len(Y) - 1), k + dz // 2].min() for dy in VOR] for dz in HUB])


def tasche(box, h):
    """Raum unter der Blende, der auf dem Weg nach oben überall frei bleibt.

    Der Weg nutzt bei jedem Hub den grössten Schub nach vorne, bei dem die Box ohne Tasche genug Luft hat.
    """
    luft = luftfeld(h)
    soll = np.minimum(WEG_ZIEL, WEG_LUFT + HUB / 4)
    karte = wegkarte(box, luft)
    frei = karte >= WEG_LUFT
    weg, dy = [], 0
    for zeile, w, ziel in zip(frei, karte, soll):
        moeglich = [b for b in range(len(VOR)) if zeile[min(b, dy):max(b, dy) + 1].all() and b <= dy + 4]
        dy = max(moeglich, key=lambda b: (min(w[b], ziel), b))
        weg.append(dy)
    x0, x1, y0, z1 = TASCHE
    m0 = ((XX >= x0) & (XX <= x1) & (YY >= y0) & (YY <= HINTEN + 8))[:, :, None] & (Z <= z1)
    m0 &= luft[:, :, :len(Z)] > TASCHE_LUFT + R / 2
    i, j, k = np.nonzero(m0)
    ok = np.ones(len(i), bool)
    for dz, b, luft_soll in zip(HUB, weg, soll):
        ok &= luft[i, j + VOR[b] // 2, k + dz // 2] >= luft_soll + 1
    m0[i[~ok], j[~ok], k[~ok]] = False
    kugel = np.sqrt(sum(a**2 for a in np.mgrid[-4:5, -4:5, -4:5])) <= 4
    return binary_opening(m0, kugel)  # keine Zacken unter 16 mm


def einsetzen(box, h):
    """Prüft am fertigen Netz, ob es einen Weg nach oben gibt (Heben und Schieben, ohne Kippen)."""
    w = wegkarte(box, luftfeld(h))
    for grenze in np.arange(8, 0, -.5):
        bild, _ = label(w >= min(grenze, w[0, 0]))
        if bild[0, 0] and (bild[-1] == bild[0, 0]).any():
            k = min(grenze, w[0, 0])
            weit, _ = label(w[5:] >= 6)  # ab 20 mm Hub
            print("Ab 20 mm Hub überall mindestens 6 mm Luft:", "ja" if set(weit[0][weit[0] > 0]) & set(weit[-1]) else "nein")
            print(f"Einsetzen mit Schieben nach vorne: ja, kleinste Luft unterwegs {k:.1f} mm, dabei bis {max(VOR[z.argmax()] for z in bild == bild[0, 0] if z.any())} mm nach vorne")
            return
    print("Einsetzen mit Schieben nach vorne: NEIN, kein freier Weg")


def breite(h):
    print("Seitenwand x | brutto l | Rand | Chassis x/y | Spule 28 cm: Höhe frei bis Ladeboden (x/y) | Kabelfach l")
    for re in (240, 330, 380, 410, 530):
        s, r, xc, cy, *_ = rechne(h, re)
        (luft, x, y), v = kabelfach(h, re)
        print(f"{re:5d} | {liter(s.innen):.1f} | {r:.0f} | {xc}/{cy:.0f} | {luft:.0f} mm ({x:.0f}/{y:.0f}) | {v:.1f}")


def main(modus):
    blech, wanne = karten()
    h = np.maximum(blech, wanne)
    if modus == "breite":
        return breite(h)
    s, r, xc, cy, lm, lk = rechne(h, RECHTS)
    holz, chassis, leiste = bau(s, xc, cy)
    st = stuetzen()
    vox = {n: raster_form(t) for n, t in holz.items()}
    schale_pd = netz_schale(s)
    schale = raster(schale_pd)

    # Klebefuge der Seitenwand: Keil zwischen gerader Platte und schräger Schale, mit Füllharz und Matte schliessen
    waende = [n for n in vox if n.startswith("Seitenwand")]
    fuge = s.aussen & ((XX >= RECHTS - T) | (XX < s.links + T))[:, :, None] & (Z < ZS) & ~schale & ~np.any([vox[n] for n in waende], axis=0)

    brutto = liter(s.innen)
    einbau = [vox[n] & s.innen for n in vox if n != "Schallwand" and n not in waende] + [leiste & s.innen]
    holz_innen = liter(np.any(einbau, axis=0))
    netto = brutto - holz_innen - m.CHASSIS_LITER - m.STREBEN_LITER_RESERVE
    gfk_kg = liter(schale) * DICHTE_GFK
    holz_kg = (sum(m.liter(t) for t in [*holz.values(), *st.values()]) + liter(leiste)) * .75
    print(f"Chassis Mitte x {xc}, y {cy:.0f}")
    print(f"Brutto {brutto:.1f} l, Holz innen {holz_innen:.1f} l, NETTO {netto:.1f} l, Qtc {0.433 * sqrt(1 + 162.3 / netto):.2f}")
    print(f"Gewicht ohne Chassis: GFK {gfk_kg:.1f} kg + Holz {holz_kg:.1f} kg = {gfk_kg + holz_kg:.1f} kg")
    print(f"Kleinster Rand Flansch bis Kante Schallwand: {r:.0f} mm (Ziel 28)")
    print(f"Luft am Magneten zur GFK-Wand {lm:.0f} mm, am Korb {lk:.0f} mm (Korbform angenommen)")
    print(f"Luft über Sicke bei vollem Hub: {LUFT_OBEN - (m.GESAMTTIEFE - m.EINBAUTIEFE) - m.XMAX:.1f} mm (mind. 8)")

    # Aussenseite gegen beide Scans, unabhängig vom Aufbau: jeder Eckpunkt des fertigen Netzes
    p = vtk_to_numpy(schale_pd.GetPoints().GetData())
    for n, k in (("Blech und Blende", blech), ("Unterseite Schaumstoffwanne", wanne)):
        d = edt(~voll3d(k)) * R
        w = map_coordinates(d, [(p[:, 0] - f.X0) / R, (p[:, 1] - f.Y0) / R, (p[:, 2] - Z[0]) / R], order=1)
        i = int(w.argmin())
        print(f"Abstand Schale zu {n}: kleinster {w[i]:.1f} mm bei {p[i].round()}")
    q = vtk_to_numpy(polydata(holz["Schallwand"]).GetPoints().GetData())
    w = map_coordinates(edt(~(h[:, :, None] >= Z)) * R, [(q[:, 0] - f.X0) / R, (q[:, 1] - f.Y0) / R, (q[:, 2] - Z[0]) / R], order=1)
    print(f"Abstand Schallwand zu Blech, Blende und Wanne: kleinster {w.min():.1f} mm")
    # Senkrecht einsetzbar: über keinem Punkt der Box darf in der Säule Blech liegen
    box = schale | np.any(list(vox.values()), axis=0)
    if TASCHE:
        einsetzen(box, blech)
    unterste = np.where(box.any(2), Z[box.argmax(2)], 999)
    if not TASCHE:
        print(f"Senkrecht einsetzbar: {'ja' if (unterste > h).all() else 'NEIN'}, kleinste senkrechte Luft {(unterste - h)[box.any(2)].min():.1f} mm")

    ok, v = dicht(schale, [*vox.values(), leiste, fuge], xc, cy)
    print(f"Dichtheit mit gefüllter Klebefuge an der Seitenwand: {'dicht' if ok else 'UNDICHT'}, Innenraum {v:.1f} l")
    ok1, _ = dicht(schale, [*vox.values(), leiste], xc, cy)
    platz = max(2 * edt(np.pad(fuge[i], 1)).max() * R for i in np.where(fuge.any((1, 2)))[0])
    print(f"Ohne Füllung: {'dicht' if ok1 else 'undicht'}. Fuge {liter(fuge) * 1000:.0f} cm3, bis ca. {platz:.0f} mm breit")
    ok2, _ = dicht(schale, [*(t for n, t in vox.items() if n != "Seitenwand rechts"), leiste, fuge], xc, cy)
    print(f"Gegenprobe ohne Seitenwand: {'dicht (Prüfung taugt nichts)' if ok2 else 'undicht, wie erwartet'}")

    treffer = 0
    teile = list(holz.items()) + list(st.items())
    for i, (a, s1) in enumerate(teile):
        for b, t in [*teile[i + 1:], *chassis.items()]:
            if (b == "Flansch" and a == "Schallwand"):
                continue
            if (v := m.ueberschneidung(s1, t)) > .05:
                treffer += 1
                print(f"KOLLISION {a} mit {b}: {v:.1f} cm3")
    for n, t in chassis.items():
        for a, k in (("GFK", schale), ("Leimleiste", leiste)):
            if (c := liter(raster_form(t) & k) * 1000) > .1:
                treffer += 1
                print(f"KOLLISION {n} mit {a}: {c:.1f} cm3")
    print(f"Kollisionen: {treffer}")
    for i, (x, y) in enumerate(stuetz_lage(), 1):
        a = [s.grund[Schale.ij(x + dx, y + dy)] for dx in (-20, 20) for dy in (-12, 12)]
        if not all(a):
            print(f"Stütze {i} steht über die Schallwand hinaus")

    (luft, x, y), v = kabelfach(h, RECHTS)
    lage = f"liegt bei x {x:.0f}, y {y:.0f} mit {luft:.0f} mm Höhe bis Ladeboden" if luft > 0 else "passt nicht flach hinein"
    print(f"Freier Raum rechts: {v:.1f} l, Spule {SPULE_D} mm {lage}")
    zeile = (h[:, Schale.ij(0, 100)[1]:Schale.ij(0, 380)[1]] < ZS).all(1)
    print(f"Freie Breite auf Höhe der Schallwand: links {X[s.grund.any(1)].min() - X[zeile].min():.0f} mm, rechts {X[zeile].max() - X[s.grund.any(1)].max():.0f} mm")
    for k in (0.98, 0.99, 1.01, 1.02):
        s2, r2, xc2, cy2, *_ = rechne(massstab(h, k), RECHTS)
        print(f"Mulde mit Faktor {k}: brutto {liter(s2.innen):.1f} l, Rand {r2:.0f} mm")

    print("Holzteile (mm, Hüllmass, Form von der fertigen Schale abnehmen)")
    for n, t in holz.items():
        g = t.bounding_box().size
        a, b, c = sorted((g.X, g.Y, g.Z), reverse=True)
        print(f"  {n}: {a:.0f} x {b:.0f} x {c:.0f}, Körper {len(t.solids())}")
    if modus != "pruefen":
        ausgabe(schale_pd, holz, st, chassis, netz_maske(leiste), h)


# ---------------------------------------------------------------- Ausgabe
GFK, KABEL = (0.35, 0.55, 0.50), (0.85, 0.45, 0.10)


def ausgabe(schale, holz, st, chassis, leiste, h):
    import bilder as b
    from pxr import Gf, Usd, UsdGeom, UsdShade, UsdUtils, Sdf
    OUT.mkdir(exist_ok=True)
    b.OUT = OUT
    deci = vtk.vtkQuadricDecimation()
    deci.SetInputData(schale)
    deci.SetTargetReduction(0.7)
    deci.Update()
    schale = deci.GetOutput()

    class Netz:
        """PolyData mit der Schnittstelle, die bilder.aktor erwartet."""

        def __init__(self, pd):
            self.p = vtk_to_numpy(pd.GetPoints().GetData())
            self.t = vtk_to_numpy(pd.GetPolys().GetConnectivityArray()).reshape(-1, 3)

        def tessellate(self, *_):
            from types import SimpleNamespace as P
            return [P(X=a, Y=c, Z=d) for a, c, d in self.p.tolist()], self.t.tolist()

    # Scan gedreht, wie er geprüft wurde
    r = vtk.vtkSTLReader()
    r.SetFileName(str(f.SCAN))
    t = vtk.vtkTransform()
    t.Translate(40, 0, 0)
    t.RotateZ(-f.DREHUNG)
    t.Translate(-40, 0, 0)
    tf = vtk.vtkTransformFilter()
    tf.SetTransform(t)
    tf.SetInputConnection(r.GetOutputPort())
    tf.Update()
    scan, gfk, lei = Netz(tf.GetOutput()), Netz(schale), Netz(leiste)
    ho, sz, ch = list(holz.values()), list(st.values()), list(chassis.values())

    export_step(Compound(label=f"Entwurf {NAME.upper()}, Holz und Chassis", children=[
        m.gruppe("Holz", holz, m.MDF), m.gruppe("Stützen", st, m.MULTIPLEX), m.gruppe("JL 12W6 v1", chassis, m.SCHWARZ)]), OUT / f"holz_{NAME}.step")
    ap = vtk.vtkAppendPolyData()
    for pd in [schale, leiste, *map(polydata, ho + sz + ch)]:
        ap.AddInputData(pd)
    w = vtk.vtkSTLWriter()
    w.SetFileTypeToBinary()
    w.SetInputConnection(ap.GetOutputPort())
    w.SetFileName(str(OUT / f"subwoofer_{NAME}.stl"))
    w.Write()
    w = vtk.vtkSTLWriter()
    w.SetFileTypeToBinary()
    w.SetInputData(schale)
    w.SetFileName(str(OUT / "gfk_schale.stl"))
    w.Write()

    for datei, mit_mulde in ((f"subwoofer_{NAME}.usdz", False), (f"subwoofer_{NAME}_in_mulde.usdz", True)):
        roh = OUT / "tmp.usdc"
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, "Y")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/G").GetPrim())
        gruppen = [("GFK", [gfk], GFK), ("Leiste", [lei], b.PLEX), ("Holz", ho, b.HOLZ), ("Stuetzen", sz, b.PLEX), ("Chassis", ch, b.DUNKEL)]
        if mit_mulde:
            gruppen.append(("Mulde", [scan], b.STAHL))
        for name, formen, farbe in gruppen:
            ma = UsdShade.Material.Define(stage, f"/G/Mat{name}")
            sh = UsdShade.Shader.Define(stage, f"/G/Mat{name}/S")
            sh.CreateIdAttr("UsdPreviewSurface")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*farbe))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.7)
            ma.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            for i, form in enumerate(formen):
                pkt, tri = form.tessellate(0.3, 0.2)
                me = UsdGeom.Mesh.Define(stage, f"/G/{name}{i}")
                me.CreatePointsAttr([Gf.Vec3f(q.X / 1000, q.Z / 1000, -q.Y / 1000) for q in pkt])
                me.CreateFaceVertexCountsAttr([3] * len(tri))
                me.CreateFaceVertexIndicesAttr([int(k) for d in tri for k in d])
                me.CreateSubdivisionSchemeAttr("none")
                me.CreateDoubleSidedAttr(True)
                UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(ma)
        stage.GetRootLayer().Export(str(roh))
        UsdUtils.CreateNewUsdzPackage(str(roh), str(OUT / datei))
        roh.unlink()

    luft, x, y = kabelfach(h, RECHTS)[0]
    spule = [Pos(x, y, -luft + 2) * (Cylinder(SPULE_D / 2, 70, align=UNTEN) - Cylinder(SPULE_D / 2 - 70, 70, align=UNTEN))] if luft > 0 else []
    ziel, alles = (0, 220, -170), [([gfk], GFK, 1), (ho, b.HOLZ, 1), (sz, b.PLEX, 1), (ch, b.DUNKEL, 1)]
    offen = [([gfk], GFK, 1), ([lei], b.PLEX, 1), ([k for n, k in holz.items() if n != "Schallwand"], b.HOLZ, 1)]
    b.bild("1_box.png", alles, (700, -1000, 700), ziel, zoom=1.3)
    b.bild("2_von_unten.png", alles, (500, 1000, -900), ziel, zoom=1.3)
    b.bild("3_box_offen.png", offen, (400, -700, 1100), ziel, zoom=1.2)
    mulde = ([scan], b.STAHL, 1)
    b.bild("4_in_mulde.png", [*alles, (spule, KABEL, 1), mulde], (100, -500, 1500), ziel, zoom=1.8)
    b.bild("5_laengsschnitt.png", [*alles, mulde], (2000, 220, -170), ziel, schnitt=((XS[0], 0, 0), (-1, 0, 0)), zoom=1.6)
    b.bild("6_querschnitt.png", [*alles, ([lei], b.PLEX, 1), (spule, KABEL, 1), mulde], (0, -2000, -170), ziel, schnitt=((0, 200, 0), (0, 1, 0)), zoom=1.6)


XS = [-40]  # Lage des Längsschnitts, nahe der Mitte des Chassis

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
