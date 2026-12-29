"""Steifigkeit der GFK-Wanne: Verformung durch den Schalldruck und Eigenfrequenzen.

Finite Elemente mit flachen Dreiecksschalen (CST + DKT). GFK-Schale, Schallwand, Seitenwände und Rippen sind
eigene Netze, die an den Klebestellen gekoppelt werden (Klebung starr angenommen). Das Chassis wirkt nur als Masse.

Aufruf: poetry run python steifigkeit.py kontrolle        (Prüfung an Platten mit bekannter Lösung)
        poetry run python steifigkeit.py g2 [Dicke mm] [ohne=Winkelrippe] [e=6] [rippe=150] [netz=9] [korb=weich]
"""

import importlib
import sys
from math import pi, sqrt

import numpy as np
import vtk
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh, splu
from scipy.spatial import Delaunay
from vtk.util.numpy_support import vtk_to_numpy

E_GFK, E_MDF, NU = 7e9, 3e9, .3  # Pa. Handlaminat aus Matte ca. 6 bis 8 GPa, MDF ca. 2.5 bis 3.5 GPa
RHO_GFK, RHO_MDF = 1500, 750
CHASSIS_KG = 9  # Annahme, Gewicht des 12W6 nicht belegt
NETZ = 12  # mm
KT, KR = 1e9, 1e5  # Kopplung an den Klebestellen (N/m, Nm/rad)


def elemente(p, tri, dicke, e):
    """Steifigkeit aller Dreiecke im globalen System, 18 x 18, und Flächen und Normalen."""
    a, b, c = (p[tri[:, i]] for i in range(3))
    ex = (b - a) / np.linalg.norm(b - a, axis=1)[:, None]
    n = np.cross(b - a, c - a)
    fl2 = np.linalg.norm(n, axis=1)
    n = n / fl2[:, None]
    ey = np.cross(n, ex)
    rot = np.stack([ex, ey, n], 1)
    x = np.stack([np.zeros(len(tri)), ((b - a) * ex).sum(1), ((c - a) * ex).sum(1)], 1)
    y = np.stack([np.zeros(len(tri)), np.zeros(len(tri)), ((c - a) * ey).sum(1)], 1)
    d = e / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    m = len(tri)
    k = np.zeros((m, 18, 18))
    # Scheibe (CST)
    bm = np.zeros((m, 3, 6))
    for i in range(3):
        j, l = (i + 1) % 3, (i + 2) % 3
        bm[:, 0, 2 * i] = bm[:, 2, 2 * i + 1] = (y[:, j] - y[:, l]) / fl2
        bm[:, 1, 2 * i + 1] = bm[:, 2, 2 * i] = (x[:, l] - x[:, j]) / fl2
    im = [0, 1, 6, 7, 12, 13]
    k[np.ix_(range(m), im, im)] += np.einsum("mji,jk,mkl,m->mil", bm, d * dicke, bm, fl2 / 2)
    # Platte (DKT nach Batoz)
    P, q, r, t = {}, {}, {}, {}
    for kk, (i, j) in {4: (1, 2), 5: (2, 0), 6: (0, 1)}.items():
        xx, yy = x[:, i] - x[:, j], y[:, i] - y[:, j]
        l2 = xx**2 + yy**2
        P[kk], q[kk], r[kk], t[kk] = -6 * xx / l2, 3 * xx * yy / l2, 3 * yy**2 / l2, -6 * yy / l2
    x31, y31, x12, y12 = x[:, 2] - x[:, 0], y[:, 2] - y[:, 0], x[:, 0] - x[:, 1], y[:, 0] - y[:, 1]
    ib = [2, 3, 4, 8, 9, 10, 14, 15, 16]
    for u, v in ((.5, 0), (.5, .5), (0, .5)):
        s, o = 1 - 2 * u, 1 - 2 * v
        hxu = np.stack([P[6] * s + (P[5] - P[6]) * v, q[6] * s - (q[5] + q[6]) * v, -4 + 6 * (u + v) + r[6] * s - v * (r[5] + r[6]),
                        -P[6] * s + v * (P[4] + P[6]), q[6] * s - v * (q[6] - q[4]), -2 + 6 * u + r[6] * s + v * (r[4] - r[6]),
                        -v * (P[5] + P[4]), v * (q[4] - q[5]), -v * (r[5] - r[4])], 1)
        hyu = np.stack([t[6] * s + v * (t[5] - t[6]), 1 + r[6] * s - v * (r[5] + r[6]), -q[6] * s + v * (q[5] + q[6]),
                        -t[6] * s + v * (t[4] + t[6]), -1 + r[6] * s + v * (r[4] - r[6]), -q[6] * s - v * (q[4] - q[6]),
                        -v * (t[4] + t[5]), v * (r[4] - r[5]), -v * (q[4] - q[5])], 1)
        hxv = np.stack([-P[5] * o - u * (P[6] - P[5]), q[5] * o - u * (q[5] + q[6]), -4 + 6 * (u + v) + r[5] * o - u * (r[5] + r[6]),
                        u * (P[4] + P[6]), u * (q[4] - q[6]), -u * (r[6] - r[4]),
                        P[5] * o - u * (P[4] + P[5]), q[5] * o + u * (q[4] - q[5]), -2 + 6 * v + r[5] * o + u * (r[4] - r[5])], 1)
        hyv = np.stack([-t[5] * o - u * (t[6] - t[5]), 1 + r[5] * o - u * (r[5] + r[6]), -q[5] * o + u * (q[5] + q[6]),
                        u * (t[4] + t[6]), u * (r[4] - r[6]), -u * (q[4] - q[6]),
                        t[5] * o - u * (t[4] + t[5]), -1 + r[5] * o + u * (r[4] - r[5]), -q[5] * o - u * (q[4] - q[5])], 1)
        w = lambda v1: v1[:, None]
        bb = np.stack([w(y31) * hxu + w(y12) * hxv, -w(x31) * hyu - w(x12) * hyv,
                       -w(x31) * hxu - w(x12) * hxv + w(y31) * hyu + w(y12) * hyv], 1) / fl2[:, None, None]
        k[np.ix_(range(m), ib, ib)] += np.einsum("mji,jk,mkl,m->mil", bb, d * dicke**3 / 12, bb, fl2 / 6)
    # Drehung um die Normale: kleine Steifigkeit gegen Singularität
    for i in (5, 11, 17):
        k[:, i, i] += 1e-3 * e * dicke**3 / 12
    gross = np.zeros((m, 18, 18))
    for i in range(6):
        gross[:, 3 * i:3 * i + 3, 3 * i:3 * i + 3] = rot
    return np.einsum("mji,mjk,mkl->mil", gross, k, gross), fl2 / 2, n


class Modell:
    def __init__(self):
        self.p, self.n = [], 0
        self.i, self.j, self.v = [], [], []
        self.masse, self.kraft, self.teile = [], [], {}

    def dazu(self, name, p, tri, dicke, e, rho, richtung=None):
        """p in m. richtung(mitten, normalen) gibt +1 oder -1 für aussen, None = kein Druck."""
        k, fl, n = elemente(p, tri, dicke, e)
        dof = (6 * (tri[:, :, None] + self.n) + np.arange(6)).reshape(len(tri), 18)
        self.i.append(np.repeat(dof, 18, 1).ravel())
        self.j.append(np.tile(dof, (1, 18)).ravel())
        self.v.append(k.ravel())
        ms, kr = np.zeros(len(p)), np.zeros((len(p), 3))
        for c in range(3):
            np.add.at(ms, tri[:, c], fl * dicke * rho / 3)
            if richtung is not None:
                np.add.at(kr, tri[:, c], (fl * richtung(p[tri].mean(1), n))[:, None] * n / 3)
        self.teile[name] = (self.n, p, tri)
        self.p.append(p)
        self.n += len(p)
        self.masse.append(ms)
        self.kraft.append(kr)

    def koppeln(self, name, knoten, an, grenze):
        """Bindet Knoten von name starr an die nächste Stelle von an, falls näher als grenze (m)."""
        o1, p, _ = self.teile[name]
        o2, q, tri = self.teile[an]
        ort = vtk.vtkStaticCellLocator()
        ort.SetDataSet(poly(q, tri))
        ort.BuildLocator()
        cp, zelle, sub, dist = [0.0] * 3, vtk.mutable(0), vtk.mutable(0), vtk.mutable(0.0)
        zahl = 0
        for k in knoten:
            ort.FindClosestPoint(p[k], cp, zelle, sub, dist)
            if float(dist) > grenze**2:
                continue
            zahl += 1
            t = tri[int(zelle)]
            a, b, c = q[t]
            w = np.linalg.lstsq(np.vstack([np.c_[a, b, c], np.full(3, 1.0)]), np.r_[cp, 1], rcond=None)[0]
            r = p[k] - np.array(cp)
            kreuz = np.array([[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]])  # theta x r
            z = np.zeros((6, 24))
            z[:, :6] = np.eye(6)
            for m, g in enumerate(w):
                z[:, 6 + 6 * m:12 + 6 * m] = -g * np.eye(6)
                z[:3, 9 + 6 * m:12 + 6 * m] = -g * kreuz
            kk = z.T @ np.diag([KT] * 3 + [KR] * 3) @ z
            dof = np.r_[6 * (k + o1) + np.arange(6), (6 * (t[:, None] + o2) + np.arange(6)).ravel()]
            self.i.append(np.repeat(dof, 24))
            self.j.append(np.tile(dof, 24))
            self.v.append(kk.ravel())
        return zahl

    def stern(self, knoten, mitte):
        """Starrer Korb: ein Knoten im Schwerpunkt des Chassis, starr mit dem Rand des Ausschnitts verbunden."""
        alle, neu = np.concatenate(self.p), self.n
        self.p.append(mitte[None])
        self.n += 1
        self.masse.append(np.zeros(1))
        self.kraft.append(np.zeros((1, 3)))
        for k in knoten:
            r = alle[k] - mitte
            z = np.zeros((3, 9))
            z[:, :3] = np.eye(3)
            z[:, 3:6] = -np.eye(3)
            z[:, 6:] = -np.array([[0, r[2], -r[1]], [-r[2], 0, r[0]], [r[1], -r[0], 0]])
            dof = np.r_[6 * k + np.arange(3), 6 * neu + np.arange(6)]
            self.i.append(np.repeat(dof, 9))
            self.j.append(np.tile(dof, 9))
            self.v.append((KT * z.T @ z).ravel())
        return neu

    def matrizen(self):
        n = 6 * self.n
        k = coo_matrix((np.concatenate(self.v), (np.concatenate(self.i), np.concatenate(self.j))), (n, n)).tocsc()
        ms = np.concatenate(self.masse)
        m = np.zeros(n)
        for c in range(3):
            m[c::6] = ms
            m[3 + c::6] = ms * 1e-5
        return k, m


def poly(p, tri):
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    pd, vp, vc = vtk.vtkPolyData(), vtk.vtkPoints(), vtk.vtkCellArray()
    vp.SetData(numpy_to_vtk(np.ascontiguousarray(p), deep=1))
    vc.ImportLegacyFormat(numpy_to_vtkIdTypeArray(np.c_[np.full(len(tri), 3), tri].astype(np.int64).ravel(), deep=1))
    pd.SetPoints(vp)
    pd.SetPolys(vc)
    return pd


def flaechennetz(maske, u, v):
    """Dreiecksnetz einer ebenen Maske: Randpunkte entlang der Kontur, innen Raster. Gibt Punkte (mm), Dreiecke, Randknoten."""
    import contourpy
    rand = []
    for l in contourpy.contour_generator(v, u, maske.astype(float)).lines(.5):
        l = l[:, ::-1]
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(l, axis=0).T))]
        if s[-1] > 40:
            w = np.linspace(0, s[-1], int(s[-1] / NETZ) + 1)[:-1]
            rand.append(np.c_[np.interp(w, s, l[:, 0]), np.interp(w, s, l[:, 1])])
    rand = np.vstack(rand)
    a, b = np.meshgrid(np.arange(u[0], u[-1], NETZ), np.arange(v[0], v[-1], NETZ), indexing="ij")
    innen = np.c_[a.ravel(), b.ravel()]
    drin = lambda q: maske[np.clip(np.round((q[:, 0] - u[0]) / (u[1] - u[0])).astype(int), 0, len(u) - 1),
                           np.clip(np.round((q[:, 1] - v[0]) / (v[1] - v[0])).astype(int), 0, len(v) - 1)]
    innen = innen[drin(innen)]
    innen = innen[np.min(np.hypot(*(innen[:, None] - rand[None]).transpose(2, 0, 1)), 1) > NETZ * .6]
    p = np.vstack([rand, innen])
    t = Delaunay(p).simplices
    x, y = p[t][:, :, 0], p[t][:, :, 1]
    fl = np.abs((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])) / 2
    t = t[drin(p[t].mean(1)) & (fl > 2)]
    nutz = np.unique(t)
    neu = np.full(len(p), -1)
    neu[nutz] = np.arange(len(nutz))
    return p[nutz], neu[t], neu[np.arange(len(rand))][neu[np.arange(len(rand))] >= 0]


def loesen(k, m, f, moden=14):
    """Statische Lösung und tiefste Eigenfrequenzen."""
    lu = splu(k)
    lam, form = eigsh(k, moden, diags(m), sigma=0, which="LM", OPinv=_inv(lu, len(m)))
    return lu.solve(f), np.sqrt(np.abs(lam)) / 2 / pi, form


def _inv(lu, n):
    from scipy.sparse.linalg import LinearOperator
    return LinearOperator((n, n), lu.solve)


def kontrolle():
    a, t, e = .4, .005, 7e9
    d = e * t**3 / 12 / (1 - NU**2)
    u = np.arange(-2, 404, 2.0)
    maske = (np.abs(u[:, None] - 200) <= 200) & (np.abs(u[None] - 200) <= 200)
    p2, tri, rand = flaechennetz(maske, u, u)
    p2 = (p2 - p2.min(0)) / np.ptp(p2, 0) * a
    # schräg im Raum, damit auch die Drehung geprüft wird
    w = np.radians(35)
    dreh = np.array([[1, 0, 0], [0, np.cos(w), -np.sin(w)], [0, np.sin(w), np.cos(w)]])
    p = np.c_[p2, np.zeros(len(p2))] @ dreh.T
    m = Modell()
    m.dazu("Platte", p, tri, t, e, 1500, lambda mi, n: np.sign(n @ dreh[:, 2]))
    k, ms = m.matrizen()
    f = np.zeros(6 * m.n)
    kr = np.concatenate(m.kraft)
    f.reshape(-1, 6)[:, :3] = kr * 1000
    fest = np.zeros(6 * m.n)
    fest.reshape(-1, 6)[rand] = 1e12  # eingespannt
    x, fr, _ = loesen(k + diags(fest).tocsc(), ms, f, 4)
    wmax = (x.reshape(-1, 6)[:, :3] @ dreh[:, 2]).max()
    print(f"Eingespannte Platte 400 x 400 x 5: Durchbiegung {wmax * 1e3:.3f} mm, Formel {.00126 * 1000 * a**4 / d * 1e3:.3f} mm")
    print(f"  Eigenfrequenz {fr.min():.1f} Hz, Formel {35.99 / 2 / pi / a**2 * sqrt(d / 1500 / t):.1f} Hz")
    # Kopplung und Scheibenwirkung: Kragträger als T-Träger aus zwei Platten
    l, b, h = .6, .06, .06
    ux, uy = np.arange(-2, 604, 2.0), np.arange(-2, 64, 2.0)
    mk = (ux[:, None] >= 0) & (ux[:, None] <= 600) & (uy[None] >= 0) & (uy[None] <= 60)
    q, tq, rq = flaechennetz(mk, ux, uy)
    q = (q - q.min(0)) / np.ptp(q, 0) * [l, b]
    m = Modell()
    m.dazu("Gurt", np.c_[q[:, 0], q[:, 1] - b / 2, np.zeros(len(q))], tq, t, e, 1500)
    m.dazu("Steg", np.c_[q[:, 0], np.zeros(len(q)), -t / 2 - q[:, 1]], tq, t, e, 1500)
    m.koppeln("Steg", [i for i in rq if q[i, 1] < 1e-6], "Gurt", .01)
    k, ms = m.matrizen()
    alle = np.concatenate(m.p)
    fest = np.zeros(6 * m.n)
    fest.reshape(-1, 6)[alle[:, 0] < 1e-6] = 1e12
    f = np.zeros(6 * m.n)
    ende = np.nonzero(alle[:, 0] > l - 1e-6)[0]
    f.reshape(-1, 6)[ende, 2] = 10 / len(ende)
    x = splu(k + diags(fest).tocsc()).solve(f)
    a1, a2, z1, z2 = b * t, h * t, 0, -t / 2 - h / 2
    zs = (a1 * z1 + a2 * z2) / (a1 + a2)
    i = b * t**3 / 12 + a1 * (z1 - zs)**2 + t * h**3 / 12 + a2 * (z2 - zs)**2
    print(f"T-Träger aus zwei gekoppelten Platten: {x.reshape(-1, 6)[ende, 2].mean() * 1e3:.3f} mm, Balkenformel {10 * l**3 / 3 / e / i * 1e3:.3f} mm")


def box(name, dicke=5.0, ohne=(), e_gfk=E_GFK, korb=True, rippen=()):
    ent = importlib.import_module(f"entwurf_{name}")
    g = getattr(ent, "g", ent)
    g.RIPPEN = (*g.RIPPEN, *rippen)
    import modell as m
    from scipy.ndimage import gaussian_filter, map_coordinates
    blech, wanne = g.karten()
    h = np.maximum(blech, wanne)
    s, _, xc, cy, *_ = g.rechne(h, g.RECHTS)
    holz, _, _ = g.bau(s, xc, cy)
    li = s.links if g.LINKS_WAND is not None else -9999
    # Mittelfläche der Schale
    feld = np.minimum(gaussian_filter(s.d, 1.0) - dicke / 2, 1e3)
    pd = g.netz(feld)
    ebenen = [((0, 0, g.ZS), (0, 0, -1)), ((g.RECHTS - 9.5, 0, 0), (-1, 0, 0))] + ([((li + 9.5, 0, 0), (1, 0, 0))] if li > -9000 else [])
    for o, n in ebenen:
        pl, cl = vtk.vtkPlane(), vtk.vtkClipPolyData()
        pl.SetOrigin(o)
        pl.SetNormal(n)
        cl.SetInputData(pd)
        cl.SetClipFunction(pl)
        cl.Update()
        pd = cl.GetOutput()
    dr = vtk.vtkTriangleFilter()
    dr.SetInputData(pd)
    dr.PassLinesOff()
    dr.PassVertsOff()
    gl = vtk.vtkWindowedSincPolyDataFilter()
    gl.SetInputConnection(dr.GetOutputPort())
    gl.SetNumberOfIterations(15)
    gl.SetPassBand(.05)
    gl.BoundarySmoothingOff()
    gl.Update()
    de = vtk.vtkQuadricDecimation()
    de.SetInputData(gl.GetOutput())
    flaeche = vtk.vtkMassProperties()
    flaeche.SetInputData(gl.GetOutput())
    flaeche.Update()
    de.SetTargetReduction(1 - 2.3 * flaeche.GetSurfaceArea() / NETZ**2 / gl.GetOutput().GetNumberOfPolys())
    de.Update()
    co = vtk.vtkPolyDataConnectivityFilter()
    # Lange Dreiecke an den Schnittkanten teilen, sonst fehlen dort Koppelpunkte
    vor = vtk.vtkCleanPolyData()
    vor.SetInputData(de.GetOutput())
    fein = vtk.vtkAdaptiveSubdivisionFilter()
    fein.SetInputConnection(vor.GetOutputPort())
    fein.SetMaximumEdgeLength(1.5 * NETZ)
    fein.SetMaximumTriangleArea(NETZ**2)
    fein.SetMaximumNumberOfPasses(30)
    fein.Update()
    co.SetInputData(fein.GetOutput())
    co.SetExtractionModeToLargestRegion()
    cn = vtk.vtkCleanPolyData()
    cn.SetInputConnection(co.GetOutputPort())
    cn.Update()
    p = vtk_to_numpy(cn.GetOutput().GetPoints().GetData()).astype(float)
    tri = vtk_to_numpy(cn.GetOutput().GetPolys().GetConnectivityArray()).reshape(-1, 3)
    fl = np.linalg.norm(np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]), axis=1) / 2
    tri = tri[fl > .5]
    nutz = np.unique(tri)
    p, tri = p[nutz], np.searchsorted(nutz, tri)

    def aussen(mi, n):  # d nimmt nach innen zu
        d = lambda q: map_coordinates(s.d, [(q[:, 0] - g.f.X0) / 2, (q[:, 1] - g.f.Y0) / 2, (q[:, 2] - g.Z[0]) / 2], order=1, mode="nearest")
        return np.where(d(mi * 1000 + 3 * n) < d(mi * 1000 - 3 * n), 1, -1)

    mo = Modell()
    mo.dazu("Schale", p / 1000, tri, dicke / 1000, e_gfk, RHO_GFK, aussen)
    k = int(np.searchsorted(g.Z, g.ZS + 9))
    maske = g.raster_form(holz["Schallwand"])[:, :, k]
    q, tq, rq = flaechennetz(maske, g.X, g.Y)
    z = g.ZS + 9.5
    mo.dazu("Schallwand", np.c_[q, np.full(len(q), z)] / 1000, tq, .019, E_MDF, RHO_MDF, lambda mi, n: np.sign(n[:, 2]))
    kante = [i for i in rq if np.hypot(q[i, 0] - xc, q[i, 1] - cy) < m.AUSSCHNITT_D / 2 + 8]
    ring = mo.teile["Schallwand"][0] + np.array(kante)
    naht = {"Schale/Schallwand": mo.koppeln("Schale", np.nonzero(p[:, 2] > g.ZS - 4)[0], "Schallwand", .035)}
    for n, t in holz.items():
        if n == "Schallwand" or any(n.startswith(o) for o in ohne):
            continue
        v = g.raster_form(t)
        x0 = (t.bounding_box().min.X + t.bounding_box().max.X) / 2
        q, tq, rq = flaechennetz(v[g.Schale.ij(x0, 0)[0]], g.Y, g.Z)
        wand = n.startswith("Seitenwand")
        sg = 1 if n.endswith("rechts") else -1
        mo.dazu(n, np.c_[np.full(len(q), x0), q] / 1000, tq, .019, E_MDF, RHO_MDF, (lambda mi, nn, sg=sg: np.sign(nn[:, 0]) * sg) if wand else None)
        oben = [i for i in rq if q[i, 1] > g.ZS - 8] if not n.startswith("Winkel") else []
        naht[n] = (mo.koppeln(n, [i for i in rq if i not in oben], "Schale", .05 if wand else .014), mo.koppeln(n, oben, "Schallwand", .035))
    kern = mo.stern(ring, np.array([xc, cy, g.Z1 - 80]) / 1000) if korb else None
    kmat, ms = mo.matrizen()
    if korb:
        ms.reshape(-1, 6)[kern] += [CHASSIS_KG] * 3 + [CHASSIS_KG * .07**2] * 3
    else:
        ms.reshape(-1, 6)[ring, :3] += CHASSIS_KG / len(ring)
    kr = np.concatenate(mo.kraft)
    loch = pi * (m.AUSSCHNITT_D / 2000)**2
    kr[ring, 2] += loch / len(ring)
    # Auflage: weicher Filz, nur gegen freie Bewegung
    feder = np.zeros(6 * mo.n)
    feder.reshape(-1, 6)[:mo.teile["Schallwand"][0], :3] = 2e5 / len(p)
    netto = g.liter(s.innen) * .93 - m.CHASSIS_LITER - .3
    vd = .0532 * m.XMAX / 1000
    druck = 1.184 * 346.1**2 * vd / (netto / 1000)
    f = np.zeros(6 * mo.n)
    f.reshape(-1, 6)[:, :3] = kr * druck
    x, fr, form = loesen(kmat + diags(feder).tocsc(), ms, f)
    u = x.reshape(-1, 6)[:, :3]
    dv = (u * kr).sum()
    elast = fr[fr > 60]
    ps, sch = u[:len(p)], np.linalg.norm(u, axis=1)
    j = int(np.linalg.norm(ps, axis=1).argmax())
    eig = form[:, np.argsort(np.where(fr > 60, fr, 1e9))[0]].reshape(-1, 6)[:, :3]
    je = int(np.linalg.norm(eig, axis=1).argmax())
    alle = np.concatenate(mo.p)
    ka = np.linalg.norm(p[tri] - p[np.roll(tri, 1, 1)], axis=2).max(1)
    print(f"{name.upper()} Laminat {dicke:.0f} mm, E {e_gfk / 1e9:.0f} GPa{', ohne ' + ', '.join(ohne) if ohne else ''}{'' if korb else ', Korb weich'}{f', Zusatzrippe {rippen}' if rippen else ''}, Netz {NETZ} mm: Druck {druck:.0f} Pa, "
          f"Restkraft {np.linalg.norm(kr.sum(0)) / np.abs(kr).sum() * 100:.1f} %\n"
          f"  Schale verformt sich höchstens {np.linalg.norm(ps[j]) * 1e3:.2f} mm bei {p[j].round()}, ganze Box {sch.max() * 1e3:.2f} mm\n"
          f"  Volumenänderung {dv * 1e6:.1f} cm3 = {dv / vd * 100:.1f} % der Membran, Verlust {-20 * np.log10(1 - dv / vd):.2f} dB\n"
          f"  Tiefste Eigenfrequenzen {', '.join(f'{v:.0f}' for v in np.sort(elast)[:4])} Hz, erste bei {(alle[je] * 1000).round()}\n"
          f"  Netz: {len(tri)} Schalendreiecke, längste Kante {ka.max():.0f} mm, Knoten {mo.n}, gekoppelt {naht}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "kontrolle":
        kontrolle()
    else:
        ohne = [v for w in a if w.startswith("ohne=") for v in w[5:].split(",")]
        e = [float(w[2:]) * 1e9 for w in a if w.startswith("e=")]
        d = [float(w) for w in a[1:] if w.replace(".", "").isdigit()]
        NETZ = next((float(w[5:]) for w in a if w.startswith("netz=")), NETZ)
        for v in d or [5.0]:
            box(a[0], v, ohne, e[0] if e else E_GFK, "korb=weich" not in a, [float(w[6:]) for w in a if w.startswith("rippe=")])
