"""Rendert Ansichten des Modells als PNG. Aufruf: poetry run python bilder.py"""

import vtk

from modell import OUT, main

HOLZ, PLEX, DUNKEL, STAHL, TEPPICH = (
    (0.80, 0.63, 0.43), (0.93, 0.84, 0.62), (0.15, 0.15, 0.17), (0.60, 0.66, 0.74), (0.3, 0.33, 0.4),
)


def aktor(form, farbe, alpha=1.0, schnitt=None):
    pts, tris = form.tessellate(0.5, 0.2)
    vp, vc = vtk.vtkPoints(), vtk.vtkCellArray()
    for p in pts:
        vp.InsertNextPoint(p.X, p.Y, p.Z)
    for t in tris:
        vc.InsertNextCell(3)
        for i in t:
            vc.InsertCellPoint(i)
    pd = vtk.vtkPolyData()
    pd.SetPoints(vp)
    pd.SetPolys(vc)
    kanten = vtk.vtkFeatureEdges()
    kanten.FeatureEdgesOn()
    kanten.SetFeatureAngle(30)
    kanten.ColoringOff()
    sauber = vtk.vtkCleanPolyData()
    sauber.SetInputData(pd)
    kanten.SetInputConnection(sauber.GetOutputPort())
    res = []
    for quelle, f, a in ((sauber, farbe, alpha), (kanten, (0.1, 0.1, 0.1), min(1, alpha + 0.2))):
        port = quelle.GetOutputPort()
        if schnitt:
            ebene = vtk.vtkPlane()
            ebene.SetOrigin(*schnitt[0])
            ebene.SetNormal(*schnitt[1])
            c = vtk.vtkClipPolyData()
            c.SetInputConnection(port)
            c.SetClipFunction(ebene)
            port = c.GetOutputPort()
        m = vtk.vtkPolyDataMapper()
        m.SetInputConnection(port)
        m.ScalarVisibilityOff()
        act = vtk.vtkActor()
        act.SetMapper(m)
        act.GetProperty().SetColor(*f)
        act.GetProperty().SetOpacity(a)
        act.GetProperty().SetAmbient(0.25)
        res.append(act)
    return res


def bild(name, gruppen, kamera, ziel, oben=(0, 0, 1), schnitt=None, zoom=1.0):
    ren = vtk.vtkRenderer()
    ren.SetBackground(1, 1, 1)
    ren.SetUseDepthPeeling(1)
    for formen, farbe, alpha in gruppen:
        for f in formen:
            for a in aktor(f, farbe, alpha, schnitt):
                ren.AddActor(a)
    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetSize(1600, 1100)
    win.SetMultiSamples(0)
    win.SetAlphaBitPlanes(1)
    win.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*kamera)
    cam.SetFocalPoint(*ziel)
    cam.SetViewUp(*oben)
    ren.ResetCamera()
    cam.Zoom(zoom)
    ren.ResetCameraClippingRange()
    win.Render()
    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(win)
    w = vtk.vtkPNGWriter()
    w.SetFileName(str(OUT / name))
    w.SetInputConnection(w2i.GetOutputPort())
    w.Write()


if __name__ == "__main__":
    t = main()
    holz, ch, um = (list(t[k].values()) for k in ("holz", "chassis", "umgebung"))
    ohne = [v for k, v in t["holz"].items() if k != "Schallwand"]
    ziel = (0, 200, -100)
    bild("1_box.png", [(holz, HOLZ, 1), (ch, DUNKEL, 1)], (700, -900, 700), ziel, zoom=1.3)
    bild("2_box_offen.png", [(ohne, HOLZ, 1)], (500, -800, 1000), ziel, zoom=1.15)
    bild("3_in_mulde.png", [(holz, HOLZ, 1), (ch, DUNKEL, 1), (um, PLEX, 1), ([t["blech"]], STAHL, 0.35), (list(t["technik"].values()), DUNKEL, 1)],
         (600, -1000, 1100), ziel, zoom=1.3)
    bild("4_schnitt.png", [(holz, HOLZ, 1), (ch, DUNKEL, 1), (um, PLEX, 1), ([t["blech"]], STAHL, 1),
         ([t["ladeboden"]], TEPPICH, 1)], (0, -2000, -100), (0, 0, -100),
         schnitt=((0, 193, 0), (0, 1, 0)), zoom=1.4)
    bild("6_mulde_leer.png", [([t["blech"]], STAHL, 1), (list(t["technik"].values()), DUNKEL, 1)],
         (0, -700, 1300), ziel, zoom=1.3)
    bild("5_kofferraum.png", [(holz, HOLZ, 1), (ch, DUNKEL, 1), (um, PLEX, 1), ([t["blech"]], STAHL, 0.5), (list(t["technik"].values()), DUNKEL, 1),
         ([t["ladeboden"]], TEPPICH, 0.25), (list(t["raum"].values()), TEPPICH, 0.2)],
         (700, -1700, 1300), (0, 400, 100), zoom=1.2)
