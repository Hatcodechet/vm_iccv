"""Build tiny USD stages for tests."""

from pxr import Usd, UsdGeom


def add_box(stage: Usd.Stage, path: str, lo, hi, purpose: str | None = None) -> UsdGeom.Mesh:
    """Closed box mesh with outward faces, in authored units."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    pts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
           (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    if purpose:
        mesh.CreatePurposeAttr(purpose)
    return mesh


def new_stage(path, up="Z", meters_per_unit=1.0) -> Usd.Stage:
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y if up == "Y" else UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, meters_per_unit)
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    return stage


def table_stage(path) -> Usd.Stage:
    """1.0 x 0.6 m table, top surface at 0.75 m, Z up, metres."""
    stage = new_stage(path)
    add_box(stage, "/Model/Top_mesh", (-0.5, -0.3, 0.72), (0.5, 0.3, 0.75))
    for i, (x, y) in enumerate([(-0.45, -0.25), (0.45, -0.25), (0.45, 0.25), (-0.45, 0.25)]):
        add_box(stage, f"/Model/Leg_{i}", (x - 0.02, y - 0.02, 0.0), (x + 0.02, y + 0.02, 0.72))
    stage.GetRootLayer().Save()
    return stage
