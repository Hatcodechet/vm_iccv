"""Meshes of an empty building from a resolved plan (rooms.json dict), as GLB and as USD.

Based on text2mesh/main.py: walls are the room outlines grown by half the wall thickness, openings
are cut through them, and wall pieces are put back below windows and above doors. Added here so
the scene reading (scene/reader.py) finds what it looks for:
- a ceiling (prims named "ceiling" are hidden in renders),
- door frames (the two jambs) under a prim named door_<k>, since doors are found by prim name and an
  open doorway would otherwise merge the rooms on both sides,
- a thin glass pane under window_<k>.
An `open` connection is a wall left out, so its two rooms become one space with two designed areas.
"""

from pathlib import Path

import numpy as np
import trimesh
from shapely import union_all
from shapely.geometry import LineString, Polygon

from spatial_variety.floorplan.plan import JAMB  # jamb width along the wall, inside the doorway hole

FLOOR_T = 0.05
COLORS = {"floor": (0.62, 0.55, 0.47), "walls": (0.9, 0.9, 0.88), "ceiling": (0.95, 0.95, 0.95),
          "door": (0.45, 0.32, 0.22), "window": (0.7, 0.85, 0.95)}
GLTF_FROM_Z_UP = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])  # main.py's export


def _parts(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _parts(g)]


def _extrude(geom, z0: float, z1: float) -> list[trimesh.Trimesh]:
    out = []
    for poly in _parts(geom):
        if poly.area > 1e-6 and z1 - z0 > 1e-6:
            m = trimesh.creation.extrude_polygon(poly, height=z1 - z0)
            m.apply_translation([0, 0, z0])
            out.append(m)
    return out


def _strip(a, b, half: float):
    return LineString([a, b]).buffer(half, cap_style="flat", join_style="mitre")


def _opening_ends(item: dict) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(item["wall"][0], float), np.asarray(item["wall"][1], float)
    u = (b - a) / np.linalg.norm(b - a)
    c = a + u * item["position"]
    return c - u * item["width"] / 2, c + u * item["width"] / 2


def build_meshes(plan: dict) -> dict[str, trimesh.Trimesh]:
    """Named meshes, Z up, metres: floor, walls, ceiling, door_<k>, window_<k>."""
    h, t = float(plan["wall_height"]), float(plan["wall_thickness"])
    rooms = [Polygon(r["polygon"]) for r in plan["rooms"]]
    footprint = union_all(rooms)
    outer = footprint.buffer(t / 2, join_style="mitre")
    wall_area = union_all([r.boundary for r in rooms]).buffer(t / 2, cap_style="flat", join_style="mitre")

    cuts, refill, out = [], [], {}
    for d in plan["doors"]:
        a, b = _opening_ends(d)
        hole = _strip(a, b, t / 2 + 1e-4)
        cuts.append(hole)
        refill += _extrude(hole, d["height"], h)
        if d["kind"] == "door":
            u = (b - a) / np.linalg.norm(b - a)
            jambs = union_all([_strip(a, a + u * JAMB, t / 2 + 0.01), _strip(b - u * JAMB, b, t / 2 + 0.01)])
            out[d["name"]] = trimesh.util.concatenate(_extrude(jambs, 0.0, d["height"]))
    for w in plan["windows"]:
        a, b = _opening_ends(w)
        hole = _strip(a, b, t / 2 + 1e-4)
        cuts.append(hole)
        lo, hi = w["sill_height"], w["sill_height"] + w["height"]
        refill += _extrude(hole, 0.0, lo) + _extrude(hole, hi, h)
        out[w["name"]] = trimesh.util.concatenate(_extrude(_strip(a, b, 0.01), lo, hi))
    walls = wall_area.difference(union_all(cuts)) if cuts else wall_area
    out = {"floor": trimesh.util.concatenate(_extrude(outer, -FLOOR_T, 0.0)),
           "walls": trimesh.util.concatenate(_extrude(walls, 0.0, h) + refill),
           "ceiling": trimesh.util.concatenate(_extrude(outer, h, h + FLOOR_T)), **out}
    return out


def export_glb(meshes: dict[str, trimesh.Trimesh], path: Path) -> None:
    """glTF is Y up: the meshes are turned as in main.py."""
    scene = trimesh.Scene()
    for name, mesh in meshes.items():
        m = mesh.copy()
        m.apply_transform(GLTF_FROM_Z_UP)
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=[*(int(c * 255) for c in _color(name)), 255])
        scene.add_geometry(m, node_name=name, geom_name=name)
    scene.export(str(path), file_type="glb")


def _color(name: str):
    return COLORS.get(name.split("_")[0], COLORS["walls"])


def glb_to_usd(glb: Path, usd: Path) -> list[str]:
    """Write a GLB's meshes as a Z-up, metre USD with default prim /Root. Doors and windows (nodes
    named door_* / window_*) go under /Root/Openings, the rest under /Root/Meshes. Returns prim paths."""
    from pxr import Gf, Usd, UsdGeom, Vt

    scene = trimesh.load(str(glb), force="scene")
    back = np.linalg.inv(GLTF_FROM_Z_UP)
    stage = Usd.Stage.CreateNew(str(usd))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/Root/Meshes")
    UsdGeom.Scope.Define(stage, "/Root/Openings")
    paths = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        mesh = scene.geometry[geom_name]
        pts = trimesh.transform_points(mesh.vertices, back @ transform)
        name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(node))
        group = "Openings" if name.startswith(("door", "window")) else "Meshes"
        prim = UsdGeom.Mesh.Define(stage, f"/Root/{group}/{name}")
        prim.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        prim.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
        prim.CreateFaceVertexIndicesAttr(Vt.IntArray(mesh.faces.astype(np.int32).ravel().tolist()))
        prim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        prim.CreateDoubleSidedAttr(True)
        prim.CreateDisplayColorAttr([Gf.Vec3f(*_color(name))])
        if name.startswith("window"):
            prim.CreateDisplayOpacityAttr([0.3])
        paths.append(str(prim.GetPath()))
    stage.GetRootLayer().Save()
    return paths
