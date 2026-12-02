"""Write a layout as a USD stage that references the empty scene and every placed asset.

Layout of the written stage (Z up, metres):
    /World/Structure                 reference to the empty scene
    /World/Layout/<asset name>       Xform: translate + rotateZ from the placement; named after the
                                     asset, _2, _3 ... for repeats
        asset                        reference to the asset, scaled and turned into metres, Z up
    /World/PhysicsScene

Nothing is copied: assets and the structure are referenced by paths relative to the written file, so
the scene keeps working when its run folder and sv_assets move together.

Physics, all written into this stage (the asset files stay untouched):
- the structure is static and solid: a triangle-mesh collider on every mesh, its rigid bodies and
  articulations switched off;
- furniture and wall items are static: their rigid bodies, articulations and joints switched off,
  their colliders turned from the asset's convex hull into the exact triangle mesh, so a shelf or a
  cabinet keeps its open space for the things put in it;
- small loose things standing on another object stay dynamic with their convex-hull collider, so the
  settle step can drop them under gravity.
"""

import os
from functools import lru_cache
from pathlib import Path

from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics

from spatial_variety.core.models import Layout, ObjectRecord, Placement, SceneSummary
from spatial_variety.usd.stage import open_stage


@lru_cache(maxsize=None)
def world_space_parts(usd: str) -> tuple[tuple[str, tuple[float, ...]], ...]:
    """Prims that reset the transform stack (some assets author moving parts in world space), with the
    local matrix that keeps them where they are relative to their parent when the asset sits at the origin.

    Without this, such parts ignore the placement and stay at the scene origin.
    """
    stage = open_stage(usd)
    root = stage.GetDefaultPrim()
    base = root.GetPath() if root else Sdf.Path("/")
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Xformable) or not UsdGeom.Xformable(prim).GetResetXformStack():
            continue
        t = Usd.TimeCode.Default()
        world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(t)
        parent = prim.GetParent()
        parent_world = UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(t) \
            if parent and parent.IsA(UsdGeom.Xformable) else Gf.Matrix4d(1)
        local = world * parent_world.GetInverse()
        out.append((str(prim.GetPath().MakeRelativePath(base)), tuple(v for row in local for v in row)))
    return tuple(out)


@lru_cache(maxsize=None)
def asset_joints(usd: str) -> tuple[str, ...]:
    """Enabled joint prim paths relative to the default prim."""
    stage = open_stage(usd)
    root = stage.GetDefaultPrim()
    base = root.GetPath() if root else Sdf.Path("/")
    return tuple(str(p.GetPath().MakeRelativePath(base)) for p in stage.Traverse()
                 if p.IsA(UsdPhysics.Joint) and p.GetAttribute("physics:jointEnabled").Get() is not False)


@lru_cache(maxsize=None)
def asset_physics(usd: str) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    """(rigid body paths, articulation root paths) relative to the default prim, and joint count.

    Bodies and joints the asset itself switched off (some assets keep only one body) are
    not counted."""
    stage = open_stage(usd)
    root = stage.GetDefaultPrim()
    base = root.GetPath() if root else Sdf.Path("/")
    bodies, arts = [], []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetAttribute("physics:rigidBodyEnabled").Get() is not False:
            bodies.append(str(prim.GetPath().MakeRelativePath(base)))
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            arts.append(str(prim.GetPath().MakeRelativePath(base)))
    return tuple(bodies), tuple(arts), len(asset_joints(usd))


def is_dynamic(p: Placement, obj: ObjectRecord, fixed: frozenset[str] = frozenset()) -> bool:
    """Only loose small things are simulated: on another object, not wall-mounted, not of a category
    installed in place (`fixed`: a gas stove, a TV on its stand), no joints, with a rigid body."""
    bodies, _, joints = asset_physics(obj.usd)
    return (p.parent is not None and p.mount != "wall" and p.category not in fixed
            and joints == 0 and len(bodies) == 1)


@lru_cache(maxsize=None)
def asset_colliders(usd: str) -> tuple[str, ...]:
    """Collider prim paths relative to the default prim."""
    stage = open_stage(usd)
    root = stage.GetDefaultPrim()
    base = root.GetPath() if root else Sdf.Path("/")
    return tuple(str(p.GetPath().MakeRelativePath(base)) for p in stage.Traverse()
                 if p.HasAPI(UsdPhysics.CollisionAPI))


def prim_names(placements: list[Placement]) -> dict[str, str]:
    """Placement id -> prim name: the asset name (object id after any source prefix), unique in the layout."""
    out, used = {}, set()
    for p in placements:
        base = Tf.MakeValidIdentifier(p.object_id.split("/")[-1])
        name, k = base, 1
        while name in used:
            k += 1
            name = f"{base}_{k}"
        used.add(name)
        out[p.id] = name
    return out


def _rel(path: str, start: Path) -> str:
    return os.path.relpath(path, start).replace(os.sep, "/")


def _child(base: Sdf.Path, rel: str) -> Sdf.Path:
    return base if rel == "." else base.AppendPath(rel)


def _add_placement(stage: Usd.Stage, p: Placement, obj: ObjectRecord, dynamic: bool, path: str,
                   folder: Path) -> None:
    outer = UsdGeom.Xform.Define(stage, path)
    outer.AddTranslateOp().Set(Gf.Vec3d(*p.position))
    outer.AddRotateZOp().Set(float(p.yaw_deg))
    prim = outer.GetPrim()
    prim.SetCustomDataByKey("placement_id", p.id)
    prim.SetCustomDataByKey("object_id", p.object_id)
    prim.SetCustomDataByKey("category", p.category)
    prim.SetCustomDataByKey("zone", p.zone)
    prim.SetCustomDataByKey("dynamic", dynamic)
    if p.parent:
        prim.SetCustomDataByKey("parent", p.parent)  # a placement id

    inner = UsdGeom.Xform.Define(stage, f"{path}/asset")
    if obj.normalize.meters_per_unit != 1.0:
        s = obj.normalize.meters_per_unit
        inner.AddScaleOp().Set(Gf.Vec3f(s, s, s))
    if obj.normalize.up_axis == "Y":
        inner.AddRotateXOp().Set(90.0)
    inner.GetPrim().GetReferences().AddReference(_rel(obj.usd, folder))

    for rel, values in world_space_parts(obj.usd):
        part = UsdGeom.Xformable(stage.OverridePrim(inner.GetPath().AppendPath(rel)))
        op = part.AddTransformOp(opSuffix="local")
        op.Set(Gf.Matrix4d(*values))
        part.SetXformOpOrder([op])  # drops !resetXformStack!, so the part follows the placement

    base = inner.GetPath()
    bodies, arts, _ = asset_physics(obj.usd)
    if dynamic:  # sv_assets bodies come kinematic, which PhysX never moves: let gravity act
        for rel in bodies:
            body = stage.OverridePrim(_child(base, rel))
            body.CreateAttribute("physics:kinematicEnabled", Sdf.ValueTypeNames.Bool).Set(False)
            # A box-fitted object starts a few mm into its support's mesh; push it out slowly, not
            # with a kick that throws it off the furniture.
            body.AddAppliedSchema("PhysxRigidBodyAPI")
            body.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(0.2)
        return
    for rel in arts:
        stage.OverridePrim(_child(base, rel)).CreateAttribute(
            "physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    for rel in bodies:
        stage.OverridePrim(_child(base, rel)).CreateAttribute(
            "physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    for rel in asset_joints(obj.usd):  # joints between now-static bodies would only raise errors
        stage.OverridePrim(_child(base, rel)).CreateAttribute(
            "physics:jointEnabled", Sdf.ValueTypeNames.Bool).Set(False)
    for rel in asset_colliders(obj.usd):
        stage.OverridePrim(_child(base, rel)).CreateAttribute(
            "physics:approximation", Sdf.ValueTypeNames.Token).Set("none")


def make_structure_static(stage: Usd.Stage, root: str) -> int:
    """Static triangle-mesh colliders on every structure mesh; its bodies and articulations off."""
    n = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        over = None
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            over = stage.OverridePrim(prim.GetPath())
            over.CreateAttribute("physics:rigidBodyEnabled", Sdf.ValueTypeNames.Bool).Set(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            over = over or stage.OverridePrim(prim.GetPath())
            over.CreateAttribute("physxArticulation:articulationEnabled", Sdf.ValueTypeNames.Bool).Set(False)
        if prim.IsA(UsdGeom.Mesh):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
            n += 1
    return n


def write_scene(layout: Layout, summary: SceneSummary, objects: dict[str, ObjectRecord],
                structure_usd: str, out_path: Path, fixed: frozenset[str] = frozenset()) -> dict:
    """Write the stage and return what the Isaac steps need to know."""
    out_path = Path(out_path)
    folder = out_path.parent.resolve()
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    struct = stage.DefinePrim("/World/Structure")
    struct.GetReferences().AddReference(_rel(structure_usd, folder))
    colliders = make_structure_static(stage, "/World/Structure")
    UsdGeom.Scope.Define(stage, "/World/Layout")
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)

    placements = []
    zone_space = {z.id: z.space for z in layout.zones}
    names = prim_names(layout.placements)
    for p in layout.placements:
        obj = objects[p.object_id]
        dynamic = is_dynamic(p, obj, fixed)
        path = f"/World/Layout/{names[p.id]}"
        _add_placement(stage, p, obj, dynamic, path, folder)
        centre = ((p.rect_min[0] + p.rect_max[0]) / 2, (p.rect_min[1] + p.rect_max[1]) / 2)
        placements.append({"id": p.id, "path": path, "object_id": p.object_id, "category": p.category, "mount": p.mount,
                           "dynamic": dynamic, "parent": p.parent, "space": zone_space.get(p.zone),
                           "centre": centre, "top": p.z_base + p.height_m,
                           "bodies": [f"{path}/asset" + ("" if b == "." else "/" + b)
                                      for b in asset_physics(obj.usd)[0]]})
    stage.GetRootLayer().Save()
    return {
        "scene_usd": str(out_path),
        "structure_usd": structure_usd,
        "structure_prim": "/World/Structure",
        "structure_colliders": colliders,
        "floor_z": summary.floor_z,
        "ceiling_height_m": summary.ceiling_height_m,
        "spaces": [{"id": s.id, "bbox_min": s.bbox_min, "bbox_max": s.bbox_max, "centroid": s.centroid}
                   for s in summary.spaces],
        "placements": placements,
    }
