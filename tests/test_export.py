"""USD writing (no Isaac): placements land where the layout says, physics is set, paths are relative."""

import os

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from spatial_variety.core.models import Layout, Normalize, ObjectRecord, Placement, Zone
from spatial_variety.export.writer import write_scene
from tests.test_layout import load_flat
from tests.usd_fixtures import add_box, new_stage


def make_asset(path, with_world_part=False, joints=False):
    """0.4 x 0.4 x 0.4 m box with one rigid body; optionally a lid authored in world space."""
    stage = new_stage(path)
    body = UsdGeom.Xform.Define(stage, "/Model/Body").GetPrim()
    add_box(stage, "/Model/Body/Shell", (-0.2, -0.2, 0), (0.2, 0.2, 0.4))
    UsdPhysics.RigidBodyAPI.Apply(body)
    UsdPhysics.CollisionAPI.Apply(body)  # as in sv_assets: one convex-hull collider on the body
    UsdPhysics.MeshCollisionAPI.Apply(body).CreateApproximationAttr("convexHull")
    if with_world_part:
        lid = add_box(stage, "/Model/Body/Lid", (-0.2, -0.2, 0.4), (0.2, 0.2, 0.45))
        x = UsdGeom.Xformable(lid)
        x.SetResetXformStack(True)
        x.AddTransformOp(opSuffix="simulationWorld").Set(Gf.Matrix4d(1))
        UsdPhysics.RigidBodyAPI.Apply(lid.GetPrim())
    if joints:
        UsdPhysics.RevoluteJoint.Define(stage, "/Model/Joints/hinge")
    stage.GetRootLayer().Save()
    return str(path)


def record(oid, usd):
    return ObjectRecord(id=oid, source="t", package=oid, usd=usd, normalize=Normalize(up_axis="Z", meters_per_unit=1.0),
                        bbox_min=(-0.2, -0.2, 0), bbox_max=(0.2, 0.2, 0.45), size_m=(0.4, 0.4, 0.45))


def placement(pid, oid, pos, yaw, parent=None):
    x, y, z = pos
    return Placement(id=pid, object_id=oid, category="box", zone="z", mount="floor", position=pos, yaw_deg=yaw,
                     z_base=z, rect_min=(x - 0.2, y - 0.2), rect_max=(x + 0.2, y + 0.2), height_m=0.45, parent=parent)


def test_written_scene_matches_the_layout(tmp_path):
    summary, _ = load_flat()
    structure = new_stage(tmp_path / "flat.usda")  # stands in for the empty scene
    add_box(structure, "/Model/walls", (0, 0, 0), (8, 0.1, 2.6))
    structure.GetRootLayer().Save()
    objects = {"t/cab": record("t/cab", make_asset(tmp_path / "cab.usda", with_world_part=True, joints=True)),
               "t/cup": record("t/cup", make_asset(tmp_path / "cup.usda"))}
    layout = Layout(scene="flat", zones=[Zone(id="z", space="S1", function="test")],
                    placements=[placement("p1", "t/cab", (2.0, 3.0, 0.0), 90),
                                placement("p2", "t/cup", (2.0, 3.0, 0.45), 0, parent="p1"),
                                placement("p3", "t/cup", (2.5, 3.0, 0.45), 0, parent="p1")])
    (tmp_path / "run").mkdir()
    info = write_scene(layout, summary, objects, str(tmp_path / "flat.usda"), tmp_path / "run" / "scene.usda")
    stage = Usd.Stage.Open(str(tmp_path / "run" / "scene.usda"))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Layout/cab/asset")).ComputeAlignedRange()
    # The lid was authored in world space at the origin; it must follow the placement to (2, 3).
    assert Gf.IsClose(box.GetMin(), Gf.Vec3d(1.8, 2.8, 0.0), 1e-6)
    assert Gf.IsClose(box.GetMax(), Gf.Vec3d(2.2, 3.2, 0.45), 1e-6)
    body = stage.GetPrimAtPath("/World/Layout/cab/asset/Body")
    assert body.GetAttribute("physics:rigidBodyEnabled").Get() is False  # furniture is static
    assert body.GetAttribute("physics:approximation").Get() == "none"  # exact mesh: shelves stay open
    assert stage.GetPrimAtPath("/World/Layout/cab/asset/Joints/hinge").GetAttribute("physics:jointEnabled").Get() is False
    cup = stage.GetPrimAtPath("/World/Layout/cup/asset/Body")
    assert cup.GetAttribute("physics:rigidBodyEnabled").Get() is not False  # loose item stays dynamic
    assert cup.GetAttribute("physics:approximation").Get() == "convexHull"
    assert [p["dynamic"] for p in info["placements"]] == [False, True, True]
    # Prims are named after the asset; a repeated asset gets a number; the placement id stays in customData.
    assert [p["path"] for p in info["placements"]] == ["/World/Layout/cab", "/World/Layout/cup", "/World/Layout/cup_2"]
    assert stage.GetPrimAtPath("/World/Layout/cup_2").GetCustomDataByKey("placement_id") == "p3"
    walls = stage.GetPrimAtPath("/World/Structure/walls")
    assert walls.HasAPI(UsdPhysics.CollisionAPI) and walls.GetAttribute("physics:approximation").Get() == "none"
    assert info["structure_colliders"] == 1
    # References are relative to the written file, so the run folder and the assets can move together.
    refs = [r.assetPath for r in stage.GetRootLayer().GetPrimAtPath("/World/Structure").referenceList.prependedItems]
    assert refs == ["../flat.usda"]
    asset_ref = stage.GetRootLayer().GetPrimAtPath("/World/Layout/cab/asset").referenceList.prependedItems[0].assetPath
    assert asset_ref == "../cab.usda" and not os.path.isabs(asset_ref)
