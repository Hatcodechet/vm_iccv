"""Drop the loose small objects of an exported scene under gravity and keep those that stay put.

Run with Isaac Sim's Python (it only needs pxr and the standard library besides Kit):
    env -u PYTHONPATH ~/isaacsim6/python.sh settle.py <run_dir> [--seconds 3]

Reads <run_dir>/scene.usda and logs/export_info.json, written by the export step, which also set up
the physics (static structure and furniture, loose objects dynamic). Writes:
    physics.usda               overrides: settled poses, removed objects deactivated
    scene_settled.usda         physics.usda over scene.usda
    logs/settle_report.json    per object: moved, tilt, kept or removed

An object is removed when it slid farther than --max_move_m or fell more than --max_drop_m (it lost
its support); one that only tipped over is kept as it came to rest.
"""

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--max_move_m", type=float, default=0.15, help="sliding farther than this and the object is removed")
ap.add_argument("--max_drop_m", type=float, default=0.05, help="falling farther than this means it lost its support")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from omni.physx import get_physx_interface  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402


def world_matrix(stage, path) -> Gf.Matrix4d:
    return UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())


def rigid(m: Gf.Matrix4d) -> Gf.Matrix4d:
    """Rotation and translation of `m`, scale dropped: PhysX poses carry no scale, and a body nested
    under a scaled transform (sv_assets bodies sit under a 0.01 or 0.001 scale) must not pass its
    scale into the motion."""
    t = Gf.Transform(m)
    return Gf.Matrix4d().SetRotate(t.GetRotation()) * Gf.Matrix4d().SetTranslate(t.GetTranslation())


def copy_stage_units(src, dst) -> None:
    """Up axis and metres per unit are read from a stage's root layer only, never from its sublayers:
    without them a layer over scene.usda opens as Y up, turned 90 degrees about X."""
    UsdGeom.SetStageUpAxis(dst, UsdGeom.GetStageUpAxis(src))
    UsdGeom.SetStageMetersPerUnit(dst, UsdGeom.GetStageMetersPerUnit(src))


def body_pose(path: str):
    """(position, quaternion w,x,y,z) from PhysX, or None if the body is not simulated."""
    t = get_physx_interface().get_rigidbody_transformation(path)
    if not t or not t.get("ret_val"):
        return None
    p, q = t["position"], t["rotation"]  # rotation is (x, y, z, w)
    return Gf.Vec3d(p[0], p[1], p[2]), Gf.Quatd(q[3], q[0], q[1], q[2])


def tilt_deg(m: Gf.Matrix4d) -> float:
    up = m.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
    return math.degrees(math.acos(max(-1.0, min(1.0, up[2]))))


def main() -> int:
    out = Path(args.run_dir).resolve()
    info = json.loads((out / "logs" / "export_info.json").read_text())
    ctx = omni.usd.get_context()
    ctx.open_stage(str(out / "scene.usda"))
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    stage = ctx.get_stage()

    dynamic = [p for p in info["placements"] if p["dynamic"] and p["bodies"]]
    before = {p["id"]: rigid(world_matrix(stage, p["bodies"][0])) for p in dynamic}
    print(f"[settle] {len(dynamic)} dynamic objects", flush=True)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    steps = int(args.seconds * 60)
    for _ in range(steps):
        app.update()

    results, edits = [], []
    for p in dynamic:
        pose = body_pose(p["bodies"][0])
        b = before[p["id"]]
        if pose is None:
            results.append({"id": p["id"], "category": p["category"], "status": "not_simulated"})
            continue
        pos, rot = pose
        after = Gf.Matrix4d().SetRotate(rot) * Gf.Matrix4d().SetTranslate(pos)  # row vectors: rotate then move
        start = b.ExtractTranslation()
        moved = Gf.Vec3d(pos[0] - start[0], pos[1] - start[1], 0).GetLength()
        drop = start[2] - pos[2]
        tilt = tilt_deg(b.GetInverse() * after)  # relative to the start: some bodies are authored upside down
        # Tipped over but still on its support (a pillow lying down) is kept in its settled pose.
        keep = moved <= args.max_move_m and drop <= args.max_drop_m
        results.append({"id": p["id"], "category": p["category"], "moved_m": round(moved, 3),
                        "drop_m": round(drop, 3), "tilt_deg": round(tilt, 1),
                        "status": "kept" if keep else "removed"})
        edits.append((p, keep, b.GetInverse() * after))  # body motion in world space
    timeline.stop()

    layer = Sdf.Layer.CreateNew(str(out / "physics.usda"))
    edit_stage = Usd.Stage.Open(str(out / "scene.usda"))  # unsimulated poses
    stronger = Usd.Stage.Open(layer)
    for p, keep, delta in edits:
        prim = stronger.OverridePrim(p["path"])
        if not keep:
            prim.SetActive(False)
            continue
        outer = UsdGeom.Xformable(edit_stage.GetPrimAtPath(p["path"])).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        new = outer * delta
        xf = UsdGeom.Xformable(prim)
        op = xf.AddTransformOp(opSuffix="settled")
        op.Set(new)
        xf.SetXformOpOrder([op])
    copy_stage_units(edit_stage, stronger)
    layer.Save()
    final = Sdf.Layer.CreateNew(str(out / "scene_settled.usda"))
    final.subLayerPaths = ["physics.usda", "scene.usda"]
    final.defaultPrim = "World"
    copy_stage_units(edit_stage, Usd.Stage.Open(final))
    final.Save()
    report = {"seconds": args.seconds, "dynamic": len(dynamic),
              "kept": sum(r["status"] == "kept" for r in results),
              "removed": [r for r in results if r["status"] == "removed"],
              "not_simulated": [r["id"] for r in results if r["status"] == "not_simulated"],
              "objects": results}
    (out / "logs" / "settle_report.json").write_text(json.dumps(report, indent=2))
    print(f"[settle] kept {report['kept']}, removed {len(report['removed'])}, "
          f"not simulated {len(report['not_simulated'])} -> {out / 'scene_settled.usda'}", flush=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception:
        traceback.print_exc()  # Kit's fast shutdown would otherwise swallow it
    finally:
        app.close()
    sys.exit(code)
