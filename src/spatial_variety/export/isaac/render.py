"""Render an exported scene: one view from above and one inside view per space.

Run with Isaac Sim's Python:
    env -u PYTHONPATH ~/isaacsim6/python.sh render.py <run_dir>

Uses scene_settled.usda when it exists, else scene.usda. For the run only (session layer) it hides
ceilings (and ceiling lamps in the view from above) and adds a dome and a distant light, since empty
scenes keep no lights of their own.
Writes <run_dir>/renders/{top.png, <space>.png, montage.png}.
"""

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run_dir")
ap.add_argument("--width", type=int, default=960)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--rt_subframes", type=int, default=16)
ap.add_argument("--warmup", type=int, default=40)
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "width": args.width, "height": args.height})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("omni.replicator.core")
app.update()

import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdLux  # noqa: E402


def look_at(eye, target) -> Gf.Matrix4d:
    """Camera-to-world for a USD camera (looks along -Z, +Y up) at `eye` looking at `target`."""
    eye, target = Gf.Vec3d(*eye), Gf.Vec3d(*target)
    fwd = (target - eye).GetNormalized()
    up = Gf.Vec3d(0, 0, 1) if abs(fwd[2]) < 0.99 else Gf.Vec3d(0, 1, 0)
    right = Gf.Cross(fwd, up).GetNormalized()
    cam_up = Gf.Cross(right, fwd)
    back = -fwd
    return Gf.Matrix4d(right[0], right[1], right[2], 0, cam_up[0], cam_up[1], cam_up[2], 0,
                       back[0], back[1], back[2], 0, eye[0], eye[1], eye[2], 1)


def prepare(stage, info):
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(info["structure_prim"])):
            if "ceiling" in prim.GetName().lower():
                UsdGeom.Imageable(prim).MakeInvisible()
        UsdLux.DomeLight.Define(stage, "/RenderLights/Dome").CreateIntensityAttr(800)
        sun = UsdLux.DistantLight.Define(stage, "/RenderLights/Sun")
        sun.CreateIntensityAttr(2500)
        sun.CreateAngleAttr(2.0)
        UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-40, 0, 30))


def views(info):
    floor = info["floor_z"]
    lo = np.min([s["bbox_min"] for s in info["spaces"]], axis=0)
    hi = np.max([s["bbox_max"] for s in info["spaces"]], axis=0)
    centre = (lo + hi) / 2
    tan_h = math.tan(math.radians(30))  # 60 degree horizontal field of view
    tan_v = tan_h * args.height / args.width
    span_x, span_y = (hi - lo) * 1.08
    height = max(span_x / (2 * tan_h), span_y / (2 * tan_v))
    out = [("top", (centre[0], centre[1] - 0.01, floor + height), (centre[0], centre[1], floor))]
    ceiling = info.get("ceiling_height_m") or 2.6
    for s in info["spaces"]:
        (x0, y0), (x1, y1) = s["bbox_min"], s["bbox_max"]
        mine = [p for p in info["placements"] if p.get("space") == s["id"] and not p.get("parent")]
        # Look at the furniture if there is any, else at the room's centre, from the farthest corner.
        tx, ty = np.mean([p["centre"] for p in mine], axis=0) if mine else s["centroid"]
        corners = [(x0, y0), (x0, y1), (x1, y0), (x1, y1)]
        fx, fy = max(corners, key=lambda c: math.hypot(c[0] - tx, c[1] - ty))
        ex, ey = fx + 0.12 * (tx - fx), fy + 0.12 * (ty - fy)  # step in from the corner
        eye = (ex, ey, floor + min(ceiling - 0.3, 2.3))
        out.append((s["id"], eye, (tx, ty, floor + 0.5)))
    return out


def main() -> int:
    out = Path(args.run_dir).resolve()
    info = json.loads((out / "logs" / "export_info.json").read_text())
    usd = out / "scene_settled.usda" if (out / "scene_settled.usda").exists() else out / "scene.usda"
    ctx = omni.usd.get_context()
    ctx.open_stage(str(usd))
    while ctx.get_stage_loading_status()[2] > 0:
        app.update()
    stage = ctx.get_stage()
    prepare(stage, info)

    cam = UsdGeom.Camera.Define(stage, "/RenderCamera")
    aperture = 20.955
    cam.CreateHorizontalApertureAttr(aperture)
    cam.CreateVerticalApertureAttr(aperture * args.height / args.width)
    cam.CreateFocalLengthAttr(aperture / (2 * math.tan(math.radians(30))))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
    xform = UsdGeom.Xformable(cam).AddTransformOp()
    vs = views(info)
    xform.Set(look_at(vs[0][1], vs[0][2]))
    product = rep.create.render_product(str(cam.GetPath()), (args.width, args.height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach([product])
    for _ in range(args.warmup):
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0)

    rdir = out / "renders"
    rdir.mkdir(exist_ok=True)
    images = []
    hung = [UsdGeom.Imageable(stage.GetPrimAtPath(p["path"])) for p in info["placements"] if p.get("mount") == "ceiling"]
    for name, eye, target in vs:
        with Usd.EditContext(stage, stage.GetSessionLayer()):  # ceiling lamps would hide the rooms seen from above
            for im in hung:
                if name == "top":
                    im.MakeInvisible()
                else:
                    im.MakeVisible()
        xform.Set(look_at(eye, target))
        rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0.0)
        img = Image.fromarray(np.array(rgb.get_data())[..., :3].astype(np.uint8))
        img.save(rdir / f"{name}.png")
        images.append(img.resize((args.width // 2, args.height // 2)))
        print(f"[render] {name}", flush=True)
    rgb.detach([product])
    product.destroy()
    cols = 3
    rows = math.ceil(len(images) / cols)
    sheet = Image.new("RGB", (cols * images[0].width, rows * images[0].height), "white")
    for i, im in enumerate(images):
        sheet.paste(im, ((i % cols) * im.width, (i // cols) * im.height))
    sheet.save(rdir / "montage.png")
    print(f"[render] {len(images)} views from {usd.name} -> {rdir}", flush=True)
    return 0


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except Exception:
        traceback.print_exc()
    finally:
        app.close()
    sys.exit(code)
