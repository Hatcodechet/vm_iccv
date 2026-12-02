"""Export a furnished run folder: layout.json -> scene.usda, then settle (and render) in Isaac Sim.

Writing USD needs only usd-core; the Isaac steps run as separate processes with <isaac root>/python.sh.

Reads <run>/layout.json and <run>/structure/scene.json. Writes:
    scene.usda               the empty scene and every asset, referenced by relative paths, physics set
    physics.usda             settled poses of the loose objects, fallen ones deactivated (settle)
    scene_settled.usda       physics.usda over scene.usda: the final scene (settle)
    renders/                 a view from above and one per space (render)
    logs/export_info.json    what the Isaac scripts need
    logs/settle_report.json  per loose object: moved, tilted, kept or removed (settle)
"""

import json
import os
import subprocess
from pathlib import Path

from spatial_variety.core.models import Layout, ObjectRecord, SceneSummary
from spatial_variety.export.writer import write_scene

ISAAC_SCRIPTS = Path(__file__).parent / "isaac"


def isaac_python(config: dict, root: str | None = None) -> Path:
    root = Path(os.path.expanduser(root or config.get("isaac", {}).get("root", "~/isaacsim6")))
    py = root / "python.sh"
    if not py.is_file():
        raise FileNotFoundError(f"no Isaac Sim python at {py}; set isaac.root in the config or pass --isaac <root>")
    return py


def run_isaac(py: Path, script: str, run_dir: Path) -> int:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # ROS's Python 3.10 paths break Kit
    cmd = [str(py), str(ISAAC_SCRIPTS / script), str(run_dir)]
    print(f"[export] {' '.join(cmd)}", flush=True)
    with open(run_dir / "logs" / f"{Path(script).stem}.log", "w") as log:
        return subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)


def export_run(config: dict, run_dir: str | Path, objects: dict[str, ObjectRecord], settle: bool = True,
               render: bool = False, isaac: str | None = None) -> dict:
    run_dir = Path(run_dir).resolve()
    layout = Layout.model_validate_json((run_dir / "layout.json").read_text())
    summary = SceneSummary.model_validate_json((run_dir / "structure" / "scene.json").read_text())
    fixed = frozenset(config.get("isaac", {}).get("fixed_categories") or [])
    info = write_scene(layout, summary, objects, summary.usd, run_dir / "scene.usda", fixed)
    (run_dir / "logs").mkdir(exist_ok=True)
    (run_dir / "logs" / "export_info.json").write_text(json.dumps(info, indent=1))
    dyn = sum(p["dynamic"] for p in info["placements"])
    print(f"[export] {len(info['placements'])} objects ({dyn} loose) -> {info['scene_usd']}", flush=True)
    status = {"scene_usd": info["scene_usd"]}
    if settle or render:
        py = isaac_python(config, isaac)
        for step, wanted in (("settle", settle), ("render", render)):
            if wanted:
                code = run_isaac(py, f"{step}.py", run_dir)
                status[step] = "ok" if code == 0 else f"failed (exit {code}, see logs/{step}.log)"
                print(f"[export] {step}: {status[step]}", flush=True)
    return status
