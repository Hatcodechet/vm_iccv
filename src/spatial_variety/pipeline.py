"""`sv run`: one prompt -> a furnished, settled scene. Nothing to prepare besides sv_assets.

Steps, all into one run folder <output_dir>/<YYYYmmdd_HHMMSS>_<name>/:
1. Empty scene. The LLM states the room program (rooms, areas, connections, windows), the solver lays
   it out, and the building is built and written as GLB, then USD (structure/). With --scene, a given
   empty USD (and optionally its rooms.json) is used instead.
2. Read the empty scene: spaces, walls, doors, windows, designed areas (structure/scene.json, masks.npz).
3. Furnish: the LLM agent picks objects from sv_assets and the engine places them (layout.json, map.png).
4. Export to USD with physics set, then settle in Isaac Sim (scene.usda, physics.usda, scene_settled.usda).
5. report.md for a person to read; logs/ for the rest.
"""

import dataclasses
import json
import re
import time
from pathlib import Path

from spatial_variety.agent.llm import LLMSettings, OpenAIChat, preflight
from spatial_variety.agent.run import furnish, layout_settings
from spatial_variety.agent.trace import Trace
from spatial_variety.catalog.assets import Assets, assets_from_config
from spatial_variety.core.config import output_dir
from spatial_variety.core.models import Layout
from spatial_variety.export.run import export_run, isaac_python
from spatial_variety.floorplan.build import build_meshes, export_glb, glb_to_usd
from spatial_variety.floorplan.plan import PlanSettings, load_rooms, make_plan
from spatial_variety.layout.rules import load_rules
from spatial_variety.layout.state import LayoutState
from spatial_variety.scene.reader import SceneSettings, read_scene
from spatial_variety.scene.rooms import add_designed_areas
from spatial_variety.usd.stage import open_stage


def slug(text: str, n: int = 30) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n] or "scene"


def make_llm(config: dict, max_tokens: int | None = None) -> OpenAIChat:
    settings = LLMSettings.from_config(config)
    if max_tokens:
        settings = dataclasses.replace(settings, max_tokens=max_tokens)
    return OpenAIChat(settings)


def build_empty_scene(config: dict, prompt: str, struct: Path, llm) -> tuple[Path, Path]:
    """Floor plan from the prompt -> structure/{rooms.json, structure.glb, structure.usda}."""
    llm.trace = Trace(struct.parent / "logs" / "floorplan_trace.jsonl")
    plan = make_plan(llm, prompt, PlanSettings.from_config(config), llm.trace)
    plan["request"] = prompt
    (struct / "rooms.json").write_text(json.dumps(plan, indent=1))
    export_glb(build_meshes(plan), struct / "structure.glb")
    glb_to_usd(struct / "structure.glb", struct / "structure.usda")
    print(f"[floorplan] {len(plan['rooms'])} rooms, {len(plan['doors'])} doors and open walls, "
          f"{len(plan['windows'])} windows", flush=True)
    return struct / "structure.usda", struct / "rooms.json"


def read_empty_scene(config: dict, usd: Path, rooms: Path | None, struct: Path, name: str):
    known = SceneSettings.__dataclass_fields__
    settings = SceneSettings(**{k: v for k, v in config.get("scene", {}).items() if k in known})
    summary, masks = read_scene(open_stage(usd), name, str(usd), settings)
    if rooms:
        add_designed_areas(summary, masks, load_rooms(rooms))
    (struct / "scene.json").write_text(summary.model_dump_json(indent=1))
    masks.save(struct / "masks.npz")
    print(f"[scene] {len(summary.spaces)} spaces, {sum(o.kind == 'door' for o in summary.openings)} doors, "
          f"{sum(o.kind == 'window' for o in summary.openings)} windows", flush=True)
    return summary, masks


def run_all(config: dict, prompt: str, name: str | None = None, scene: str | None = None,
            rooms: str | None = None, settle: bool = True, render: bool = False, llm=None,
            assets: Assets | None = None) -> Path:
    t0 = time.time()
    assets = assets or assets_from_config(config)  # fail in seconds, before any LLM call
    if settle or render:
        isaac_python(config)
    if llm is None:
        preflight(LLMSettings.from_config(config))
    name = name or slug(prompt)
    out = output_dir(config) / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}"
    struct = out / "structure"
    struct.mkdir(parents=True)
    (out / "logs").mkdir()
    print(f"[run] {prompt!r} -> {out}", flush=True)

    if scene:
        usd, rooms_path = Path(scene).resolve(), Path(rooms).resolve() if rooms else None
    else:
        plan_llm = llm or make_llm(config, config.get("floorplan", {}).get("max_tokens", 4096))
        usd, rooms_path = build_empty_scene(config, prompt, struct, plan_llm)
    summary, masks = read_empty_scene(config, usd, rooms_path, struct, name)

    state = LayoutState(summary, masks, assets.catalog, assets.objects, layout_settings(config), load_rules(config))
    agent = furnish(config, state, prompt, out, llm or make_llm(config))
    status = export_run(config, out, assets.objects, settle=settle, render=render)
    report = {"prompt": prompt, "name": name, "seconds": round(time.time() - t0, 1),
              "assets": assets.version, "export": status, "agent": agent}
    (out / "logs" / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(report_md(out, report, state))
    final = out / ("scene_settled.usda" if (out / "scene_settled.usda").exists() else "scene.usda")
    print(f"[run] done in {report['seconds']} s -> {final}", flush=True)
    return out


def report_md(out: Path, report: dict, state: LayoutState) -> str:
    """What a person wants to know about the run, in one page."""
    agent, layout = report["agent"], state.layout()
    lines = [f"# {report['name']}", "", f"Prompt: {report['prompt']}", "",
             f"{len(state.summary.spaces)} spaces, {len(layout.zones)} zones, {len(layout.placements)} objects; "
             f"{report['seconds']} s; assets {report['assets']}.", ""]
    rooms = out / "structure" / "rooms.json"
    if rooms.is_file():
        plan = json.loads(rooms.read_text())
        lines += ["## Floor plan", ""] + [f"- {r['name']}: {r['room_type']}, {r['area_m2']} m²" for r in plan["rooms"]]
        lines.append("")
    lines += ["## Zones and objects", ""]
    for z in layout.zones:
        items = [p for p in layout.placements if p.zone == z.id]
        lines.append(f"- **{z.id}** ({z.function}, {z.space}): " +
                     (", ".join(f"{p.category} `{p.object_id}`" for p in items) or "empty"))
    issues = agent.get("issues", [])
    lines += ["", "## Checks", ""]
    lines += [f"- {i['severity']}: {i['message']}" for i in issues] or ["- no issues"]
    settle = out / "logs" / "settle_report.json"
    if settle.is_file():
        s = json.loads(settle.read_text())
        lines += ["", "## Settle (Isaac Sim)", "",
                  f"{s['kept']} of {s['dynamic']} loose objects stayed put; removed: "
                  + (", ".join(f"{r['id']} ({r['category']})" for r in s["removed"]) or "none")]
    elif "settle" in report["export"]:
        lines += ["", f"Settle: {report['export']['settle']}"]
    lines += ["", "## Files", "",
              "- `scene_settled.usda`: the final scene (open in Isaac Sim); `scene.usda` before settling, "
              "`physics.usda` the settled poses",
              "- `layout.json`, `map.png`: zones and placements, top-down",
              "- `structure/`: the empty scene and its reading; `logs/`: traces and step reports", ""]
    return "\n".join(lines)


def export_existing(config: dict, run_dir: str, settle: bool = True, render: bool = False) -> dict:
    """Export again (after editing layout.json, or to render)."""
    assets = assets_from_config(config)
    Layout.model_validate_json((Path(run_dir) / "layout.json").read_text())
    return export_run(config, run_dir, assets.objects, settle=settle, render=render)
