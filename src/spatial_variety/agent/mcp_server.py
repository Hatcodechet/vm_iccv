"""MCP server over the same Toolbox the Qwen loop uses (`sv mcp`, stdio).

Any MCP client (Claude Code, another agent) can furnish a scene with exactly the tools and rules
Qwen has. There are no enums here; the Toolbox checks every argument and answers with an error.
"""

import json
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from spatial_variety.agent.tools import Toolbox
from spatial_variety.catalog.assets import assets_from_config
from spatial_variety.core.config import load_config
from spatial_variety.core.domains import load_domains
from spatial_variety.core.image import write_png
from spatial_variety.layout.checks import check_layout as run_checks
from spatial_variety.layout.render import layout_map
from spatial_variety.layout.state import LayoutState

server = MCPServer("spatial-variety", instructions=(
    "Furnish an empty scene. Call open_scene first, then get_scene, list_categories, define_zone, "
    "find_objects, place_on_floor / place_on_wall / place_curtain / place_on_object, check_layout and save_layout."))
_session: dict[str, Any] = {}


def _box() -> Toolbox:
    if "box" not in _session:
        raise ValueError("call open_scene first")
    return _session["box"]


def _call(name: str, args: dict) -> str:
    box = _box()
    box.stage = "free"
    text, _ = box.call(name, {k: v for k, v in args.items() if v is not None})
    return text


@server.tool()
def open_scene(run_dir: str) -> str:
    """Load the empty scene of a run folder written by `sv run` (its structure/ subfolder), discarding
    any layout in progress. save_layout writes back into that folder; `sv export <run_dir>` then makes USD."""
    config = load_config()
    from spatial_variety.agent.run import layout_settings

    run = Path(run_dir).resolve()
    from spatial_variety.layout.rules import load_rules

    state = LayoutState.from_scene_dir(run / "structure", assets_from_config(config), layout_settings(config),
                                       load_rules(config))
    _session.update(config=config, run=run, box=Toolbox(state, config.get("agent", {}).get("floor_budget", 0.45),
                                                        domains=load_domains(config)))
    return f"opened {run}: {len(state.spaces)} spaces"


@server.tool()
def get_scene() -> str:
    """Spaces, walls, doors and windows of the scene, and the zones defined so far."""
    return _call("get_scene", {})


@server.tool()
def list_categories() -> str:
    """Every object category in the catalog, with counts, and the zone types define_zone takes."""
    return _call("list_categories", {}) + "\n\n" + _box().domains.plan_text()


@server.tool()
def define_zone(zone_id: str, space: str, function: str, side: str, allowed_categories: list[str],
                fraction: float | None = None, required_categories: list[str] | None = None,
                zone_type: str | None = None, areas: list[str] | None = None,
                max_counts: dict[str, int] | None = None) -> str:
    """Define a zone in one space. side: whole, north, south, east or west (with fraction 0-1).
    zone_type: one of the zone types list_categories names, or leave out when none fits.
    areas: designed areas of the space (get_scene lists them) this zone covers; leave out for the
    whole space or a side band. max_counts: at most this many of a category in the zone, as the
    request needs; a key may also be a group of categories."""
    return _call("define_zone", locals())


@server.tool()
def get_zone(zone_id: str) -> str:
    """A zone's walls, placed objects and missing required categories."""
    return _call("get_zone", locals())


@server.tool()
def find_objects(zone_id: str, category: str, keyword: str | None = None, max_length_m: float | None = None,
                 min_length_m: float | None = None, max_width_m: float | None = None,
                 max_height_m: float | None = None) -> str:
    """Up to 8 objects of a category allowed in the zone."""
    return _call("find_objects", locals())


@server.tool()
def place_on_floor(zone_id: str, object_id: str, relations: list[dict] | None = None,
                   clearance_m: float | None = None) -> str:
    """Stand an object on the floor. relations: [{kind, target, distance_m}], kind one of against_wall,
    in_corner, facing, near, beside, in_front_of, centered, away_from_doors."""
    return _call("place_on_floor", locals())


@server.tool()
def place_pattern(zone_id: str, object_id: str, count: int, aisle_m: float = 3.0, along: str | None = None) -> str:
    """Stand `count` copies of one object in parallel rows (racks, beds of a ward), `aisle_m` between rows;
    along: east-west or north-south (default: the zone's longer side). Only in zones whose zone type
    turns patterns on; each copy is checked like place_on_floor."""
    return _call("place_pattern", locals())


@server.tool()
def place_on_wall(zone_id: str, object_id: str, wall_id: str | None = None, height_m: float | None = None,
                  relations: list[dict] | None = None) -> str:
    """Hang a wall-mounted object; relation {kind: above, target: placement id} centres it over that object."""
    return _call("place_on_wall", locals())


@server.tool()
def place_on_ceiling(zone_id: str, object_id: str, above_id: str | None = None) -> str:
    """Hang a ceiling lamp, its top at the ceiling: over the zone's middle, or over placement above_id."""
    return _call("place_on_ceiling", locals())


@server.tool()
def place_curtain(zone_id: str, object_id: str, window_id: str) -> str:
    """Hang a curtain at a window: a set centred over it, or a left or right panel on that side."""
    return _call("place_curtain", locals())


@server.tool()
def place_on_object(object_id: str, parent_id: str, near_id: str | None = None, inside: bool = False) -> str:
    """Put a small object on top of a placed one."""
    return _call("place_on_object", locals())


@server.tool()
def remove_object(placement_id: str) -> str:
    """Remove a placement and what stands on it."""
    return _call("remove_object", locals())


@server.tool()
def check_layout() -> str:
    """Every rule the layout breaks."""
    return _call("check_layout", {})


@server.tool()
def save_layout() -> str:
    """Write layout.json, map.png and the open issues (logs/mcp_issues.json) into the run folder."""
    box = _box()
    out = _session["run"]
    (out / "logs").mkdir(exist_ok=True)
    (out / "layout.json").write_text(box.state.layout().model_dump_json(indent=1))
    write_png(out / "map.png", layout_map(box.state))
    (out / "logs" / "mcp_issues.json").write_text(json.dumps({"issues": run_checks(box.state)}, indent=2))
    return f"saved to {out}; run `sv export {out}` for the USD scene"


def main() -> None:
    server.run("stdio")
