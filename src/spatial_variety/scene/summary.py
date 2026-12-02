"""Turn a SceneSummary into the text the agent reads."""

import numpy as np

from spatial_variety.core.models import SceneSummary

PALETTE = np.array([
    (141, 211, 199), (255, 255, 179), (190, 186, 218), (128, 177, 211), (253, 180, 98),
    (179, 222, 105), (252, 205, 229), (204, 235, 197), (255, 237, 111), (188, 128, 189),
], dtype=np.uint8)


def _opening_text(o) -> str:
    if o.kind == "door":
        to = " / ".join(o.spaces)
        return f"door {o.id} {o.width_m:.2f} m wide ({to})"
    sill = f", sill {o.sill_m:.2f} m" if o.sill_m is not None else ""
    sill += f", top {o.top_m:.2f} m" if o.top_m is not None else ""
    return f"window {o.id} {o.width_m:.2f} m wide{sill}"


def area_type(room_type: str) -> str:
    if room_type == "unknown":
        return "unnamed floor (a passage, or free for any use that fits)"
    return f"designed as {room_type}"


def designed_text(space) -> str:
    """The designer's intent for a space, from its designed areas; empty without rooms."""
    if not space.areas:
        return ""
    if len(space.areas) == 1:
        return f" {area_type(space.areas[0].room_type).capitalize()}."
    return f" Holds {len(space.areas)} designed areas:"


def scene_text(summary: SceneSummary) -> str:
    """Compact description for the layout agent: spaces, their walls, doors and windows."""
    ops = {o.id: o for o in summary.openings}
    total = sum(s.area_m2 for s in summary.spaces)
    ceil = f", ceiling {summary.ceiling_height_m:.2f} m" if summary.ceiling_height_m else ""
    lines = [f"Scene {summary.name}: {len(summary.spaces)} spaces, {total:.1f} m2 of free floor{ceil}. "
             f"Coordinates in metres; +Y is north, +X is east."]
    for s in summary.spaces:
        w = s.bbox_max[0] - s.bbox_min[0]
        d = s.bbox_max[1] - s.bbox_min[1]
        nb = ", ".join(s.neighbors) if s.neighbors else "none"
        lines.append(f"{s.id}: {s.area_m2:.1f} m2, bounding box {w:.1f} x {d:.1f} m "
                     f"from ({s.bbox_min[0]:.1f}, {s.bbox_min[1]:.1f}) to ({s.bbox_max[0]:.1f}, {s.bbox_max[1]:.1f}); "
                     f"connects to {nb}.{designed_text(s)}")
        if len(s.areas) > 1:
            for a in s.areas:
                lines.append(f"  area {a.id}: {area_type(a.room_type)}, {a.area_m2:.1f} m2, "
                             f"({a.bbox_min[0]:.1f}, {a.bbox_min[1]:.1f}) to ({a.bbox_max[0]:.1f}, {a.bbox_max[1]:.1f})")
        for wall in s.walls:
            extra = "; ".join(_opening_text(ops[i]) for i in wall.openings)
            extra = f" [{extra}]" if extra else ""
            lines.append(f"  {wall.id} {wall.side}, {wall.length_m:.2f} m, "
                         f"({wall.start[0]:.2f}, {wall.start[1]:.2f}) to ({wall.end[0]:.2f}, {wall.end[1]:.2f}){extra}")
    return "\n".join(lines)
