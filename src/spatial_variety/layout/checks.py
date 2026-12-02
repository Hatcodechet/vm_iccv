"""Hard rules a layout must keep, used while placing (one candidate) and on the whole layout."""

import numpy as np
from scipy import ndimage

from spatial_variety.core.models import Placement
from spatial_variety.layout.grid import DIR_VEC
from spatial_variety.layout.state import LayoutState

FRONT_ACCESS_M = 0.4  # depth in front of an object that a person or robot must be able to reach


def boxes_overlap(a: Placement, b: Placement, tol: float = 0.005) -> bool:
    """3D overlap of two placements' boxes, allowing `tol` of contact."""
    if a.parent == b.id or b.parent == a.id:
        return False
    # Two things on the same wall clash where they cover the same patch of it, whatever their depth:
    # a lamp 15 cm deep in front of a 3 cm painting still hides it.
    same_wall = a.mount == b.mount == "wall" and a.front is not None and a.front == b.front
    depth = 1 if a.front in ("+Y", "-Y") else 0
    same_wall = same_wall and min(a.rect_max[depth], b.rect_max[depth]) - max(a.rect_min[depth], b.rect_min[depth]) > -0.3
    for k in (0, 1):
        if same_wall and k == depth:
            continue
        if min(a.rect_max[k], b.rect_max[k]) - max(a.rect_min[k], b.rect_min[k]) <= tol:
            return False
    return min(a.z_base + a.height_m, b.z_base + b.height_m) - max(a.z_base, b.z_base) > tol


def walk_components(state: LayoutState, occupancy: np.ndarray) -> np.ndarray:
    """Connected areas where the robot's centre can be, given the floor occupancy."""
    walk = state.walkable & ~occupancy
    core = ndimage.binary_erosion(walk, structure=state.robot_struct)
    comp, _ = ndimage.label(core)
    return comp


def door_components(state: LayoutState, comp: np.ndarray) -> dict[str, set[int]]:
    """Walkable components reaching each door; a door box is grown by the robot radius to meet them."""
    out = {}
    for did, cells in state.door_cells.items():
        reach = ndimage.binary_dilation(cells, structure=state.robot_struct)
        out[did] = {int(v) for v in np.unique(comp[reach]) if v > 0}
    return out


def doors_connected(state: LayoutState, occupancy: np.ndarray, spaces: list[str] | None = None) -> str | None:
    """None if every space's doors still reach one another; otherwise what is cut off."""
    comp = walk_components(state, occupancy)
    reach = door_components(state, comp)
    for sid in spaces or list(state.spaces):
        doors = [d for d in state.space_doors(sid) if d in reach]
        if not doors:
            continue
        if any(not reach[d] for d in doors):
            return f"door {next(d for d in doors if not reach[d])} of {sid} can no longer be reached"
        common = set.intersection(*(reach[d] for d in doors))
        if not common:
            return f"the path between doors {', '.join(doors)} of {sid} is blocked"
    return None


def access_problem(state: LayoutState, occupancy: np.ndarray, spaces: list[str],
                   new: Placement | None = None) -> str | None:
    """None if, with `occupancy`, the doors of `spaces` connect and every object with a front there
    (including `new`) can be reached from a door; otherwise what is cut off."""
    comp = walk_components(state, occupancy)
    reach = door_components(state, comp)
    for sid in spaces:
        doors = [d for d in state.space_doors(sid) if d in reach]
        if not doors:
            continue
        if any(not reach[d] for d in doors):
            return f"door {next(d for d in doors if not reach[d])} of {sid} could no longer be reached"
        if not set.intersection(*(reach[d] for d in doors)):
            return f"the path between doors {', '.join(doors)} of {sid} would be blocked"
        door_comps = set().union(*(reach[d] for d in doors))
        zones = {z.id for z in state.zones.values() if z.space == sid}
        ps = [p for p in state.placements.values() if p.zone in zones]
        if new is not None and new.zone in zones:
            ps.append(new)
        for p in ps:
            entry = state.catalog.get(p.object_id)
            if not entry or not entry.needs_front or p.parent or p.front is None or not state.is_floor_level(p) \
                    or faces_into_target(state, p):
                continue
            strip = front_strip(state, p, FRONT_ACCESS_M + state.s.robot_radius_m)
            here = {int(v) for v in np.unique(comp[strip]) if v > 0} if strip else set()
            if not here & door_comps:
                who = "this object" if p is new else f"{p.id} ({p.category})"
                return f"the front of {who} could not be reached from a door"
    return None


def front_strip(state: LayoutState, p: Placement, depth_m: float) -> tuple[slice, slice] | None:
    if p.front is None:
        return None
    dx, dy = DIR_VEC[p.front]
    (x0, y0), (x1, y1) = p.rect_min, p.rect_max
    if dx > 0:
        return state.rect_cells((x1, y0), (x1 + depth_m, y1))
    if dx < 0:
        return state.rect_cells((x0 - depth_m, y0), (x0, y1))
    if dy > 0:
        return state.rect_cells((x0, y1), (x1, y1 + depth_m))
    return state.rect_cells((x0, y0 - depth_m), (x1, y0))


def faces_into_target(state: LayoutState, p: Placement) -> bool:
    """True when the floor just in front of `p` is taken by the object it is set to face (a chair
    looking into its table): its front is meant to be there, not reached from the room."""
    if p.front is None:
        return False
    dx, dy = DIR_VEC[p.front]
    (x0, y0), (x1, y1) = p.rect_min, p.rect_max
    d = FRONT_ACCESS_M
    sx0, sy0, sx1, sy1 = (x1, y0, x1 + d, y1) if dx > 0 else (x0 - d, y0, x0, y1) if dx < 0 else \
        (x0, y1, x1, y1 + d) if dy > 0 else (x0, y0 - d, x1, y0)
    for r in p.relations:
        t = state.placements.get(r.target) if r.kind in ("facing", "in_front_of") and r.target else None
        if t is not None and min(sx1, t.rect_max[0]) > max(sx0, t.rect_min[0]) \
                and min(sy1, t.rect_max[1]) > max(sy0, t.rect_min[1]):
            return True
    return False


def check_layout(state: LayoutState) -> list[dict]:
    """Every rule the layout breaks, as {severity, kind, message, placements}."""
    issues = []
    ps = list(state.placements.values())

    def add(kind, message, ids, severity="error"):
        issues.append({"severity": severity, "kind": kind, "message": message, "placements": ids})

    for i, a in enumerate(ps):
        for b in ps[i + 1:]:
            if boxes_overlap(a, b):
                add("overlap", f"{a.id} ({a.category}) and {b.id} ({b.category}) overlap", [a.id, b.id])
    occ = state.floor_occupancy()
    for p in ps:
        zone = state.zones.get(p.zone)
        if zone is None:
            add("unknown_zone", f"{p.id} is in unknown zone {p.zone}", [p.id])
            continue
        if zone.allowed_categories and p.category not in zone.allowed_categories:
            add("not_allowed", f"{p.category} ({p.id}) is not allowed in zone {zone.id}", [p.id])
        if p.parent is None and state.is_floor_level(p):
            cells = state.rect_cells(p.rect_min, p.rect_max)
            if state.masks.door[cells].any():
                add("blocks_door", f"{p.id} ({p.category}) stands in a door's opening or swing", [p.id])
            elif state.door_approach[cells].any():
                add("blocks_door", f"{p.id} ({p.category}) stands right in front of a door", [p.id])
            elif state.main_path[cells].any():
                add("on_main_path", f"{p.id} ({p.category}) stands on the main path between doors", [p.id])
            # Cells of the sealed wall slice do not count: objects stand flush with the real wall.
            inside = state.zone_cells[p.zone][cells][~state.wall_mask[cells]]
            if inside.size and inside.mean() < 0.9:
                add("outside_zone", f"{p.id} ({p.category}) sticks out of zone {p.zone}", [p.id], "warning")
    cut = doors_connected(state, occ)
    if cut:
        add("path_blocked", cut, [])
    comp = walk_components(state, occ)
    reach = door_components(state, comp)
    for p in ps:
        entry = state.catalog.get(p.object_id)
        if not entry or not entry.needs_front or p.parent or not state.is_floor_level(p) or p.front is None \
                or faces_into_target(state, p):
            continue
        strip = front_strip(state, p, FRONT_ACCESS_M + state.s.robot_radius_m)
        doors = state.space_doors(state.zones[p.zone].space) if p.zone in state.zones else []
        door_comps = set().union(*(reach.get(d, set()) for d in doors)) if doors else None
        here = {int(v) for v in np.unique(comp[strip]) if v > 0} if strip else set()
        if not here or (door_comps is not None and not here & door_comps):
            add("front_unreachable", f"the front of {p.id} ({p.category}) cannot be reached", [p.id])
    for p in ps:  # placement rules: still on the right parent, hard targets still there
        entry = state.catalog.get(p.object_id)
        parent = state.placements.get(p.parent) if p.parent else None
        if entry and parent and state.rules and state.rules.may_hold(state.catalog.get(parent.object_id), entry):
            add("rule", f"{p.id} ({p.category}) may not stand on {parent.id} ({parent.category})", [p.id])
        rule = state.rule_for(entry) if entry else None
        if rule is None:
            continue
        if rule.on:
            parent = state.placements.get(p.parent) if p.parent else None
            if parent is None or not any(state.rules.is_kind(state.catalog.get(parent.object_id), k) for k in rule.on):
                add("rule", f"{p.id} ({p.category}) must stand on {' or '.join(rule.on)}", [p.id])
        space = state.zones[p.zone].space if p.zone in state.zones else None
        present = [r for r in rule.hard_if_present if r.target and space and state.of_kind(r.target, space)]
        for need in [*rule.hard, *present]:
            if need.target is None or need.target in state.walls or need.target in ("center", "left", "right"):
                continue
            if not any(r.kind == need.kind and r.target in state.placements
                       and state.rules.is_kind(state.catalog.get(state.placements[r.target].object_id), need.target)
                       for r in p.relations):
                add("rule", f"{p.id} ({p.category}) must be {need.kind} a {need.target}", [p.id])
    for zone in state.zones.values():
        have = {p.category for p in ps if p.zone == zone.id}
        for cat in zone.required_categories:
            if cat not in have:
                add("missing_required", f"zone {zone.id} has no {cat}", [], "warning")
    return issues
