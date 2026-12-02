"""Find where an object goes: on the floor, on a wall, on the ceiling, or on another object's surface.

The agent names the object, the zone and a few relations ("against_wall", "facing p2", ...). This
module lists every position the object fits in (on a 5 cm grid, with turns of 0/90/180/270
degrees), drops those that break a hard rule, scores the rest by the relations, and takes the best.

GREEDY: each call places one object at its best legal spot and commits it (`state.add`); placed
objects are never moved again. The order of objects is the agent's order of tool calls.

Hard rules: inside the zone, no overlap, clear of door openings and swings, of the floor in front of
doors and of the main path between them (`LayoutState.keep_clear`), free space in front of objects
that have a front, and every door of the space still reachable for the robot.

Besides the agent's relations, every floor position scores a little for looking tidy: touching a
wall or another object (furniture gathers along edges instead of floating) and being away from doors.

The grid keeps objects 5-15 cm off the real walls (cells, the sealing of the wall slice). Once a
position is chosen, any side that is at a wall is pushed back to the measured wall surface
(`WallSegment.face`), so furniture and wall items stand flush.
"""

import math
import re
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from spatial_variety.core.models import CatalogEntry, ObjectRecord, Placement, Relation
from spatial_variety.layout.checks import access_problem, boxes_overlap
from spatial_variety.layout.grid import (DIR_VEC, SIDE_INWARD, YAWS, box_area, box_sum, integral, opposite,
                                      rotate, rotated_rect, yaw_to_face)
from spatial_variety.layout.rules import rel_text
from spatial_variety.layout.state import LayoutError, LayoutState
from spatial_variety.scene.masks import EIGHT, cell_center

WEIGHTS = {"against_wall": 3.0, "in_corner": 2.0, "facing": 2.0, "near": 2.0, "beside": 3.0,
           "in_front_of": 3.0, "centered": 1.0, "away_from_doors": 0.5, "above": 0.0}
MET = 0.6  # a relation counts as met when its score reaches this
CORNER_GAP_M = 0.6  # `centered` on a wall: room left at both ends for full score (met from 0.36 m)
IN_FRONT_CENTRE_TOL = 0.05  # `in_front_of`: this far off the target's centre line still counts in full
TIDY_TOUCH = 0.6  # weight for touching a wall or another object
TIDY_DOORS = 0.6  # weight for keeping away from doors
SNAP_REACH = 0.13  # a side this close to a wall segment counts as at that wall
SNAP_MAX = 0.25  # never push an object further than this
SNAP_GAP = 0.005  # left between the object and the wall surface
OUTWARD = {"north": "+Y", "south": "-Y", "east": "+X", "west": "-X"}
PLACERS = {"floor": "place_on_floor", "wall": "place_on_wall", "on_surface": "place_on_object",
           "ceiling": "place_on_ceiling"}


@dataclass
class PlaceResult:
    ok: bool
    placement: Placement | None = None
    reason: str = ""
    unmet: list[str] = field(default_factory=list)


# ---- shared checks ----------------------------------------------------------------------------
def _prepare(state: LayoutState, object_id: str, zone_id: str, allowed_mounts: tuple[str, ...], tool: str):
    if zone_id not in state.zones:
        raise LayoutError(f"unknown zone {zone_id!r}; zones are {', '.join(state.zones) or 'none yet'}")
    entry = state.entry(object_id)
    zone = state.zones[zone_id]
    if zone.allowed_categories and entry.category not in zone.allowed_categories:
        raise LayoutError(f"{entry.category} is not allowed in zone {zone_id} "
                          f"(allowed: {', '.join(zone.allowed_categories)})")
    if not entry.size_plausible:
        raise LayoutError(f"{object_id} has an implausible size and cannot be used")
    if entry.category in CURTAIN_CATEGORIES and tool != "place_curtain":
        raise LayoutError(f"{object_id} is a curtain; hang it at a window with place_curtain")
    if entry.mount not in PLACERS:
        raise LayoutError(f"{object_id} is mounted '{entry.mount}' and no tool can place that yet; leave it out")
    if entry.mount not in allowed_mounts:
        raise LayoutError(f"{object_id} is mounted '{entry.mount}'; use {PLACERS[entry.mount]}")
    rule = state.rule_for(entry)
    limit = state.per_zone_limit(rule, zone_id) if rule else None
    if limit is not None:
        have = [q for q in state.of_kind(rule.kind, zone.space) if q.zone == zone_id]
        if len(have) >= limit:
            raise LayoutError(f"zone {zone_id} already has {', '.join(q.id for q in have)} ({rule.kind}), and "
                              f"{'a' if limit == rule.per_zone else 'this'} zone holds at most {limit}: leave it out")
    return entry, state.objects[object_id], zone


def _target(state: LayoutState, rel: Relation):
    if rel.target and rel.target in state.placements:
        return state.placements[rel.target]
    if rel.kind in ("near", "beside", "in_front_of", "above", "inside"):
        raise LayoutError(f"relation {rel.kind} needs a placement id as target, got {rel.target!r}")
    return None


# ---- rules (configs/placement_rules.yaml) -----------------------------------------------------
# A rule relation names a kind ("sofa"), not a placement. It is resolved to the alternatives: one
# relation per placement of that kind in the zone's space. A position meets it if it meets any of them.
Need = list[Relation]  # alternatives; met when any one is met


def _resolve(state: LayoutState, zone_id: str, rels: list[Relation]) -> list[Need] | None:
    """Rule relations as needs; None if a target kind has nothing placed yet."""
    space = state.zones[zone_id].space
    needs = []
    for r in rels:
        if r.target is None or r.target in state.walls or r.target in OWN_SIDES:
            needs.append([r])
            continue
        alts = [Relation(kind=r.kind, target=t.id, distance_m=r.distance_m) for t in state.of_kind(r.target, space)]
        if not alts:
            return None
        needs.append(alts)
    return needs


def _rule_needs(state: LayoutState, entry: CatalogEntry, zone_id: str, kinds: set[str] | None = None):
    """(hard needs, preference options as needs) of the object's rule; refuses if a hard target is missing."""
    rule = state.rule_for(entry)
    if rule is None:
        return [], []
    keep = (lambda rs: [r for r in rs if r.kind in kinds]) if kinds else (lambda rs: list(rs))
    hard_rels = keep(rule.hard)
    hard = _resolve(state, zone_id, hard_rels)
    if hard is not None:  # hard_if_present: binding only when the target kind is in the space
        hard += [n for r in keep(rule.hard_if_present) for n in (_resolve(state, zone_id, [r]) or [])]
    if hard is None:
        missing = next(r.target for r in hard_rels if _resolve(state, zone_id, [r]) is None)
        raise LayoutError(f"{entry.category} ({rule.kind}) must be {' and '.join(rel_text(r) for r in hard_rels)}; "
                          f"no {missing} is placed in {state.zones[zone_id].space} yet: place a {missing} first")
    options = [o for o in (_resolve(state, zone_id, keep(opt)) for opt in rule.prefer) if o]
    return hard, options


def _rule_text(state: LayoutState, entry: CatalogEntry) -> str:
    rule = state.rule_for(entry)
    return " and ".join(rel_text(r) for r in [*rule.hard, *rule.hard_if_present]) if rule else ""


# ---- floor ------------------------------------------------------------------------------------
@dataclass
class _Group:
    """Candidate positions for one yaw, as parallel arrays."""

    yaw: int
    a: int
    b: int
    rect: tuple[float, float, float, float]  # local box after the turn, around the origin
    front: str | None
    x0: np.ndarray
    y0: np.ndarray
    x1: np.ndarray
    y1: np.ndarray
    wall: dict[str, np.ndarray]  # share of each side touching a wall
    touch: dict[str, np.ndarray]  # share of each side touching a wall or a placed object


def _floor_groups(state: LayoutState, entry: CatalogEntry, obj: ObjectRecord, zone_id: str,
                  occ: np.ndarray, clearance: float, reserved: np.ndarray,
                  aimed: np.ndarray | None = None) -> tuple[list[_Group], dict]:
    """`aimed`: cells of the objects this one is meant to face; its own front clearance may reach
    them (a chair looking into its table)."""
    g = state.grid
    nx, ny = g.shape
    free = (state.zone_cells[zone_id] & (state.masks.labels > 0) & ~occ & ~state.masks.door & ~reserved
            & ~state.keep_clear)
    ii_bad = integral(~free)
    clear = state.walkable & ~occ
    ii_unclear = integral(~(clear | aimed) if aimed is not None else ~clear)
    wall_near = ndimage.binary_dilation(state.wall_mask, EIGHT, iterations=1)
    ii_wall = integral(wall_near)
    ii_touch = integral(wall_near | occ)
    stats = {"fit": 0, "fit_with_clearance": 0}
    groups = []
    for yaw in YAWS:
        rect = rotated_rect(obj.bbox_min, obj.bbox_max, yaw)
        a = max(1, math.ceil((rect[2] - rect[0]) / g.cell - 1e-6))
        b = max(1, math.ceil((rect[3] - rect[1]) / g.cell - 1e-6))
        if a > nx or b > ny:
            continue
        I, J = np.meshgrid(np.arange(nx - a + 1), np.arange(ny - b + 1), indexing="ij")
        I, J = I.ravel(), J.ravel()
        keep = box_sum(ii_bad, I, J, I + a, J + b) == 0
        I, J = I[keep], J[keep]
        stats["fit"] += len(I)
        front = rotate(entry.front, yaw) if entry.needs_front else None
        if front and clearance > 0 and len(I):
            c = math.ceil(clearance / g.cell)
            dx, dy = DIR_VEC[front]
            if dx:
                s0 = I + a if dx > 0 else I - c
                box = (s0, J, s0 + c, J + b)
            else:
                s0 = J + b if dy > 0 else J - c
                box = (I, s0, I + a, s0 + c)
            ok = (box_sum(ii_unclear, *box) == 0) & (box_area(*box, g.shape) == c * (b if dx else a))
            I, J = I[ok], J[ok]
        stats["fit_with_clearance"] += len(I)
        if len(I) == 0:
            continue
        def sides(ii):
            return {"+X": box_sum(ii, I + a, J, I + a + 1, J + b) / b,
                    "-X": box_sum(ii, I - 1, J, I, J + b) / b,
                    "+Y": box_sum(ii, I, J + b, I + a, J + b + 1) / a,
                    "-Y": box_sum(ii, I, J - 1, I + a, J) / a}
        x0, y0 = g.x0 + I * g.cell, g.y0 + J * g.cell
        groups.append(_Group(yaw, a, b, rect, front, x0, y0, x0 + a * g.cell, y0 + b * g.cell,
                             sides(ii_wall), sides(ii_touch)))
    return groups, stats


def _rect_gap(gr: _Group, t: Placement) -> np.ndarray:
    dx = np.maximum(0, np.maximum(t.rect_min[0] - gr.x1, gr.x0 - t.rect_max[0]))
    dy = np.maximum(0, np.maximum(t.rect_min[1] - gr.y1, gr.y0 - t.rect_max[1]))
    return np.hypot(dx, dy)


def _score_floor(state: LayoutState, gr: _Group, rel: Relation, zone_id: str) -> np.ndarray:
    cx, cy = (gr.x0 + gr.x1) / 2, (gr.y0 + gr.y1) / 2
    n = len(cx)
    zero = np.zeros(n)
    t = _target(state, rel)
    if rel.kind == "against_wall":
        if rel.target:
            wall = state.walls.get(rel.target)
            if wall is None:
                raise LayoutError(f"unknown wall {rel.target!r}")
            inward = SIDE_INWARD[wall.side]
            if gr.front not in (None, inward):
                return zero
            back = opposite(inward)
            ax = 1 if wall.side in ("north", "south") else 0
            line = wall.start[ax]
            edge = {"+Y": gr.y1, "-Y": gr.y0, "+X": gr.x1, "-X": gr.x0}[back]
            lo, hi = sorted((wall.start[1 - ax], wall.end[1 - ax]))
            r0, r1 = (gr.x0, gr.x1) if ax == 1 else (gr.y0, gr.y1)
            overlap = np.clip(np.minimum(hi, r1) - np.maximum(lo, r0), 0, None) / (r1 - r0)
            dist = np.abs(edge - line)
            tol = 2 * state.grid.cell
            return ((dist <= tol) & (overlap >= 0.5)) * (1 - 0.2 * dist / tol)
        if gr.front:
            return gr.wall[opposite(gr.front)]
        return np.max(np.stack(list(gr.wall.values())), axis=0)
    if rel.kind == "in_corner":
        w = gr.wall
        if gr.front and rel.target in ("left", "right"):  # back and that side (its own, facing out)
            side = LEFT_OF[gr.front] if rel.target == "left" else opposite(LEFT_OF[gr.front])
            return np.minimum(w[opposite(gr.front)], w[side])
        if gr.front:
            back = opposite(gr.front)
            sides = ["+Y", "-Y"] if back in ("+X", "-X") else ["+X", "-X"]
            return np.minimum(w[back], np.maximum(w[sides[0]], w[sides[1]]))
        pairs = [("+X", "+Y"), ("+Y", "-X"), ("-X", "-Y"), ("-Y", "+X")]
        return np.max(np.stack([np.minimum(w[p], w[q]) for p, q in pairs]), axis=0)
    if rel.kind == "facing":
        if not gr.front:
            return zero
        if t is not None:
            tx, ty = (t.rect_min[0] + t.rect_max[0]) / 2, (t.rect_min[1] + t.rect_max[1]) / 2
        elif rel.target in state.walls:
            w = state.walls[rel.target]
            tx, ty = (w.start[0] + w.end[0]) / 2, (w.start[1] + w.end[1]) / 2
        else:
            tx, ty = state.zone_centroid(zone_id)
        vx, vy = tx - cx, ty - cy
        d = np.hypot(vx, vy) + 1e-9
        fx, fy = DIR_VEC[gr.front]
        own = np.clip((fx * vx + fy * vy) / d, 0, 1)
        if t is None:
            return own
        if not t.front:  # a table: looking at it, not past its corner
            return np.minimum(own, _in_sight(t, gr.front, cx, cy))
        return np.minimum(own, _across(t, gr.front, cx, cy))  # face to face: not far to one side
    if rel.kind == "near":
        dist = rel.distance_m if rel.distance_m is not None else 0.6
        d = _rect_gap(gr, t)
        return np.where(d <= dist, 1.0, np.clip(1 - (d - dist), 0, 1))
    if rel.kind == "beside":
        dist = rel.distance_m if rel.distance_m is not None else 0.05
        if t.front and gr.front and gr.front != t.front:
            return zero
        tf = t.front or gr.front
        if tf in ("+Y", "-Y"):
            gap = np.maximum(0, np.maximum(t.rect_min[0] - gr.x1, gr.x0 - t.rect_max[0]))
            back = (gr.y1, t.rect_max[1]) if tf == "-Y" else (gr.y0, t.rect_min[1])
            overlap = np.minimum(gr.y1, t.rect_max[1]) - np.maximum(gr.y0, t.rect_min[1])
        elif tf in ("+X", "-X"):
            gap = np.maximum(0, np.maximum(t.rect_min[1] - gr.y1, gr.y0 - t.rect_max[1]))
            back = (gr.x1, t.rect_max[0]) if tf == "-X" else (gr.x0, t.rect_min[0])
            overlap = np.minimum(gr.x1, t.rect_max[0]) - np.maximum(gr.x0, t.rect_min[0])
        else:
            return np.where(_rect_gap(gr, t) <= dist, 1.0, np.exp(-_rect_gap(gr, t) / 0.3))
        # Both are pushed flush to the wall after placing: a spot within SNAP_REACH of the target's back
        # line ends up in line with it.
        align = np.maximum(0, np.abs(back[0] - back[1]) - SNAP_REACH)
        return (overlap > 0) * np.exp(-np.maximum(0, gap - dist) / 0.2) * np.exp(-align / 0.15)
    if rel.kind == "in_front_of":
        # The gap from the target's front to this object's near edge, as `_rect_gap` for one without.
        dist = rel.distance_m if rel.distance_m is not None else 0.3
        if not t.front:
            d = _rect_gap(gr, t)
            return np.where(d <= dist, 1.0, np.exp(-(d - dist) / 0.3))
        fx, fy = DIR_VEC[t.front]
        tcx, tcy = (t.rect_min[0] + t.rect_max[0]) / 2, (t.rect_min[1] + t.rect_max[1]) / 2
        half_depth = (t.rect_max[0] - t.rect_min[0]) / 2 if fx else (t.rect_max[1] - t.rect_min[1]) / 2
        own_half = (gr.x1 - gr.x0) / 2 if fx else (gr.y1 - gr.y0) / 2
        along = (cx - tcx) * fx + (cy - tcy) * fy - half_depth - own_half
        lateral = np.abs((cx - tcx) * fy - (cy - tcy) * fx)
        s_along = (along > -0.02) * np.exp(-np.abs(along - dist) / 0.3)
        # In front means centred on it: a coffee table on the sofa's axis, not anywhere along it.
        s_lat = np.exp(-np.maximum(0, lateral - IN_FRONT_CENTRE_TOL) / 0.15)
        # One without a front of its own lines up with the target: its long side along the target's
        # front (a coffee table along the sofa), not across it. A square one fits either way.
        if not gr.front:
            width = (gr.y1 - gr.y0) if fx else (gr.x1 - gr.x0)
            s_lat = s_lat * np.where(width >= 2 * own_half - 0.05, 1.0, 0.5)
        return s_along * s_lat
    if rel.kind == "centered":
        zx, zy = state.zone_centroid(zone_id)
        radius = math.sqrt(state.zone_area_m2(zone_id)) / 2
        free = np.clip(1 - np.hypot(cx - zx, cy - zy) / radius, 0, 1)
        if not gr.front:
            return free
        if rel.distance_m is not None:
            return _side_room(state, gr, zone_id, rel.distance_m)
        # Backed onto a wall: anywhere along it with room left at both ends (for a plant or a floor
        # lamp in the corner), so not pushed into a corner. Full score from CORNER_GAP_M on.
        back = opposite(gr.front)
        ax = 0 if back in ("+X", "-X") else 1  # axis across the wall
        edge = {"+Y": gr.y1, "-Y": gr.y0, "+X": gr.x1, "-X": gr.x0}[back]
        lo, hi = (gr.y0, gr.y1) if ax == 0 else (gr.x0, gr.x1)
        best = np.full(n, -1.0)
        for w in state.spaces[state.zones[zone_id].space].walls:
            if OUTWARD[w.side] != back:
                continue
            w0, w1 = sorted((w.start[1 - ax], w.end[1 - ax]))
            at = (np.abs(edge - w.start[ax]) <= SNAP_REACH) & (np.minimum(hi, w1) - np.maximum(lo, w0) >= 0.5 * (hi - lo))
            # Room left at an end that meets a wall turning into the room; an end opening onto
            # another area, a door or an outside corner leaves the floor beyond free.
            g0 = lo - w0 if _inner_corner(state, zone_id, w, w0, ax) else np.inf
            g1 = w1 - hi if _inner_corner(state, zone_id, w, w1, ax) else np.inf
            gap = np.minimum(g0, g1)
            best = np.where(at, np.maximum(best, np.clip(gap / CORNER_GAP_M, 0, 1)), best)
        return np.where(best >= 0, best, free)
    if rel.kind == "away_from_doors":
        doors = [state.openings[d].center for d in state.space_doors(state.zones[zone_id].space)]
        if not doors:
            return np.ones(n)
        d = np.min([np.hypot(cx - x, cy - y) for x, y in doors], axis=0)
        return np.clip(d / 2.0, 0, 1)
    return zero  # "above" is for wall objects


def _floor_placement(state, entry, obj, zone_id, gr: _Group, k: int, relations, met) -> Placement:
    g = state.grid
    rx0, ry0, rx1, ry1 = gr.rect
    offx = (gr.a * g.cell - (rx1 - rx0)) / 2
    offy = (gr.b * g.cell - (ry1 - ry0)) / 2
    ox, oy = gr.x0[k] + offx - rx0, gr.y0[k] + offy - ry0
    z_base = state.floor_z()
    return Placement(
        id="", object_id=entry.id, category=entry.category, zone=zone_id, mount=entry.mount,
        position=(round(ox, 4), round(oy, 4), round(z_base - obj.bbox_min[2], 4)), yaw_deg=gr.yaw,
        z_base=round(z_base, 4), rect_min=(round(ox + rx0, 4), round(oy + ry0, 4)),
        rect_max=(round(ox + rx1, 4), round(oy + ry1, 4)), height_m=obj.size_m[2], front=gr.front,
        relations=list(relations), satisfied=met)


def place_on_floor(state: LayoutState, object_id: str, zone_id: str, relations: list[Relation] = (),
                   clearance_m: float | None = None, avoid: list[tuple[float, float]] = (),
                   at: "Spot | None" = None) -> PlaceResult:
    """`avoid`: centres to stay AVOID_M from (spots already tried, when an object is placed again).
    `at`: only spots whose centre is within AT_TOL_M of this one, turned as it says (place_pattern)."""
    entry, obj, zone = _prepare(state, object_id, zone_id, ("floor", "on_surface"), "place_on_floor")
    rule = state.rule_for(entry)
    if rule and rule.on:
        raise LayoutError(f"{entry.category} ({rule.kind}) goes only on {' or '.join(rule.on)}: "
                          f"use place_on_object with one of those as parent")
    if rule and rule.same_model:
        other = next((q.object_id for q in state.placements.values() if q.zone == zone_id
                      and q.object_id != entry.id and state.rule_for(state.catalog.get(q.object_id)) is rule), None)
        if other:
            raise LayoutError(f"{entry.category} ({rule.kind}) in one zone are all the same model: "
                              f"use {other}, as already placed")
    hard, options = _rule_needs(state, entry, zone_id)
    # Preferences in order: the first option some legal spot meets wins; then the hard rules alone.
    # An option that no spot meets still counts as a preference in the later ones: a TV stand that
    # cannot face the sofa across the room still leans toward facing it from the side.
    leaning = []
    for option in options:
        r = _floor_attempt(state, entry, obj, zone, relations, clearance_m, hard + option, leaning, avoid, at)
        if r.ok:
            r.placement.asked = list(relations)
            return r
        leaning += [need[0] for need in option if need[0].kind not in {x.kind for x in leaning}]
    r = _floor_attempt(state, entry, obj, zone, relations, clearance_m, hard, leaning, avoid, at)
    if r.ok:
        r.placement.asked = list(relations)
    elif hard:
        r.reason += f" (rule: {entry.category} must be {_rule_text(state, entry)})"
    return r


FIT_TRIES = 25  # other models of the category tried when a floor placement does not fit
FIT_SHOWN = 3  # ... and how many of those that fit are named


def fitting_models(state: LayoutState, object_id: str, zone_id: str, relations: list[Relation] = (),
                   allow=lambda e: True) -> tuple[list[CatalogEntry], int]:
    """Other models of `object_id`'s category and rule kinds that would fit in `zone_id` with the same
    relations, where it did not: the closest in size first, so the choice stays what was meant (a double
    bed a smaller double bed; a coffee table another coffee table, never a dining table, a dining chair
    another dining chair, never a plain chair that its rules would not bind); and how many were tried.
    Nothing is placed. `allow`: limits the caller applies on top (the floor budget)."""
    entry = state.catalog.get(object_id)
    if entry is None:
        return [], 0
    size = sorted(entry.size_m[:2])
    rules = state.rules
    kinds = (lambda e: {k for k, v in rules.kinds.items() if v.matches(e)}) if rules else (lambda e: set())
    own = kinds(entry)

    def gap(e):
        return sum(abs(a - b) for a, b in zip(sorted(e.size_m[:2]), size))
    others = sorted((e for e in state.catalog.objects(entry.category) if e.id != entry.id and e.mount == entry.mount
                     and e.size_plausible and kinds(e) == own and allow(e)), key=lambda e: (gap(e), e.id))[:FIT_TRIES]
    fits, next_id = [], state._next_id
    for e in others:
        try:
            r = place_on_floor(state, e.id, zone_id, relations)
        except LayoutError:
            continue
        if r.ok:
            state.placements.pop(r.placement.id)
            fits.append(e)
            if len(fits) >= FIT_SHOWN:
                break
    state._next_id = next_id
    return fits, len(others)


def preference_rank(state: LayoutState, p: Placement) -> tuple[int, list[list[Need]], float]:
    """(index of the first preference option the floor placement `p` meets where it stands now,
    the options, how close it comes to the first option: the mean of its scores, 0-1); the rank is
    len(options) when it meets none. Targets placed after `p` count."""
    entry = state.catalog.get(p.object_id)
    if entry is None:
        return 0, [], 1.0
    try:
        _, options = _rule_needs(state, entry, p.zone)
    except LayoutError:
        return 0, [], 1.0
    if not options:
        return 0, [], 1.0
    gr = _group_of(state, p)

    def scores(option):
        return [max(float(_score_floor(state, gr, a, p.zone)[0]) for a in need if a.target != p.id)
                for need in option if any(a.target != p.id for a in need)]
    first = scores(options[0])
    close = sum(first) / len(first) if first else 1.0
    for i, option in enumerate(options):
        if all(s >= MET for s in (first if i == 0 else scores(option))):
            return i, options, close
    return len(options), options, close


def _group_of(state: LayoutState, p: Placement) -> _Group:
    """The floor placement `p` as a one-spot candidate group, scored as if it were being placed."""
    g = state.grid
    obj = state.objects[p.object_id]
    occ = state.floor_occupancy(exclude={p.id})
    wall_near = ndimage.binary_dilation(state.wall_mask, EIGHT, iterations=1)
    rect = rotated_rect(obj.bbox_min, obj.bbox_max, p.yaw_deg)
    a = max(1, math.ceil((rect[2] - rect[0]) / g.cell - 1e-6))
    b = max(1, math.ceil((rect[3] - rect[1]) / g.cell - 1e-6))
    I = np.array([int(round((p.rect_min[0] - g.x0) / g.cell))])
    J = np.array([int(round((p.rect_min[1] - g.y0) / g.cell))])

    def sides(ii):
        return {"+X": box_sum(ii, I + a, J, I + a + 1, J + b) / b, "-X": box_sum(ii, I - 1, J, I, J + b) / b,
                "+Y": box_sum(ii, I, J + b, I + a, J + b + 1) / a, "-Y": box_sum(ii, I, J - 1, I + a, J) / a}
    x0, y0 = np.array([p.rect_min[0]]), np.array([p.rect_min[1]])
    return _Group(p.yaw_deg, a, b, rect, p.front, x0, y0, np.array([p.rect_max[0]]), np.array([p.rect_max[1]]),
                  sides(integral(wall_near)), sides(integral(wall_near | occ)))


def _floor_attempt(state: LayoutState, entry: CatalogEntry, obj: ObjectRecord, zone, relations: list[Relation],
                   clearance_m: float | None, needs: list[Need], leaning: list[Relation] = (), avoid=(),
                   at: "Spot | None" = None) -> PlaceResult:
    """Best legal floor spot that meets every need (a list of alternatives each), ranked by the
    agent's relations, the needs and tidiness."""
    zone_id = zone.id
    clearance = clearance_m if clearance_m is not None else (state.s.front_clearance_m if entry.needs_front else 0)
    occ = state.floor_occupancy()
    # The space in front of placed objects stays clear, unless this object is meant to go there.
    meant_for = {r.target for r in [*relations, *(a for n in needs for a in n)]
                 if r.kind in ("in_front_of", "facing") and r.target}
    reserved = state.reserved_fronts(meant_for)
    aimed = np.zeros(state.grid.shape, dtype=bool)
    for tid in meant_for:
        q = state.placements.get(tid)
        if q is not None and not q.parent and state.is_floor_level(q):
            aimed[state.rect_cells(q.rect_min, q.rect_max)] = True
    groups, stats = _floor_groups(state, entry, obj, zone_id, occ, clearance, reserved, aimed)
    if at is not None:
        groups = [gr for gr in groups if at.turned(gr)]
    w, d = obj.size_m[0], obj.size_m[1]
    at_fails = PlaceResult(False, reason=f"{entry.category} in zone {zone_id}: no free spot at its place in the rows")
    if at is not None and not groups:
        return at_fails
    if not groups:
        zc = state.zone_cells[zone_id] & ~occ & ~state.masks.door
        free = (zc & ~state.keep_clear).sum() * state.grid.cell ** 2
        kept = (zc & state.keep_clear).sum() * state.grid.cell ** 2
        if stats["fit"]:
            return PlaceResult(False, reason=f"{entry.category} {w:.2f} x {d:.2f} m fits in zone {zone_id} only "
                                             f"without {clearance:.1f} m free in front")
        return PlaceResult(False, reason=f"no free spot in zone {zone_id} for {entry.category} {w:.2f} x {d:.2f} m "
                                         f"({free:.1f} m2 of the zone is still free; another {kept:.1f} m2 stays "
                                         f"clear in front of doors and along the main path)")
    kinds = {r.kind for r in relations} | {n[0].kind for n in needs}
    scores, mets, picks = [], [], []
    for gr in groups:
        total = np.zeros(len(gr.x0))
        ok = np.ones(len(gr.x0), dtype=bool)
        met = {}
        for rel in relations:
            s = _score_floor(state, gr, rel, zone_id)
            total += WEIGHTS[rel.kind] * s
            met[rel.kind] = s >= MET
        for rel in leaning:  # the rule's own wishes outrank the agent's hints (a wall it named)
            s = _score_floor(state, gr, rel, zone_id)
            total += LEAN_WEIGHT * WEIGHTS[rel.kind] * s
            met[rel.kind] = met.get(rel.kind, False) | (s >= MET)
        pick = []
        for need in needs:  # each need: the best of its alternatives
            alt = np.stack([_score_floor(state, gr, a, zone_id) for a in need])
            best = alt.max(axis=0)
            total += WEIGHTS[need[0].kind] * best
            ok &= best >= MET
            pick.append(alt.argmax(axis=0))
        if entry.needs_front and gr.front and not kinds & {"against_wall", "in_corner", "beside", "in_front_of"}:
            total += 1.0 * gr.wall[opposite(gr.front)]  # things with a front usually back onto a wall
        # Tidy: gather along walls and other furniture, keep away from doors.
        total += TIDY_TOUCH * np.max(np.stack(list(gr.touch.values())), axis=0)
        if "away_from_doors" not in kinds:
            total += TIDY_DOORS * _score_floor(state, gr, Relation(kind="away_from_doors"), zone_id)
        if at is not None:  # the spot asked for, or one close by
            off = np.hypot((gr.x0 + gr.x1) / 2 - at.x, (gr.y0 + gr.y1) / 2 - at.y)
            ok &= off <= AT_TOL_M
            total -= 100.0 * off
        scores.append(np.where(ok, total, -np.inf))
        mets.append(met)
        picks.append(pick)
    flat = np.concatenate(scores)
    if at is not None and not np.isfinite(flat).any():
        return at_fails
    if needs and not np.isfinite(flat).any():
        want = "; ".join(" or ".join(rel_text(a) for a in n) for n in needs)
        return PlaceResult(False, reason=f"{entry.category} in zone {zone_id}: no free spot that fits is {want}")
    owner = np.concatenate([np.full(len(s), i) for i, s in enumerate(scores)])
    index = np.concatenate([np.arange(len(s)) for s in scores])
    # GREEDY: walk the spots from the highest score down and commit the first that keeps every rule.
    order = [o for o in np.argsort(-flat, kind="stable") if np.isfinite(flat[o])]
    others = [p for p in state.placements.values() if not (p.parent is None and state.is_floor_level(p))]
    last_cut = None
    for o in order[: state.s.max_checked]:
        gi, k = owner[o], index[o]
        gr = groups[gi]
        cx, cy = (gr.x0[k] + gr.x1[k]) / 2, (gr.y0[k] + gr.y1[k]) / 2
        if any(math.hypot(cx - ax, cy - ay) < AVOID_M for ax, ay in avoid):
            continue
        met = [kind for kind, arr in mets[gi].items() if arr[k]]
        chosen = [need[picks[gi][j][k]] for j, need in enumerate(needs)]
        p = _floor_placement(state, entry, obj, zone_id, groups[gi], k, [*relations, *chosen],
                             met + [r.kind for r in chosen])
        if any(boxes_overlap(p, q) for q in others):
            continue
        trial = occ.copy()
        trial[state.rect_cells(p.rect_min, p.rect_max)] = True
        cut = access_problem(state, trial, [zone.space], p)
        if cut:
            last_cut = cut
            continue
        p = snap_to_walls(state, p, zone.space, keep_clear=occ | reserved | state.keep_clear)
        p.id = state.new_id()
        state.add(p)  # GREEDY: committed, no backtracking
        return PlaceResult(True, p, unmet=list(dict.fromkeys(r.kind for r in [*relations, *leaning] if r.kind not in met)))
    why = f"every spot that fits would break a rule: {last_cut}" if last_cut else \
        "every spot that fits overlaps a wall-mounted object"
    return PlaceResult(False, reason=f"{entry.category} in zone {zone_id}: {why}")


# ---- rows (place_pattern) ---------------------------------------------------------------------
AT_TOL_M = 0.25  # a pattern spot may move this far to find a legal one


@dataclass
class Spot:
    """Where one copy of a pattern goes: its centre, the axis its long side runs along, its front."""

    x: float
    y: float
    axis: int  # 0: the long side runs east-west, 1: north-south
    front: str | None

    def turned(self, gr: "_Group") -> bool:
        w, d = gr.rect[2] - gr.rect[0], gr.rect[3] - gr.rect[1]
        along = w >= d - 1e-6 if self.axis == 0 else d >= w - 1e-6
        return along and (self.front is None or gr.front in (self.front, None))


def pattern_spots(state: LayoutState, object_id: str, zone_id: str, count: int, aisle_m: float,
                  axis: int | None = None) -> tuple[list[list[Spot]], int]:
    """Rows of spots for `count` copies of an object in the zone: rows along the zone's longer side
    (or `axis`), `aisle_m` between rows and half that to the zone's edges, copies end to end, every
    front the same way; the block of rows and each row centred. (rows of spots, how many would fit)."""
    entry, obj = state.entry(object_id), state.objects[object_id]
    g = state.grid
    ii, jj = np.nonzero(state.zone_cells[zone_id] & (state.masks.labels > 0))
    if not len(ii):
        return [], 0
    lo = (g.x0 + ii.min() * g.cell, g.y0 + jj.min() * g.cell)
    hi = (g.x0 + (ii.max() + 1) * g.cell, g.y0 + (jj.max() + 1) * g.cell)
    span = (hi[0] - lo[0], hi[1] - lo[1])
    if axis is None:
        axis = 0 if span[0] >= span[1] else 1
    length, depth = max(obj.size_m[:2]), min(obj.size_m[:2])
    per_row = max(0, int((span[axis] - aisle_m) // length))
    rows_fit = max(0, int(span[1 - axis] // (depth + aisle_m)))
    fit = per_row * rows_fit
    if not fit:
        return [], 0
    rows = min(rows_fit, -(-count // per_row))
    n = min(count, fit)
    sizes = [n // rows + (i < n % rows) for i in range(rows)]
    front = (("+Y" if axis == 0 else "+X") if entry.needs_front else None)
    block = rows * depth + (rows - 1) * aisle_m
    start = (lo[1 - axis] + hi[1 - axis]) / 2 - block / 2 + depth / 2
    mid = (lo[axis] + hi[axis]) / 2
    out = []
    for r, k in enumerate(sizes):
        across = start + r * (depth + aisle_m)
        row = []
        for i in range(k):
            along = mid + (i - (k - 1) / 2) * length
            x, y = (along, across) if axis == 0 else (across, along)
            row.append(Spot(x, y, axis, front))
        out.append(row)
    return out, fit


def ceiling_spots(state: LayoutState, zone_id: str, count: int) -> tuple[list[tuple[float, float]], int, int]:
    """`count` points over the zone for ceiling lamps: the centres of an even grid of about square cells
    on the zone's bounding box, each moved to the zone's nearest cell. (points, columns, rows)."""
    g = state.grid
    ii, jj = np.nonzero(state.zone_cells[zone_id])
    if not len(ii) or count < 1:
        return [], 0, 0
    x0, y0 = g.x0 + ii.min() * g.cell, g.y0 + jj.min() * g.cell
    w, h = (ii.max() + 1 - ii.min()) * g.cell, (jj.max() + 1 - jj.min()) * g.cell
    cols = max(1, min(count, round(math.sqrt(count * w / h))))
    rows = math.ceil(count / cols)
    xs, ys = cell_center(g, ii, jj)
    out = []
    for r in range(rows):
        k = min(cols, count - r * cols)  # the last row may hold fewer, centred
        for c in range(k):
            px, py = x0 + w * (c + 0.5 + (cols - k) / 2) / cols, y0 + h * (r + 0.5) / rows
            n = int(np.argmin((xs - px) ** 2 + (ys - py) ** 2))
            out.append((float(xs[n]), float(ys[n])))
    return out, cols, rows


# ---- wall -------------------------------------------------------------------------------------
WALL_RULE_KINDS = {"above", "inside", "facing"}
OWN_SIDES = ("center", "left", "right")  # rule targets that are not kinds: `in_corner left` = back and its own left
AVOID_M = 0.5  # place_on_floor `avoid`: a spot this close to one tried before is skipped
LEAN_WEIGHT = 10.0  # a rule preference no spot meets still counts this many times an agent's relation
ABOVE_CLEAR_M = 0.02  # `above`: the object's bottom stays at least this far over its target's top
INSIDE_TOP_GAP = 0.1  # `inside`: by default the object's top stays this far under its target's top


def place_on_wall(state: LayoutState, object_id: str, zone_id: str, wall_id: str | None = None,
                  height_m: float | None = None, relations: list[Relation] = ()) -> PlaceResult:
    entry, obj, zone = _prepare(state, object_id, zone_id, ("wall",), "place_on_wall")
    space = state.spaces[zone.space]
    if wall_id and wall_id not in {w.id for w in space.walls}:
        raise LayoutError(f"wall {wall_id!r} is not a wall of {zone.space} (zone {zone_id})")
    above = next((r for r in relations if r.kind in ("above", "inside")), None)
    if above:
        _target(state, above)  # a bad id is the agent's mistake: say so
    rule = state.rule_for(entry)
    if rule and rule.top_m is not None and not (above and above.kind == "above"):  # the rule sets the height, whatever was asked
        height_m = rule.top_m - obj.size_m[2]
    hard, options = _rule_needs(state, entry, zone_id, WALL_RULE_KINDS)
    r = None
    for needs in [*(hard + o for o in options), hard]:
        # An `above` need is tried target by target; the agent's own `above` counts when no rule sets one.
        ups = next((n for n in needs if n[0].kind in ("above", "inside")), None) or ([above] if above else [None])
        facing = [n for n in needs if n[0].kind == "facing"]
        for up in ups:
            r = _wall_attempt(state, entry, obj, zone, space, wall_id, height_m, relations, up, facing)
            if r.ok:
                return r
    if hard:
        r.reason += f" (rule: {entry.category} must be {_rule_text(state, entry)})"
    return r


SIDE_ROOM_DEPTH_M = 0.5  # `centered` with distance_m: depth of the floor strip that must be free at each side
# (about a nightstand deep)


def _side_room(state: LayoutState, gr: _Group, zone_id: str, room_m: float) -> np.ndarray:
    """For an object backed onto a wall: 1 when the floor along the wall at both its sides is free for
    `room_m` (no furniture, no clearance kept for doors, paths or other fronts), MET with almost all
    of it free, 0 when one side is taken. A bed with room for a nightstand each side."""
    g = state.grid
    free = (state.zone_cells[zone_id] & (state.masks.labels > 0) & ~state.floor_occupancy() & ~state.masks.door
            & ~state.reserved_fronts() & ~state.keep_clear)
    ii = integral(free)
    cells = lambda v, o: np.floor((np.asarray(v) - o) / g.cell + 1e-6).astype(int)  # noqa: E731
    back = opposite(gr.front)
    s = SIDE_ROOM_DEPTH_M
    if back in ("+X", "-X"):
        a0, a1 = (gr.x0, gr.x0 + s) if back == "-X" else (gr.x1 - s, gr.x1)
        ends = [(gr.y0 - room_m, gr.y0), (gr.y1, gr.y1 + room_m)]
        boxes = [(a0, e0, a1, e1) for e0, e1 in ends]
    else:
        a0, a1 = (gr.y0, gr.y0 + s) if back == "-Y" else (gr.y1 - s, gr.y1)
        ends = [(gr.x0 - room_m, gr.x0), (gr.x1, gr.x1 + room_m)]
        boxes = [(e0, a0, e1, a1) for e0, e1 in ends]
    fracs = []
    for x0, y0, x1, y1 in boxes:
        i0, j0, i1, j1 = cells(x0, g.x0), cells(y0, g.y0), cells(x1, g.x0), cells(y1, g.y0)
        area = np.maximum((i1 - i0) * (j1 - j0), 1)
        fracs.append(box_sum(ii, i0, j0, i1, j1) / area)
    return np.clip(1 - (1 - np.minimum(*fracs)) * (1 - MET) / 0.05, 0, 1)  # MET at 95% free


def _inner_corner(state: LayoutState, zone_id: str, w, end: float, ax: int) -> bool:
    """Whether wall `w` meets, at `end` (along it), another wall of the space that runs into the room."""
    line, inward = w.start[ax], -DIR_VEC[OUTWARD[w.side]][ax]
    for v in state.spaces[state.zones[zone_id].space].walls:
        if v.side in (w.side, {"north": "south", "south": "north", "east": "west", "west": "east"}[w.side]):
            continue
        if abs(v.start[1 - ax] - end) > 0.2:
            continue
        a, b = sorted((v.start[ax], v.end[ax]))
        if (b - line if inward > 0 else line - a) > 0.2 and a - 0.2 <= line <= b + 0.2:
            return True
    return False


FACING_SIDE = 0.5  # `facing` a target with a front from its side (an L): not met, but better than behind it


def _across(t: Placement, front: str, cx, cy):
    """How well an object turned `front`, at (cx, cy), faces `t`, which has a front. Face to face (a
    TV across from a sofa): 1 while its centre stays within the middle half of t's width, MET with
    the centre at t's end, less beyond. From t's side (an L): FACING_SIDE. Behind t: 0."""
    if front == t.front:
        return 0.0
    if front != opposite(t.front):
        return FACING_SIDE
    ax = 0 if t.front in ("+Y", "-Y") else 1
    half = (t.rect_max[ax] - t.rect_min[ax]) / 2
    lateral = np.abs((cx, cy)[ax] - (t.rect_min[ax] + t.rect_max[ax]) / 2)
    return np.clip(1 - (1 - MET) * np.maximum(0, lateral - half / 2) / (half / 2), 0, 1)


SIGHT_MARGIN_M = 0.15  # `facing` a frontless target: this far past its edge the line of sight scores MET


def _in_sight(t: Placement, front: str, cx, cy):
    """1 while the line straight out of the object's front crosses target `t`, falling to MET at
    SIGHT_MARGIN_M past its edge: a chair at a table's side, not at its corner."""
    fx, fy = DIR_VEC[front]
    tcx, tcy = (t.rect_min[0] + t.rect_max[0]) / 2, (t.rect_min[1] + t.rect_max[1]) / 2
    half = (t.rect_max[1] - t.rect_min[1]) / 2 if fx else (t.rect_max[0] - t.rect_min[0]) / 2
    lateral = np.abs((cx - tcx) * fy - (cy - tcy) * fx)
    return np.clip(1 - (1 - MET) * np.maximum(0, lateral - half) / SIGHT_MARGIN_M, 0, 1)


def _facing_score(front: str, cx: float, cy: float, t: Placement) -> float:
    vx, vy = (t.rect_min[0] + t.rect_max[0]) / 2 - cx, (t.rect_min[1] + t.rect_max[1]) / 2 - cy
    fx, fy = DIR_VEC[front]
    own = max(0.0, (fx * vx + fy * vy) / (math.hypot(vx, vy) + 1e-9))
    return min(own, float(_across(t, front, cx, cy))) if t.front else own


def _fronts_hit(state: LayoutState, cells) -> list[Placement]:
    """The placed objects whose kept front clearance covers `cells`."""
    out = []
    for q in state.placements.values():
        if state.reserved_fronts(set(state.placements) - {q.id})[cells].any():
            out.append(q)
    return out


THIN_WALL_M = 0.2  # a wall object standing out less than this (a picture, a sconce, a hook) never blocks the robot


def _in_zone(state: LayoutState, zone_id: str, lo, hi, ax: int, side: str) -> bool:
    """The floor along the wall under [lo, hi] is mostly in the zone. It is read at least a cell deep
    into the room: a thin object (a 4 mm mirror) would else read only the cells of the wall line."""
    lo, hi, d = list(lo), list(hi), state.grid.cell
    if hi[1 - ax] - lo[1 - ax] < d:
        if side in ("north", "east"):  # the room lies below the wall line
            lo[1 - ax] = hi[1 - ax] - d
        else:
            hi[1 - ax] = lo[1 - ax] + d
    zc = state.zone_cells[zone_id][state.rect_cells(lo, hi)]
    return bool(zc.size) and zc.mean() >= 0.5


def _wall_attempt(state, entry, obj, zone, space, wall_id, height_m, relations, above, facing) -> PlaceResult:
    zone_id = zone.id
    target = state.placements[above.target] if above else None
    floor = state.floor_z()
    occ = state.floor_occupancy()
    reserved = state.reserved_fronts()
    fronted = {}  # walls where a spot was refused for standing in front of another object
    rule = state.rule_for(entry)
    spacing = rule.spacing_m if rule else None
    kin = [q for q in state.placements.values() if spacing and q.mount == "wall"
           and state.rule_for(state.catalog.get(q.object_id)) is rule]
    # GREEDY: the best-scoring legal spot over all walls is committed; nothing is reconsidered later.
    best, best_score, rejected = None, -math.inf, {}
    for w in space.walls:
        if wall_id and w.id != wall_id:
            continue
        inward = SIDE_INWARD[w.side]
        ax = 0 if w.side in ("north", "south") else 1  # axis along the wall
        if entry.front:
            yaws = [yaw_to_face(entry.front, inward)]
        else:  # unknown front: the thinner way round goes against the wall
            yaws = sorted((0, 90), key=lambda y: (lambda r: r[3 - ax] - r[1 - ax])(rotated_rect(obj.bbox_min, obj.bbox_max, y)))[:1]
        yaw = yaws[0]
        rect = rotated_rect(obj.bbox_min, obj.bbox_max, yaw)
        length, depth = rect[2 + ax] - rect[ax], rect[3 - ax] - rect[1 - ax]
        s0, s1 = sorted((w.start[ax], w.end[ax]))
        if length > s1 - s0 + 1e-6:
            rejected[w.id] = f"{w.id} is {s1 - s0:.2f} m long, the object needs {length:.2f} m"
            continue
        line = w.start[1 - ax]
        n0 = line - depth if w.side in ("north", "east") else line  # depth runs into the room
        inside = target is not None and above.kind == "inside"
        if target is not None:
            tc = (target.rect_min[ax] + target.rect_max[ax]) / 2
            back = target.rect_max[1 - ax] if w.side in ("north", "east") else target.rect_min[1 - ax]
            if abs(back - line) > 0.3:
                rejected[w.id] = f"{target.id} does not stand against {w.id}"
                continue
            if inside:
                # In the target's hollow (a shower in its enclosure): on any wall it stands against,
                # within its width and depth, the top a little under its top unless a height is asked.
                top = target.z_base + target.height_m
                z_base = floor + height_m if height_m is not None else top - obj.size_m[2] - INSIDE_TOP_GAP
                z_base = max(floor, min(z_base, top - obj.size_m[2]))
                if z_base < target.z_base - 1e-6 or depth > target.rect_max[1 - ax] - target.rect_min[1 - ax] + 1e-6:
                    rejected[w.id] = f"it does not fit inside {target.id} ({target.category})"
                    continue
                starts = list(np.arange(target.rect_min[ax], target.rect_max[ax] - length + 1e-6, state.grid.cell))
                starts.sort(key=lambda t: abs(t + length / 2 - tc))
                if not starts:
                    rejected[w.id] = f"it is wider than {target.id} ({target.category}) along {w.id}"
                    continue
            else:
                # The gap counts from the surface things stand on (a vanity's basin top), still clear
                # of anything higher at the back (its splashback).
                gap = above.distance_m if above.distance_m is not None else state.s.above_gap_m
                te = state.catalog.get(target.object_id)
                surface = target.z_base + te.top_height_m if te and te.top_height_m else target.z_base + target.height_m
                z_base = max(surface + gap, target.z_base + target.height_m + ABOVE_CLEAR_M)
                if target.front is not None and target.front != inward:  # e.g. a corner cabinet's side wall
                    rejected[w.id] = f"{target.id} faces {target.front}, not away from {w.id}"
                    continue
                starts = [tc - length / 2]
            # The target may stand flush in a corner, past the grid edge where the segment ends.
            s0, s1 = s0 - SNAP_REACH, s1 + SNAP_REACH
        else:
            z_base = floor + (height_m if height_m is not None else state.s.wall_height_m)
            starts = list(np.arange(s0, s1 - length + 1e-6, state.grid.cell))
            mid = (s0 + s1) / 2
            starts.sort(key=lambda t: abs(t + length / 2 - mid))
        reach, what = state.wall_reach()
        if z_base + obj.size_m[2] > floor + reach + 1e-6:
            rejected[w.id] = (f"above {target.id} ({target.category}) " if target is not None else "there ") + \
                f"its top would be at {z_base - floor + obj.size_m[2]:.2f} m, over the {reach:.2f} m {what}"
            continue
        for t in starts:
            if t < s0 - 1e-6 or t + length > s1 + 1e-6:
                rejected[w.id] = f"centred on {target.id if target else 'the wall'} it would run past the end of {w.id}"
                continue
            lo = [0.0, 0.0]
            hi = [0.0, 0.0]
            lo[ax], hi[ax] = t, t + length
            lo[1 - ax], hi[1 - ax] = n0, n0 + depth
            cells = state.rect_cells(lo, hi)
            if not _in_zone(state, zone_id, lo, hi, ax, w.side):
                rejected[w.id] = f"that part of {w.id} is outside zone {zone_id}"
                continue
            clash = None
            for oid in w.openings:
                o = state.openings[oid]
                o0, o1 = o.center[ax] - o.width_m / 2, o.center[ax] + o.width_m / 2
                if min(o1, t + length) - max(o0, t) <= 0:
                    continue
                if o.kind == "door" and z_base < floor + state.s.door_clear_height_m:
                    clash = f"door {oid}"
                if o.kind == "window" and o.sill_m is not None and \
                        z_base < floor + o.top_m and z_base + obj.size_m[2] > floor + o.sill_m:
                    clash = f"window {oid}"
            if clash:
                rejected[w.id] = f"it would cover {clash}"
                continue
            rx0, ry0, rx1, ry1 = rect
            ox, oy = lo[0] - rx0, lo[1] - ry0
            p = Placement(id="", object_id=entry.id, category=entry.category, zone=zone_id, mount="wall",
                          position=(round(ox, 4), round(oy, 4), round(z_base - obj.bbox_min[2], 4)), yaw_deg=yaw,
                          z_base=round(z_base, 4), rect_min=(round(lo[0], 4), round(lo[1], 4)),
                          rect_max=(round(hi[0], 4), round(hi[1], 4)), height_m=obj.size_m[2],
                          front=inward, relations=list(relations), parent=target.id if inside else None)
            if any(boxes_overlap(p, q) for q in state.placements.values()):
                rejected[w.id] = "it would overlap another object"
                continue
            near = [q for q in kin if math.hypot(max(q.rect_min[0] - hi[0], lo[0] - q.rect_max[0], 0),
                                                 max(q.rect_min[1] - hi[1], lo[1] - q.rect_max[1], 0)) < spacing]
            if near:
                rejected[w.id] = (f"it would be within {spacing:.2f} m of " + ", ".join(f"{q.id}" for q in near)
                                  + f" ({rule.kind}s are spread apart)")
                continue
            if inside:
                pass  # the target's own floor
            elif z_base < floor + state.s.floor_level_m and (occ[cells].any() or state.masks.door[cells].any()):
                rejected[w.id] = "the floor below is taken"
                continue
            blocks = not inside and z_base < floor + state.s.robot_height_m and depth >= THIN_WALL_M
            if blocks and state.keep_clear[cells].any():
                rejected[w.id] = "the floor below stays clear in front of a door or along the main path"
                continue
            if blocks and reserved[cells].any():
                # Under robot height it blocks the robot as a floor object does: not the room kept in front of others.
                fronted[w.id] = rejected[w.id] = "it would stand in front of " + ", ".join(
                    f"{q.id} ({q.category})" for q in _fronts_hit(state, cells))
                continue
            cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
            looks = [max(((_facing_score(inward, cx, cy, state.placements[a.target]), a) for a in need),
                         key=lambda fa: fa[0]) for need in facing]
            if any(f < MET for f, _ in looks):
                rejected[w.id] = "from there it would not face " + " or ".join(
                    state.placements[a.target].category for n in facing for a in n[:1])
                break  # every spot on this wall faces the same way
            p.relations = [*relations, *([above] if above and above not in relations else []), *(a for _, a in looks)]
            p.satisfied = ([above.kind] if target is not None else []) + ["facing"] * bool(looks)
            score = -abs(t + length / 2 - (s0 + s1) / 2) / max(s1 - s0, 1e-6) + WEIGHTS["facing"] * sum(f for f, _ in looks)
            if score > best_score:
                best, best_score = p, score
            break  # starts are in order of preference: the first that works is this wall's best
    if best is None:
        detail = "; ".join({**rejected, **fronted}.values()) or "no wall of this zone can hold it"
        return PlaceResult(False, reason=f"{entry.category} on a wall of zone {zone_id}: {detail}")
    back = opposite(best.front)
    best = snap_to_walls(state, best, zone.space, sides=(back,))
    best.id = state.new_id()
    state.add(best)  # GREEDY: committed, no backtracking
    return PlaceResult(True, best)


# ---- curtains ---------------------------------------------------------------------------------
CURTAIN_CATEGORIES = {"curtain", "curtain_left", "curtain_right"}
CURTAIN_TOP_ABOVE = 0.05  # the curtain's top edge at least this far above the window's top
CURTAIN_RAISE = 0.15  # a curtain too short to stand on the floor hangs with its top this far above the window
CURTAIN_FLOOR_GAP = 0.01  # a floor-length curtain stops this far above the floor, never in it
CURTAIN_OVERLAP = 0.3  # a side panel reaches this share of its width into the window ...
CURTAIN_OVERLAP_MIN = 0.1  # ... at least this much (m), and at most half the window
LEFT_OF = {"+Y": "-X", "+X": "+Y", "-Y": "+X", "-X": "-Y"}  # facing that way, your left is ...


def is_curtain(entry: CatalogEntry) -> bool:
    return entry.category in CURTAIN_CATEGORIES


def curtain_side(entry: CatalogEntry) -> str:
    """'left' or 'right' for a single panel, 'pair' for a set that covers both sides. Read from the
    category (curtain_left) or, failing that, from the id or description (curtain_left_002)."""
    for side in ("left", "right"):
        if entry.category == f"curtain_{side}":
            return side
    words = set(re.split(r"[^a-z]+", f"{entry.id.rsplit('/', 1)[-1]} {entry.description}".lower()))
    return next((s for s in ("left", "right") if s in words), "pair")


def place_curtain(state: LayoutState, object_id: str, zone_id: str, window_id: str) -> PlaceResult:
    """Hang a curtain at a window of the zone.

    Height: the top edge is above the window's top and below the wall reach; the bottom stands just above
    the floor (floor-length) or, for a short curtain, hangs from just above the window and must still
    reach below the sill. Across: a pair is centred on the window and at least as wide as it, so it
    can close without a gap; a left or right panel (as seen from the room, facing the window) reaches
    into the window past its edge, so no wall shows between panel and glass, and drapes outside it.
    """
    entry, obj, zone = _prepare(state, object_id, zone_id, ("wall",), "place_curtain")
    if not is_curtain(entry):
        raise LayoutError(f"{object_id} is a {entry.category}, not a curtain; use place_on_wall")
    space = state.spaces[zone.space]
    windows = [oid for w in space.walls for oid in w.openings if state.openings[oid].kind == "window"]
    o = state.openings.get(window_id)
    if o is None or o.kind != "window" or window_id not in windows:
        raise LayoutError(f"{window_id!r} is not a window of zone {zone_id}; its windows: {', '.join(windows) or 'none'}")
    wall = next(w for w in space.walls if window_id in w.openings)
    side = curtain_side(entry)
    fail = lambda why: PlaceResult(False, reason=f"{entry.category} at window {window_id}: {why}")  # noqa: E731

    # Height
    floor = state.floor_z()
    reach, what = state.wall_reach()
    ceiling = floor + reach  # a curtain hangs no higher than other wall objects, however high the ceiling
    h = obj.size_m[2]
    win_top = floor + o.top_m if o.top_m is not None else None
    sill = floor + o.sill_m if o.sill_m is not None else None
    z_base = floor + CURTAIN_FLOOR_GAP
    if z_base + h > ceiling + 1e-6:
        room = f"the room only {reach:.2f} m" if what == "ceiling" else f"curtains hang at most {reach:.2f} m high"
        return fail(f"it is {h:.2f} m tall and {room}; choose a shorter one")
    if win_top is not None and z_base + h < win_top + CURTAIN_TOP_ABOVE:
        top = min(win_top + CURTAIN_RAISE, ceiling)
        z_base = top - h
        if sill is not None and z_base > sill:
            return fail(f"it is {h:.2f} m tall and would not reach from above the window down past its sill; "
                        f"it needs at least {top - sill:.2f} m")

    # Across
    inward = SIDE_INWARD[wall.side]
    ax = 0 if wall.side in ("north", "south") else 1  # axis along the wall
    if entry.front:
        yaw = yaw_to_face(entry.front, inward)
    else:  # unknown front: the thinner way round goes against the wall
        yaw = min((0, 90), key=lambda y: (lambda r: r[3 - ax] - r[1 - ax])(rotated_rect(obj.bbox_min, obj.bbox_max, y)))
    rect = rotated_rect(obj.bbox_min, obj.bbox_max, yaw)
    length, depth = rect[2 + ax] - rect[ax], rect[3 - ax] - rect[1 - ax]
    s0, s1 = sorted((wall.start[ax], wall.end[ax]))
    s0, s1 = s0 - SNAP_REACH, s1 + SNAP_REACH  # curtains may run into the corner, past the grid edge
    o0, o1 = o.center[ax] - o.width_m / 2, o.center[ax] + o.width_m / 2
    # One curtain per window: a centred set, or a single left or right panel (two odd panels look mismatched).
    hung = next((q for q in state.placements.values()
                 if q.mount == "wall" and q.front == inward and q.category.startswith("curtain")
                 and min(q.rect_max[ax], o1) - max(q.rect_min[ax], o0) > 0), None)
    if hung:
        return fail(f"it already has a curtain, {hung.id} ({hung.category}); one per window")
    if length > s1 - s0 + 1e-6:
        return fail(f"it is {length:.2f} m wide and wall {wall.id} only {s1 - s0:.2f} m")
    if side == "pair":
        if length < o.width_m - 1e-6:
            return fail(f"it is {length:.2f} m wide, narrower than the {o.width_m:.2f} m window, and would leave "
                        f"it uncovered; choose one at least that wide, or a left and a right panel")
        t = min(max(o.center[ax] - length / 2, s0), s1 - length)  # centred, moved along if a wall end is near
        if t > o0 + 1e-6 or t + length < o1 - 1e-6:
            return fail(f"wall {wall.id} has no room to centre it over the window")
    else:
        sign = 1 if LEFT_OF[OUTWARD[wall.side]][0] == "+" else -1  # along-wall direction of the viewer's left
        if side == "right":
            sign = -sign
        edge = o.center[ax] + sign * o.width_m / 2  # the window edge on that side
        overlap = min(max(CURTAIN_OVERLAP * length, CURTAIN_OVERLAP_MIN), o.width_m / 2, length)
        inner = edge - sign * overlap
        outer = inner + sign * length
        if not s0 - 1e-6 <= outer <= s1 + 1e-6:  # the wall ends beside the window: reach further in
            outer = min(max(outer, s0), s1)
            inner = outer - sign * length
            if sign * (edge - inner) > o.width_m / 2 + 1e-6:
                return fail(f"there is not enough wall on the {side} of the window for a {length:.2f} m panel")
        t = min(inner, outer)

    line = wall.start[1 - ax]
    n0 = line - depth if wall.side in ("north", "east") else line  # depth runs into the room
    lo, hi = [0.0, 0.0], [0.0, 0.0]
    lo[ax], hi[ax] = t, t + length
    lo[1 - ax], hi[1 - ax] = n0, n0 + depth
    cells = state.rect_cells(lo, hi)
    if not _in_zone(state, zone_id, lo, hi, ax, wall.side):
        return fail(f"that part of {wall.id} is outside zone {zone_id}")
    for oid in wall.openings:
        d = state.openings[oid]
        if d.kind == "door" and min(d.center[ax] + d.width_m / 2, t + length) - max(d.center[ax] - d.width_m / 2, t) > 0:
            return fail(f"it would hang across door {oid}")
    rx0, ry0 = rect[0], rect[1]
    p = Placement(id="", object_id=entry.id, category=entry.category, zone=zone_id, mount="wall",
                  position=(round(lo[0] - rx0, 4), round(lo[1] - ry0, 4), round(z_base - obj.bbox_min[2], 4)),
                  yaw_deg=yaw, z_base=round(z_base, 4), rect_min=(round(lo[0], 4), round(lo[1], 4)),
                  rect_max=(round(hi[0], 4), round(hi[1], 4)), height_m=h, front=inward)
    clash = next((q for q in state.placements.values() if boxes_overlap(p, q)), None)
    if clash:
        return fail(f"it would overlap {clash.id} ({clash.category})")
    if z_base < floor + state.s.floor_level_m:
        if state.floor_occupancy()[cells].any() or state.masks.door[cells].any():
            return fail("the floor below is taken")
    p = snap_to_walls(state, p, zone.space, sides=(opposite(inward),))
    p.id = state.new_id()
    state.add(p)  # GREEDY: committed, no backtracking
    return PlaceResult(True, p)


def place_on_ceiling(state: LayoutState, object_id: str, zone_id: str, relations: list[Relation] = (),
                     at: tuple[float, float] | None = None) -> PlaceResult:
    """Hang a ceiling object (a lamp) with its top at the ceiling, centred over the placement that relation
    `above` names, else over `at` (a grid of lamps, place_pattern), else over the middle of the zone. Its
    bottom stays at the robot's height or higher, so it never blocks the robot and takes no floor."""
    entry, obj, zone = _prepare(state, object_id, zone_id, ("ceiling",), "place_on_ceiling")
    fail = lambda why: PlaceResult(False, reason=f"{entry.category} in zone {zone_id}: {why}")  # noqa: E731
    ceiling, robot, h = state.summary.ceiling_height_m, state.s.robot_height_m, obj.size_m[2]
    if not ceiling:
        return fail("the scene has no ceiling")
    if ceiling - h < robot - 1e-6:
        return fail(f"it is {h:.2f} m tall and would hang down to {ceiling - h:.2f} m, below the robot's "
                    f"{robot:.2f} m; choose one at most {ceiling - robot:.2f} m tall (max_height_m)")
    above = next((r for r in relations if r.kind == "above"), None)
    target = _target(state, above) if above else None
    if target is not None:
        if state.zones[target.zone].space != zone.space:
            raise LayoutError(f"{target.id} is in another space")
        cx, cy = (target.rect_min[0] + target.rect_max[0]) / 2, (target.rect_min[1] + target.rect_max[1]) / 2
    elif at is not None:
        cx, cy = at
    else:  # the middle of the zone; for an L-shaped one, its cell nearest to that
        cells = state.zone_cells[zone_id]
        cx, cy = state.zone_centroid(zone_id)
        ii, jj = np.nonzero(cells)
        xs, ys = cell_center(state.grid, ii, jj)
        k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        cx, cy = float(xs[k]), float(ys[k])
    rx0, ry0, rx1, ry1 = rotated_rect(obj.bbox_min, obj.bbox_max, 0)
    lo = (cx - (rx1 - rx0) / 2, cy - (ry1 - ry0) / 2)
    hi = (lo[0] + rx1 - rx0, lo[1] + ry1 - ry0)
    inside = (state.masks.labels == int(zone.space[1:]))[state.rect_cells(lo, hi)]
    if not inside.size or not inside.all():
        return fail("it would reach past the walls there")
    z_base = state.floor_z() + ceiling - h
    p = Placement(id="", object_id=entry.id, category=entry.category, zone=zone_id, mount="ceiling",
                  position=(round(lo[0] - rx0, 4), round(lo[1] - ry0, 4), round(z_base - obj.bbox_min[2], 4)),
                  yaw_deg=0, z_base=round(z_base, 4), rect_min=(round(lo[0], 4), round(lo[1], 4)),
                  rect_max=(round(hi[0], 4), round(hi[1], 4)), height_m=h, relations=list(relations),
                  satisfied=["above"] if target is not None else [])
    clash = next((q for q in state.placements.values() if boxes_overlap(p, q)), None)
    if clash:
        return fail(f"it would overlap {clash.id} ({clash.category})")
    p.id = state.new_id()
    state.add(p)  # GREEDY: committed, no backtracking
    return PlaceResult(True, p)


# ---- flush against walls ----------------------------------------------------------------------
def _side_shift(state: LayoutState, space_id: str, rmin, rmax, direction: str) -> float:
    """How far the side of box [rmin, rmax] facing `direction` can move to the wall surface; 0 if not at a wall."""
    ax = 0 if direction in ("+X", "-X") else 1
    sign = 1 if direction[0] == "+" else -1
    edge = rmax[ax] if sign > 0 else rmin[ax]
    lo, hi = rmin[1 - ax], rmax[1 - ax]
    best = None
    for w in state.spaces[space_id].walls:
        if OUTWARD[w.side] != direction:
            continue
        line = w.start[ax]
        if abs(edge - line) > SNAP_REACH:
            continue
        w0, w1 = sorted((w.start[1 - ax], w.end[1 - ax]))
        if min(hi, w1) - max(lo, w0) < 0.5 * (hi - lo):
            continue
        target = w.face - sign * SNAP_GAP if w.face is not None else line  # unmeasured: the grid edge
        shift = (target - edge) * sign  # > 0: towards the wall
        if best is None or shift < best:  # the nearest surface wins
            best = shift
    if best is None or best <= 0.002 or best > SNAP_MAX:
        return 0.0
    return best


def _moved(p: Placement, dx: float, dy: float) -> Placement:
    q = p.model_copy(deep=True)
    q.position = (round(p.position[0] + dx, 4), round(p.position[1] + dy, 4), p.position[2])
    q.rect_min = (round(p.rect_min[0] + dx, 4), round(p.rect_min[1] + dy, 4))
    q.rect_max = (round(p.rect_max[0] + dx, 4), round(p.rect_max[1] + dy, 4))
    return q


def snap_to_walls(state: LayoutState, p: Placement, space_id: str, sides=("+X", "-X", "+Y", "-Y"),
                  keep_clear: np.ndarray | None = None) -> Placement:
    """`p` pushed back against the wall surfaces its sides are at; unchanged if that would clash.

    `keep_clear`: floor cells the move must not newly cover (other objects, their front clearance).
    """
    shift = {d: _side_shift(state, space_id, p.rect_min, p.rect_max, d) for d in sides}
    dx = shift.get("+X", 0) - shift.get("-X", 0) if not (shift.get("+X") and shift.get("-X")) else 0.0
    dy = shift.get("+Y", 0) - shift.get("-Y", 0) if not (shift.get("+Y") and shift.get("-Y")) else 0.0
    if not dx and not dy:
        return p
    q = _moved(p, dx, dy)
    others = [o for o in state.placements.values() if o.id != p.id]
    if any(boxes_overlap(q, o) for o in others):
        return p
    if q.mount != "wall" or q.z_base < state.floor_z() + state.s.floor_level_m:
        added = np.zeros(state.grid.shape, dtype=bool)
        added[state.rect_cells(q.rect_min, q.rect_max)] = True
        added[state.rect_cells(p.rect_min, p.rect_max)] = False
        clear = state.masks.door if keep_clear is None else state.masks.door | keep_clear
        if (added & clear).any():
            return p
    return q


# ---- on another object ------------------------------------------------------------------------
COVERED_ABOVE = 0.3  # a higher surface over at least this share of a lower one makes it an inner shelf


def _covers(upper, lower) -> float:
    """Share of `lower`'s box that `upper`'s box covers from above. A bed's headboard top only grazes
    the mattress (a few percent); a bookcase shelf covers the one below almost fully."""
    w = min(upper.max_xy[0], lower.max_xy[0]) - max(upper.min_xy[0], lower.min_xy[0])
    d = min(upper.max_xy[1], lower.max_xy[1]) - max(upper.min_xy[1], lower.min_xy[1])
    area = (lower.max_xy[0] - lower.min_xy[0]) * (lower.max_xy[1] - lower.min_xy[1])
    return max(w, 0) * max(d, 0) / area if area > 0 else 0.0


def _toward_middle(parent: Placement, x: float, y: float) -> str | None:
    """The side direction (a quarter turn from the parent's front) pointing from (x, y) toward the
    parent's middle, when (x, y) lies well off it (an L's arm); else None."""
    mx, my = (parent.rect_min[0] + parent.rect_max[0]) / 2, (parent.rect_min[1] + parent.rect_max[1]) / 2
    fx, fy = DIR_VEC[parent.front]
    ax = 0 if fx == 0 else 1  # the axis across the front
    off = (mx - x) if ax == 0 else (my - y)
    if abs(off) < (parent.rect_max[ax] - parent.rect_min[ax]) / 4:
        return None
    return ("+X" if off > 0 else "-X") if ax == 0 else ("+Y" if off > 0 else "-Y")


def place_on_object(state: LayoutState, object_id: str, parent_id: str,
                    relations: list[Relation] = (), inside: bool = False) -> PlaceResult:
    """Put an object on `parent`. Only open top surfaces are used unless `inside` allows shelves
    and compartments with something above them."""
    if parent_id not in state.placements:
        raise LayoutError(f"no placement {parent_id!r}")
    parent = state.placements[parent_id]
    entry, obj, zone = _prepare(state, object_id, parent.zone, ("on_surface", "floor"), "place_on_object")
    rule = state.rule_for(entry)
    if rule and rule.on and not any(state.rules.is_kind(state.catalog.get(parent.object_id), k) for k in rule.on):
        raise LayoutError(f"{entry.category} ({rule.kind}) goes only on {' or '.join(rule.on)}; "
                          f"{parent_id} is a {parent.category}")
    holds = state.rules.may_hold(state.catalog.get(parent.object_id), entry) if state.rules else []
    if holds:
        raise LayoutError(f"{parent_id} ({parent.category}) holds only {' or '.join(holds)}; "
                          f"put the {entry.category} on other furniture")
    pobj = state.objects[parent.object_id]
    if not pobj.support_surfaces:
        return PlaceResult(False, reason=f"{parent.category} ({parent_id}) has no surface to put things on")
    near = next((r for r in relations if r.kind == "near" and r.target in state.placements), None)
    margin = state.s.surface_margin_m
    surfaces = sorted(pobj.support_surfaces, key=lambda s: -s.area_m2)
    fronted = bool(entry.needs_front and entry.front and parent.front)
    if fronted:
        yaws = [yaw_to_face(entry.front, parent.front)]
    else:
        yaws = [0, 90]
    reasons = []
    # Something with a front faces the way its furniture faces. Only where that fits nowhere, it turns
    # a quarter toward the middle of the furniture: on the arm of an L, it looks into the L.
    for s, turn in [(s, False) for s in surfaces] + ([(s, True) for s in surfaces] if fronted else []):
        sx0, sy0, sx1, sy1 = rotated_rect((*s.min_xy, 0), (*s.max_xy, 0), parent.yaw_deg)
        sx0, sx1 = sx0 + parent.position[0] + margin, sx1 + parent.position[0] - margin
        sy0, sy1 = sy0 + parent.position[1] + margin, sy1 + parent.position[1] - margin
        if turn:
            side = _toward_middle(parent, (sx0 + sx1) / 2, (sy0 + sy1) / 2)
            if side is None:
                continue
            yaws = [yaw_to_face(entry.front, side)]
        z_base = parent.z_base + s.height_m
        above = [o.height_m for o in pobj.support_surfaces
                 if o.height_m > s.height_m + 0.05 and _covers(o, s) >= COVERED_ABOVE]
        headroom = min(above) - s.height_m if above else math.inf
        if above and not inside:
            reasons.append("inner shelves were skipped (inside=true allows them)")
            continue
        if obj.size_m[2] > headroom - 0.01:
            reasons.append(f"only {headroom:.2f} m above the {s.height_m:.2f} m surface")
            continue
        siblings = [p for p in state.placements.values() if p.parent == parent_id and abs(p.z_base - z_base) < 0.02]
        cap = max(state.s.surface_items_min, math.ceil(s.area_m2 * state.s.surface_items_per_m2))
        if len(siblings) >= cap:  # a few things per surface, not a shop display
            reasons.append(f"the {s.height_m:.2f} m surface is full ({len(siblings)} things, at most {cap} on "
                           f"{s.area_m2:.2f} m2): put it on other furniture, or leave it")
            continue
        for yaw in yaws:
            rx0, ry0, rx1, ry1 = rotated_rect(obj.bbox_min, obj.bbox_max, yaw)
            w, d = rx1 - rx0, ry1 - ry0
            if w > sx1 - sx0 or d > sy1 - sy0:
                reasons.append(f"{w:.2f} x {d:.2f} m does not fit the {sx1 - sx0:.2f} x {sy1 - sy0:.2f} m surface")
                continue
            xs = np.arange(sx0, sx1 - w + 1e-6, 0.02)
            ys = np.arange(sy0, sy1 - d + 1e-6, 0.02)
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            X, Y = X.ravel(), Y.ravel()
            ok = np.ones(len(X), dtype=bool)
            for q in siblings:
                ok &= ~((X < q.rect_max[0]) & (X + w > q.rect_min[0]) & (Y < q.rect_max[1]) & (Y + d > q.rect_min[1]))
            if not ok.any():
                reasons.append(f"the {s.height_m:.2f} m surface has no room left "
                               f"({', '.join(q.id for q in siblings)} already there)")
                continue
            X, Y = X[ok], Y[ok]
            cx, cy = X + w / 2, Y + d / 2
            if near:
                t = state.placements[near.target]
                score = -np.hypot(cx - (t.rect_min[0] + t.rect_max[0]) / 2, cy - (t.rect_min[1] + t.rect_max[1]) / 2)
            elif siblings:  # spread things out
                score = np.min([np.hypot(cx - (q.rect_min[0] + q.rect_max[0]) / 2, cy - (q.rect_min[1] + q.rect_max[1]) / 2)
                                for q in siblings], axis=0)
            else:
                score = -np.hypot(cx - (sx0 + sx1) / 2, cy - (sy0 + sy1) / 2)
            # GREEDY: the first spot in score order that overlaps nothing is committed.
            for k in np.argsort(-score, kind="stable")[: state.s.max_checked]:
                p = Placement(id="", object_id=entry.id, category=entry.category, zone=parent.zone, mount=entry.mount,
                              position=(round(X[k] - rx0, 4), round(Y[k] - ry0, 4), round(z_base - obj.bbox_min[2], 4)),
                              yaw_deg=yaw, z_base=round(z_base, 4), rect_min=(round(X[k], 4), round(Y[k], 4)),
                              rect_max=(round(X[k] + w, 4), round(Y[k] + d, 4)), height_m=obj.size_m[2],
                              front=rotate(entry.front, yaw) if entry.needs_front else None, parent=parent_id,
                              relations=list(relations), satisfied=["near"] if near else [])
                if any(boxes_overlap(p, q) for q in state.placements.values() if q.id != parent_id):
                    continue
                p.id = state.new_id()
                state.add(p)
                return PlaceResult(True, p)
            reasons.append("every spot hits something above")
    return PlaceResult(False, reason=f"{entry.category} on {parent.category} ({parent_id}): "
                                     + ("; ".join(dict.fromkeys(reasons)) or "no surface fits"))
