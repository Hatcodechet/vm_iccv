"""A floor plan from a prompt: Qwen states the room program, the code lays it out and checks it.

Qwen gives no coordinates (a 27B model could not make rooms touch): only rooms with a type and an
area, which rooms connect (a door, or an open wall, or a door to 'outside'), and which rooms want a
window. `solver.solve` places the rooms as rectangles; `resolve_plan` checks the rectangles, finds
the wall two rooms share or a room's outside wall, and places each opening there, away from corners
and from other openings. When the program cannot be laid out, Qwen is asked again, in a fresh call
that carries only the request, its program and the problems. Nothing of this phase goes further
than the files it writes.

The result is the rooms.json dict: `rooms` (name, room_type, polygon), which the scene reading
turns into designed areas (scene/rooms.py), plus the resolved doors and windows.

Room types (names, sizes, minimum sides, halls, connection notes) come from the domain packs
(core/domains.py), not from this code.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from shapely import union_all
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import linemerge

from spatial_variety.agent.llm import ChatModel
from spatial_variety.agent.trace import Trace
from spatial_variety.core.domains import Domains, load_domains

SIDES = ["north", "east", "south", "west"]
SNAP = 0.05
JAMB = 0.05  # each side of a doorway, along the wall: the hole is the clear width plus two jambs
CORNER_GAP = 0.15  # an opening stays this far from the ends of its wall and from other openings
PROMPT = Path(__file__).parent / "prompt.md"
MAX_ROOM_M2 = 80.0  # largest room, or twice its type's ordinary largest when that is more (a warehouse)


@dataclass
class PlanSettings:
    wall_height_m: float = 3.5  # the ceiling
    wall_thickness_m: float = 0.15
    door_width_m: float = 1.2      # clear passage; the frame's jambs stand outside it
    entrance_width_m: float = 1.2
    door_height_m: float = 2.1
    window_width_m: float = 1.2
    window_sill_m: float = 0.9
    window_height_m: float = 1.3
    min_room_side_m: float = 1.0
    min_room_m2: float = 1.5
    attempts: int = 4
    domains: Domains = field(default_factory=load_domains)  # room types of every domain pack

    @classmethod
    def from_config(cls, config: dict) -> "PlanSettings":
        known = set(cls.__dataclass_fields__) - {"domains"}
        return cls(**{k: v for k, v in config.get("floorplan", {}).items() if k in known},
                   domains=load_domains(config))


def _snap(v) -> float:
    return round(round(float(v) / SNAP) * SNAP, 3)


def _lines(geom) -> list[LineString]:
    """Line pieces of an intersection result, merged where they continue each other."""
    if geom.is_empty:
        return []
    parts = [g for g in getattr(geom, "geoms", [geom]) if g.geom_type in ("LineString", "MultiLineString")]
    if not parts:
        return []
    joined = union_all(parts)
    merged = linemerge(joined) if joined.geom_type == "MultiLineString" else joined
    out = [g for g in getattr(merged, "geoms", [merged]) if g.geom_type == "LineString"]
    # Split bent lines into straight edges: openings sit on one straight wall.
    edges = []
    for line in out:
        pts = list(line.coords)
        run = [pts[0]]
        for a, b in zip(pts[1:], pts[2:] + [None]):
            run.append(a)
            if b is None or not _collinear(run[-2], a, b):
                edges.append(LineString([run[0], a]))
                run = [a]
    return [e for e in edges if e.length > 1e-6]


def _collinear(a, b, c) -> bool:
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-9


def _outward_side(room: Polygon, line: LineString) -> str | None:
    (x0, y0), (x1, y1) = line.coords[0], line.coords[-1]
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    if abs(y0 - y1) < 1e-6:
        return "north" if room.contains(Point(mx, my - 0.01)) else "south"
    if abs(x0 - x1) < 1e-6:
        return "east" if room.contains(Point(mx - 0.01, my)) else "west"
    return None


class _Walls:
    """Openings placed so far, so new ones keep clear of them."""

    def __init__(self):
        self.taken: list[LineString] = []

    def place(self, line: LineString, width: float) -> tuple[float, LineString] | None:
        """(distance from the line start to the opening centre, opening line), or None if no room."""
        free = line.length - 2 * CORNER_GAP - width
        if free < -1e-6:
            return None
        mid = line.length / 2
        steps = int(max(free, 0) / 2 / SNAP) + 1
        for k in range(steps):
            for pos in ((mid,) if k == 0 else (mid - k * SNAP, mid + k * SNAP)):
                a, b = line.interpolate(pos - width / 2), line.interpolate(pos + width / 2)
                opening = LineString([a, b])
                if all(opening.distance(t) >= CORNER_GAP for t in self.taken):
                    self.taken.append(opening)
                    return round(pos, 3), opening
        return None


def resolve_plan(raw: dict, s: PlanSettings) -> tuple[dict | None, list[str]]:
    """Check a proposed plan and place its openings. (rooms.json dict, []) or (None, problems)."""
    errors: list[str] = []
    rooms: dict[str, tuple[str, Polygon]] = {}
    for r in raw.get("rooms") or []:
        name = str(r.get("name") or "").strip()
        kind = r.get("room_type")
        if not name or name == "outside":
            errors.append(f"a room needs a name other than 'outside' (got {name!r})")
            continue
        if name in rooms:
            errors.append(f"two rooms are named {name!r}; names must be unique")
            continue
        if kind not in s.domains.room_types:
            errors.append(f"room {name}: room_type must be one of {', '.join(s.domains.room_type_names())}")
            continue
        rects = []
        for q in r.get("rects") or []:
            try:
                x, y, w, d = (_snap(q[k]) for k in ("x", "y", "width", "depth"))
            except (KeyError, TypeError, ValueError):
                errors.append(f"room {name}: each rect needs numbers x, y, width, depth")
                continue
            if min(w, d) < s.min_room_side_m:
                errors.append(f"room {name}: a rect of {w} x {d} m is narrower than {s.min_room_side_m} m")
                continue
            rects.append(box(x, y, x + w, y + d))
        if not rects:
            errors.append(f"room {name} has no valid rect")
            continue
        poly = union_all(rects).simplify(1e-6)
        if poly.geom_type != "Polygon" or poly.interiors:
            errors.append(f"room {name}: its rects must join into one piece without holes")
            continue
        if poly.area < s.min_room_m2:
            errors.append(f"room {name} is only {poly.area:.1f} m2")
            continue
        rooms[name] = (kind, poly)
    if not rooms:
        return None, errors or ["the plan has no rooms"]
    names = list(rooms)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = rooms[a][1].intersection(rooms[b][1]).area
            if overlap > 0.01:
                errors.append(f"rooms {a} and {b} overlap by {overlap:.2f} m2; rooms may only touch")
    footprint = union_all([p for _, p in rooms.values()])
    if footprint.geom_type != "Polygon":
        errors.append("the rooms form separate pieces; every room must touch the rest along a wall")
    if errors:
        return None, errors

    walls = _Walls()
    outline = footprint.boundary
    types = s.domains.room_types
    declared = [types[k].wall_height_m for k, _ in rooms.values() if types[k].wall_height_m]
    wall_height = max(declared, default=s.wall_height_m)

    def wide(*kinds) -> float | None:
        """The widest door a room type of these asks for, if any does."""
        return max((types[k].door_width_m for k in kinds if types[k].door_width_m), default=None)

    def exterior(name: str) -> list[LineString]:
        return _lines(rooms[name][1].boundary.intersection(outline))

    doors, links, seen = [], {n: set() for n in names} | {"outside": set()}, set()
    for c in raw.get("connections") or []:
        pair = [str(v) for v in (c.get("rooms") or [])]
        kind = c.get("kind", "door")
        if len(pair) != 2 or pair[0] == pair[1] or pair[0] == "outside":
            errors.append(f"connection {pair}: give two different rooms, with 'outside' only second")
            continue
        unknown = [v for v in pair if v not in rooms and v != "outside"]
        if unknown:
            errors.append(f"connection {pair}: no room named {unknown[0]}")
            continue
        key = frozenset(pair)
        if key in seen:
            errors.append(f"rooms {pair[0]} and {pair[1]} are connected twice")
            continue
        seen.add(key)
        a, b = pair
        if b == "outside":
            if kind == "open":
                errors.append(f"{a} cannot be open to the outside; use a door")
                continue
            lines = exterior(a)
            where = f"an outside wall of {a}"
        else:
            lines = _lines(rooms[a][1].boundary.intersection(rooms[b][1].boundary))
            where = f"the wall between {a} and {b}"
        lines = sorted(lines, key=lambda l: -l.length)
        if not lines:
            errors.append(f"{a} and {b} do not share a wall; move them so they touch along one side"
                          if b != "outside" else f"{a} has no outside wall")
            continue
        if kind == "open":
            line = lines[0]
            cut = line.length - s.wall_thickness_m
            if cut < 0.8:
                errors.append(f"{where} is only {line.length:.2f} m long, too short to leave open")
                continue
            pos, opening = line.length / 2, LineString([line.interpolate(s.wall_thickness_m / 2),
                                                       line.interpolate(line.length - s.wall_thickness_m / 2)])
            width, height = round(cut, 3), wall_height
            walls.taken.append(opening)
        else:
            asked = wide(*(rooms[n][0] for n in pair if n != "outside"))
            clear = float(c.get("width") or asked or (s.entrance_width_m if b == "outside" else s.door_width_m))
            width = min(max(clear, 0.7), max(2.0, asked or 0)) + 2 * JAMB
            placed = next((r for r in (walls.place(l, width) for l in lines) if r), None)
            if placed is None:
                errors.append(f"{where} is {lines[0].length:.2f} m long; a {width:.2f} m doorway needs "
                              f"{width + 2 * CORNER_GAP:.2f} m clear of other openings")
                continue
            pos, opening = placed
            line = next(l for l in lines if l.distance(opening) < 1e-6)
            height = s.door_height_m
        doors.append({"name": f"door_{len(doors) + 1}", "kind": kind, "rooms": pair,
                      "wall": [list(line.coords[0]), list(line.coords[-1])], "position": round(pos, 3),
                      "width": round(width, 3), "height": height,
                      "clear_width": round(width - 2 * JAMB, 3) if kind == "door" else round(width, 3)})
        links[a].add(b)
        links[b].add(a)

    if not any(d["rooms"][1] == "outside" and d["kind"] == "door" for d in doors):
        errors.append("there is no entrance: connect one room to 'outside' with a door")
    else:
        reach, todo = {"outside"}, ["outside"]
        while todo:
            for nxt in links[todo.pop()] - reach:
                reach.add(nxt)
                todo.append(nxt)
        cut_off = [n for n in names if n not in reach]
        if cut_off:
            errors.append(f"no way in to {', '.join(cut_off)}: connect each room to a neighbour it touches")

    windows = []
    for w in raw.get("windows") or []:
        room, side = w.get("room"), w.get("side")
        if room not in rooms or side not in SIDES:
            errors.append(f"window {w}: needs a room name and a side ({', '.join(SIDES)})")
            continue
        width = float(w.get("width") or s.window_width_m)
        width = min(max(width, 0.5), 3.0)
        lines = sorted((l for l in exterior(room) if _outward_side(rooms[room][1], l) == side),
                       key=lambda l: -l.length)
        if not lines:
            errors.append(f"{room} has no outside wall on its {side} side")
            continue
        placed = next((r for r in (walls.place(l, width) for l in lines) if r), None)
        if placed is None:
            errors.append(f"the {side} outside wall of {room} has no free {width} m for a window")
            continue
        pos, opening = placed
        line = next(l for l in lines if l.distance(opening) < 1e-6)
        windows.append({"name": f"window_{len(windows) + 1}", "room": room, "side": side,
                        "wall": [list(line.coords[0]), list(line.coords[-1])], "position": pos,
                        "width": round(width, 3), "sill_height": s.window_sill_m, "height": s.window_height_m})
    if errors:
        return None, errors
    return {
        "rooms": [{"name": n, "room_type": k, "polygon": [list(map(float, p)) for p in poly.exterior.coords[:-1]],
                   "area_m2": round(poly.area, 2)} for n, (k, poly) in rooms.items()],
        "doors": doors, "windows": windows,
        "wall_height": wall_height, "wall_thickness": s.wall_thickness_m,
    }, []


def program_tool(domains: Domains) -> dict:
    return {"type": "function", "function": {
        "name": "submit_program",
        "description": "Submit what the home needs: rooms with areas, which rooms connect, which want windows.",
        "parameters": {"type": "object", "required": ["rooms", "connections", "windows"], "properties": {
            "rooms": {"type": "array", "items": {"type": "object", "required": ["name", "room_type", "area_m2"],
                "properties": {
                    "name": {"type": "string", "description": "unique, e.g. bedroom_1"},
                    "room_type": {"type": "string", "enum": domains.room_type_names()},
                    "area_m2": {"type": "number"}}}},
            "connections": {"type": "array", "items": {"type": "object", "required": ["rooms", "kind"],
                "properties": {
                    "rooms": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 2,
                              "description": "two room names; the second may be 'outside'"},
                    "kind": {"type": "string", "enum": ["door", "open"]}}}},
            "windows": {"type": "array", "items": {"type": "string"}, "description": "rooms that want a window"},
        }}}}


def check_program(raw: dict, domains: Domains | None = None) -> tuple[dict | None, list[str]]:
    """Names, types, areas and connections that make sense on their own, before any layout."""
    domains = domains or load_domains()
    room_types, halls = domains.room_type_names(), domains.hall_types()
    errors, rooms = [], []
    for r in raw.get("rooms") or []:
        name, kind = str(r.get("name") or "").strip(), r.get("room_type")
        try:
            area = float(r.get("area_m2"))
        except (TypeError, ValueError):
            area = 0.0
        if not name or name == "outside" or any(x["name"] == name for x in rooms):
            errors.append(f"room names must be unique and not 'outside' (got {name!r})")
        elif kind not in room_types:
            errors.append(f"room {name}: room_type must be one of {', '.join(room_types)}")
        elif not 2.0 <= area <= (most := max(MAX_ROOM_M2, 2 * domains.room_types[kind].area_m2[1])):
            errors.append(f"room {name}: area_m2 {area} should be between 2 and {most:g}")
        else:
            rooms.append({"name": name, "room_type": kind, "area_m2": area})
    names = {r["name"] for r in rooms}
    conns, seen = [], set()
    for c in raw.get("connections") or []:
        pair = [str(v) for v in (c.get("rooms") or [])]
        if len(pair) != 2 or pair[0] == pair[1] or pair[0] not in names or pair[1] not in names | {"outside"}:
            errors.append(f"connection {pair}: give two different room names, 'outside' only second")
        elif frozenset(pair) in seen:
            errors.append(f"rooms {pair[0]} and {pair[1]} are connected twice")
        elif pair[1] == "outside" and c.get("kind") == "open":
            errors.append(f"{pair[0]} cannot be open to the outside; use a door")
        else:
            seen.add(frozenset(pair))
            conns.append({"rooms": pair, "kind": c.get("kind") if c.get("kind") in ("door", "open") else "door"})
    if not any(c["rooms"][1] == "outside" for c in conns):
        errors.append("there is no entrance: connect one room to 'outside' with a door")
    links = {n: set() for n in names | {"outside"}}
    for c in conns:
        links[c["rooms"][0]].add(c["rooms"][1])
        links[c["rooms"][1]].add(c["rooms"][0])
    reach, todo = {"outside"}, ["outside"]
    while todo:
        for nxt in links[todo.pop()] - reach:
            reach.add(nxt)
            todo.append(nxt)
    if names - reach and conns:
        errors.append(f"no way in to {', '.join(sorted(names - reach))}: connect each room to another room")
    kinds = {r["name"]: r["room_type"] for r in rooms}
    for n in names:
        doors, limit = sum(n in c["rooms"] for c in conns), 6 if kinds[n] in halls else 4
        if doors > limit:
            errors.append(f"{n} connects to {doors} rooms; at most {limit} fit around it, add a hall")
    windows = [w for w in raw.get("windows") or [] if w in names]
    if errors:
        return None, errors
    return {"rooms": rooms, "connections": conns, "windows": windows}, []


def layout_program(prog: dict, s: PlanSettings, seed: int = 0) -> tuple[dict | None, list[str]]:
    """Rooms placed by the solver, then checked and given openings by `resolve_plan`."""
    from spatial_variety.floorplan.solver import outside_sides, solve

    rects, W, H, _, notes = solve(prog, s.door_width_m + 2 * JAMB, s.entrance_width_m + 2 * JAMB,
                                  s.window_width_m, seed=seed, min_side=s.domains.min_side(),
                                  halls=frozenset(s.domains.hall_types()),
                                  door_widths={r["name"]: w + 2 * JAMB for r in prog["rooms"]
                                               if (w := s.domains.room_types[r["room_type"]].door_width_m)})
    raw = {"rooms": [{"name": r["name"], "room_type": r["room_type"],
                      "rects": [{"x": x0, "y": y0, "width": x1 - x0, "depth": y1 - y0}]}
                     for r in prog["rooms"] for (x0, y0, x1, y1) in [rects[r["name"]]]],
           "connections": prog["connections"], "windows": []}
    for name in prog["windows"]:
        sides = outside_sides(rects[name], W, H)
        if sides:
            raw["windows"].append({"room": name, "side": max(sides, key=sides.get)})
    plan, problems = resolve_plan(raw, s)
    if plan is None:
        return None, problems
    plan["layout_notes"] = notes  # soft wishes the layout could not meet, e.g. a window
    return plan, []


def floorplan_prompt(domains: Domains) -> str:
    """prompt.md with the room types of the domain packs filled in."""
    text = PROMPT.read_text()
    for key, value in domains.floorplan_text().items():
        text = text.replace("{" + key + "}", value)
    return text


def make_plan(llm: ChatModel, request: str, s: PlanSettings, trace: Trace) -> dict:
    """One forced `submit_program` call; the code lays the rooms out. A program that cannot be laid
    out is retried as a fresh call carrying only the request, that program and its problems."""
    system, tools = floorplan_prompt(s.domains), [program_tool(s.domains)]
    user, problems = request, []
    for attempt in range(1, s.attempts + 1):
        reply = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                         tools, "floorplan")
        call = next((c for c in reply.tool_calls if c.name == "submit_program"), None)
        args = call.arguments if call else None
        prog, problems = check_program(args, s.domains) if args else (None, ["submit_program got no valid JSON"])
        plan = None
        if prog:
            for seed in range(3):  # a different random search before blaming the program
                plan, problems = layout_program(prog, s, seed)
                if plan:
                    break
        trace.write("floorplan", attempt=attempt, program=args or (call.raw if call else reply.content),
                    problems=problems, layout_notes=plan.get("layout_notes") if plan else None)
        print(f"[floorplan] attempt {attempt}: "
              + ("ok" if plan else f"{len(problems)} problems: " + "; ".join(problems)), flush=True)
        if plan:
            plan["program"] = prog
            return plan
        user = (f"{request}\n\nYour previous program could not be laid out:\n"
                f"{json.dumps(args) if args else '(none)'}\n\nProblems:\n- " + "\n- ".join(problems)
                + "\n\nSubmit the whole corrected program. If rooms cannot all touch the room they "
                  "connect to, connect them through a hall instead, or give fewer connections to one room.")
    raise RuntimeError(f"no floor plan after {s.attempts} attempts: " + "; ".join(problems))


def load_rooms(path: str | Path) -> list[dict]:
    """The rooms list of a rooms.json: a plain list of {room_type, polygon}, or the `rooms` of a plan."""
    raw = json.loads(Path(path).read_text())
    return raw["rooms"] if isinstance(raw, dict) else raw
