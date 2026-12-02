"""The tools the agent calls, shared by the Qwen loop and the MCP server.

Each tool has a JSON schema and returns short text for the model to read. Schemas are rebuilt every
turn so enums list only what is valid right now: the zone's categories, object ids the agent has
just looked up, placements that exist. The server checks every argument again, so a client without
enums (MCP) gets the same rules, with an error message instead.

Stages and their tools:
    plan      get_scene, list_categories, define_zone, remove_zone, finish_plan
    furnish   get_zone, find_objects, place_on_floor, remove_object, finish_zone: the floor furniture of
              one space (all its zones together), all of it before anything goes on it or on the walls
    equip     get_zone, find_objects, place_on_wall, place_on_ceiling, place_on_object, finish_zone: the
              working items that go on that furniture, on the walls or the ceiling (a stove on the counter, a
              range hood, a TV, a mirror, a ceiling lamp)
    decorate  the same plus place_curtain, limited to categories set on furniture or only hung on walls
    review    check_layout, get_zone, find_objects, place_*, remove_object, finish_review (zone given)
    free      every tool, zone given explicitly; used by MCP

place_pattern exists only where a zone of the session (in free: of the scene) has a zone type that turns
it on: in furnish (rows of one model) with `settings.patterns: true`, in equip (a grid of ceiling lamps)
with `settings.ceiling_lamp_per_m2`, in free with either.

A furnish or decorate session covers one space: a closed room is one zone, an open kitchen and living
room are two zones seen together. The zone argument is implicit when the space has a single zone.

Loop guards: find_objects stops after `find_limit` calls per zone of the session (an open space with
three zones gets three times as many) without a placing call in between, and a call
that failed is refused at once if repeated unchanged (until a zone, placement or removal changes the plan or the scene),
and an object whose placing failed `try_limit` times is refused for the rest of the stage. A model
that keeps sending only refused calls has its stage ended by the runner.
"""

import json
import random
from dataclasses import dataclass
from typing import Callable

from pydantic import ValidationError

from spatial_variety.catalog.query import entry_line
from spatial_variety.core.domains import Domains, load_domains
from spatial_variety.core.models import Relation, Zone, ZoneRegion
from spatial_variety.layout.checks import check_layout
from spatial_variety.layout.placement import (CURTAIN_CATEGORIES, ceiling_spots, fitting_models, pattern_spots, place_curtain,
                                           place_on_ceiling, place_on_floor, place_on_object, place_on_wall)
from spatial_variety.layout.state import LayoutError, LayoutState
from spatial_variety.scene.summary import scene_text

RELATION_KINDS = ["against_wall", "in_corner", "facing", "near", "beside", "in_front_of", "centered",
                  "away_from_doors", "above", "inside"]
PLACEABLE_MOUNTS = {"floor", "wall", "ceiling", "on_surface"}
SESSION_STAGES = ("furnish", "equip", "decorate")
STAGE_TOOLS = {
    "plan": ["get_scene", "list_categories", "define_zone", "remove_zone", "finish_plan"],
    "furnish": ["get_zone", "find_objects", "place_on_floor", "remove_object", "finish_zone"],
    "equip": ["get_zone", "find_objects", "place_on_wall", "place_on_ceiling", "place_on_object", "finish_zone"],
    "decorate": ["get_zone", "find_objects", "place_on_floor", "place_on_wall", "place_curtain", "place_on_object",
                 "remove_object", "finish_zone"],
    "review": ["check_layout", "get_zone", "find_objects", "place_on_floor", "place_on_wall", "place_on_ceiling",
               "place_curtain", "place_on_object", "remove_object", "finish_review"],
}
STAGE_TOOLS["free"] = sorted({t for v in STAGE_TOOLS.values() for t in v} - {"finish_plan", "finish_zone", "finish_review"})
FINISH = {"finish_plan", "finish_zone", "finish_review"}
# Where place_pattern may join, after which tool, and what it places there.
PATTERN_STAGES = {"furnish": ("place_on_floor", ("floor",)), "equip": ("place_on_ceiling", ("ceiling",)),
                  "free": ("place_on_floor", ("floor", "ceiling"))}
LAMP = "ceiling_lamp"  # the rule kind `ceiling_lamp_per_m2` counts
# Calls that change the plan or the scene; after one that succeeds, earlier failures may work.
CHANGES = {"define_zone", "remove_zone", "place_on_floor", "place_pattern", "place_on_wall", "place_on_ceiling", "place_on_object",
           "place_curtain", "remove_object"}


@dataclass
class ToolSpec:
    name: str
    description: str
    params: Callable[[], dict]  # JSON schema of the arguments, built for the current state
    run: Callable[[dict], str]


def _enum_or_string(values, description: str) -> dict:
    values = sorted(values)
    return {"type": "string", "enum": values, "description": description} if values else \
        {"type": "string", "description": description}


class Toolbox:
    def __init__(self, state: LayoutState, floor_budget: float = 0.45, seed: int | None = None,
                 find_limit: int = 8, try_limit: int = 3, domains: Domains | None = None):
        self.state = state
        self.domains = domains or load_domains()
        self.floor_budget = floor_budget
        # Which catalog objects find_objects shows; a fixed seed repeats a run's choices.
        self.seed = seed if seed is not None else random.randrange(2 ** 31)
        self.queries: dict[str, int] = {}  # find_objects calls per (zone, arguments)
        self.find_limit = find_limit
        self.finds = 0  # find_objects calls since the last placing call
        self.failed: dict[str, str] = {}  # failed calls (name + arguments) -> why, until the scene changes
        self.try_limit = try_limit
        self.tries: dict[str, list] = {}  # object id -> [failed placing calls this stage, last reason]
        self.fits: dict[str, str] = {}  # (category, zone, relations) -> what other models fit; until the scene changes
        self.stage = "plan"
        self.session: list[str] = []  # zones of the space being furnished or decorated
        self.zone: str | None = None  # the session's zone when it has only one
        self.seen: dict[str, set[str]] = {}  # object ids found per zone, offered as enums
        self.warned_missing: set[str] = set()
        self.failures = 0
        self.refused = False
        self.specs = {s.name: s for s in self._specs()}
        state.per_m2 = {name: {LAMP: float(z.settings["ceiling_lamp_per_m2"])}
                        for name, z in self.domains.zone_types.items() if "ceiling_lamp_per_m2" in z.settings}

    # ---- schema plumbing ----------------------------------------------------------------------
    def tools(self, stage: str | None = None) -> list[dict]:
        """OpenAI tool definitions for a stage."""
        out = []
        for name in self.names(stage):
            spec = self.specs[name]
            out.append({"type": "function", "function": {
                "name": name, "description": spec.description, "parameters": spec.params()}})
        return out

    def names(self, stage: str | None = None) -> list[str]:
        """The tools of a stage; place_pattern only where a zone type turns it on."""
        stage = stage or self.stage
        names = list(STAGE_TOOLS[stage])
        if stage in PATTERN_STAGES and self.pattern_zones(stage=stage):
            names.insert(names.index(PATTERN_STAGES[stage][0]) + 1, "place_pattern")
        return names

    def pattern_zones(self, mount: str | None = None, stage: str | None = None) -> list[str]:
        """Zones of the session (or of the scene, outside one) whose zone type turns place_pattern on for
        objects of `mount` (floor: rows, ceiling: a grid of lamps), or for any the stage places."""
        mounts = (mount,) if mount else PATTERN_STAGES.get(stage or self.stage, (None, ()))[1]
        zones = self.session if self._in_session() else list(self.state.zones)
        on = {"floor": lambda t: self.domains.setting(t, "patterns", False),
              "ceiling": lambda t: self.domains.setting(t, "ceiling_lamp_per_m2", None) is not None}
        return [z for z in zones if any(on[m](self.state.zones[z].zone_type) for m in mounts)]

    def lamp_text(self, zone: str) -> list[str]:
        """The ceiling lamp limit of a zone whose zone type sets one per so many m2."""
        rule = self.state.rules.rules.get(LAMP) if self.state.rules else None
        per = self.state.per_m2.get(self.state.zones[zone].zone_type or "", {}).get(LAMP)
        if rule is None or per is None or self.stage in ("furnish", "decorate"):
            return []
        return [f"Ceiling lamps: up to {self.state.per_zone_limit(rule, zone)} in this zone (one per {per:g} m2), "
                f"hung as an even grid with place_pattern."]

    def call(self, name: str, args: dict | None) -> tuple[str, bool]:
        """(text for the model, whether the stage is finished)."""
        if name not in self.names() or name not in self.specs:
            return f"ERROR: {name} is not available now; use one of {', '.join(self.names())}", False
        if args is None:
            return "ERROR: arguments were not valid JSON", False
        guarded = self.stage != "free"
        key = name + json.dumps(args, sort_keys=True)
        self.refused = False  # set when a loop guard turns the call away without running it
        if guarded and key in self.failed:
            self.failures += 1
            self.refused = True
            return (f"ERROR: this exact call already failed ({self.failed[key]}). Change the object, the "
                    f"relations or the wall, or skip it."), False
        if guarded and name == "find_objects" and self.finds >= self.find_limit * max(1, len(self.session)):
            self.failures += 1
            self.refused = True
            ids = sorted(set().union(*(self.seen.get(z, set()) for z in self.session or self.state.zones)))
            return (f"ERROR: {self.finds} searches without placing anything. Place one of the objects you "
                    f"already found ({', '.join(ids[:12]) or 'none'}), or call the finish tool."), False
        obj = str(args.get("object_id", "")) if name.startswith("place_") else ""
        tried = self.tries.get(obj)
        if guarded and tried and tried[0] >= self.try_limit:
            self.failures += 1
            self.refused = True
            return (f"ERROR: {obj} failed {tried[0]} times (last: {tried[1]}). Leave it out: place another "
                    f"object of that category (a smaller one may fit) or skip the category."), False
        if name.startswith("place_"):
            self.finds = 0  # an attempt to place, even one that fails, ends a search
        try:
            text = self.specs[name].run(args)
        except (LayoutError, ValidationError, KeyError, ValueError, TypeError) as e:
            self.failures += 1
            self.failed[key] = str(e)[:200]
            self._tried(obj, str(e))
            return f"ERROR: {e}", False
        if name == "find_objects":
            self.finds += 1
        if text.startswith("FAILED"):
            self.failed[key] = text[8:208]
            self._tried(obj, text[8:208])
        elif name in CHANGES and not text.startswith(("ERROR", "NOT DONE")):
            self.failed.clear()  # the scene or the plan changed: a refused call may work now
            self.fits.clear()
        done = name in FINISH and not text.startswith(("ERROR", "NOT DONE"))
        return text, done

    def begin(self, stage: str, session: list[str] | None = None) -> None:
        """Start a stage; `session`: the zones of the space a furnish or decorate stage works on."""
        self.stage = stage
        if session is not None:
            self.session = list(session)
            self.zone = session[0] if len(session) == 1 else None
        self.finds = 0
        self.failed.clear()
        self.tries.clear()
        self.fits.clear()

    def _tried(self, obj: str, why: str) -> None:
        if obj:
            t = self.tries.setdefault(obj, [0, ""])
            t[0], t[1] = t[0] + 1, why[:160]

    def _in_session(self) -> bool:
        return self.stage in SESSION_STAGES and bool(self.session)

    def _zone_arg(self, args: dict) -> str:
        zone = args.get("zone_id") or self.zone
        if not zone:
            raise LayoutError("zone_id is required")
        if zone not in self.state.zones:
            raise LayoutError(f"unknown zone {zone!r}; zones are {', '.join(self.state.zones)}")
        if self._in_session() and zone not in self.session:
            raise LayoutError(f"zone {zone} is not part of this space; work in {', '.join(self.session)}")
        return zone

    def _zone_param(self) -> dict:
        if self._in_session():
            return {} if len(self.session) == 1 else {"zone_id": _enum_or_string(self.session, "zone to work in")}
        return {"zone_id": _enum_or_string(self.state.zones, "zone to work in")}

    def _needs_zone(self) -> list[str]:
        return ["zone_id"] if self._zone_param() else []

    def _zone_placements(self, zone: str | None = None) -> list:
        return [p for p in self.state.placements.values() if zone is None or p.zone == zone]

    def _session_placements(self) -> list:
        return [p for p in self.state.placements.values() if not self._in_session() or p.zone in self.session]

    # ---- categories ---------------------------------------------------------------------------
    def placeable(self) -> list[str]:
        """Catalog categories some tool can place."""
        return [c for c, s in self.state.catalog.categories.items() if set(s.mounts) & PLACEABLE_MOUNTS]

    def categories_text(self) -> str:
        cats = self.state.catalog.categories
        return ", ".join(f"{c} ({cats[c].count})" for c in self.placeable())

    def stage_categories(self, zone: str) -> list[str]:
        """What may be looked up and placed in `zone` now: furnish takes what stands on the floor, equip
        what goes on it or on a wall, decorate small items and things only hung on walls; curtains
        wait for decorate."""
        cats = [c for c in (self.state.zones[zone].allowed_categories or self.placeable()) if c in self.placeable()]
        mounts = {c: set(s.mounts) for c, s in self.state.catalog.categories.items()}
        if self.stage == "furnish":
            return [c for c in cats if c not in CURTAIN_CATEGORIES and "floor" in mounts[c]]
        if self.stage == "equip":
            return [c for c in cats if c not in CURTAIN_CATEGORIES and mounts[c] & {"on_surface", "wall", "ceiling"}]
        if self.stage == "decorate":  # things set on furniture, and categories that only hang on walls
            return [c for c in cats if "on_surface" in mounts[c] or mounts[c] == {"wall"}]
        return cats

    # ---- text views ---------------------------------------------------------------------------
    def zones_text(self) -> str:
        if not self.state.zones:
            return "No zones yet."
        lines = []
        for z in self.state.zones.values():
            region = self.region_text(z)
            lines.append(f"{z.id}: {z.function}{self.type_text(z)} in {z.space} ({region}, {self.state.zone_area_m2(z.id):.1f} m2); "
                         f"allowed: {', '.join(z.allowed_categories) or 'any'}; "
                         f"required: {', '.join(z.required_categories) or 'none'}"
                         + (f"; at most: {self.counts_text(z)}" if z.max_counts else ""))
        return "\n".join(lines)

    @staticmethod
    def type_text(z) -> str:
        return f" (zone type {z.zone_type})" if z.zone_type else ""

    def counts_text(self, z) -> str:
        return ", ".join(f"{n} {k}" for k, n in z.max_counts.items())

    def count_kind(self, zone: str, kind: str) -> int:
        rules = self.state.rules
        match = (lambda e: rules.is_kind(e, kind)) if rules else (lambda e: e is not None and e.category == kind)
        return sum(match(self.state.catalog.get(p.object_id)) for p in self._zone_placements(zone))

    def region_text(self, z) -> str:
        if z.region.areas:
            types = {a.id: a.room_type for a in self.state.spaces[z.space].areas}
            return "areas " + ", ".join(f"{a} ({types.get(a, '?')})" for a in z.region.areas)
        return "whole space" if z.region.side is None else f"{z.region.side} {z.region.fraction:.0%}"

    def floor_area(self, object_id: str) -> float:
        """Floor an object covers: its footprint (convex hull), so an L counter counts less than its box."""
        size = self.state.objects[object_id].size_m
        box = size[0] * size[1]
        e = self.state.catalog.get(object_id)
        a = e.footprint_area_m2 if e else 0.0
        return a if 0 < a <= box * 1.01 else box

    def budget(self, zone: str) -> float:
        """Share of the zone's floor that furniture may cover: its zone type's, else the config's."""
        return self.domains.setting(self.state.zones[zone].zone_type, "floor_budget", self.floor_budget)

    def sets(self, zone: str) -> list[str] | None:
        """The asset sets the zone takes objects from (its zone type's), in order; None: every loaded set."""
        return self.domains.asset_sets_for(self.state.zones[zone].zone_type)

    def floor_share(self, zone: str) -> float:
        used = sum(self.floor_area(p.object_id)
                   for p in self._zone_placements(zone) if p.parent is None and self.state.is_floor_level(p))
        return used / max(self.state.zone_area_m2(zone), 1e-6)

    def placement_line(self, p) -> str:
        cx, cy = (p.rect_min[0] + p.rect_max[0]) / 2, (p.rect_min[1] + p.rect_max[1]) / 2
        where = f"on {p.parent}" if p.parent else (p.mount if p.mount in ("wall", "ceiling") else "floor")
        front = f", faces {p.front}" if p.front else ""
        unmet = [r.kind for r in p.relations if r.kind not in p.satisfied]
        miss = f", relations not met: {', '.join(unmet)}" if unmet else ""
        return (f"{p.id} {p.category} ({p.object_id}) {where} at ({cx:.2f}, {cy:.2f}), "
                f"{p.rect_max[0] - p.rect_min[0]:.2f} x {p.rect_max[1] - p.rect_min[1]:.2f} m, "
                f"z {p.z_base - self.state.floor_z():.2f}-{p.z_base - self.state.floor_z() + p.height_m:.2f} m{front}{miss}")

    def _zone_head(self, zone: str, cats: list[str] | None = None) -> list[str]:
        z = self.state.zones[zone]
        have = {p.category for p in self._zone_placements(zone)}
        missing = [c for c in z.required_categories if c not in have and (cats is None or c in cats)]
        clear = (self.state.zone_cells[zone] & self.state.keep_clear).sum() * self.state.grid.cell ** 2
        return [
            f"Zone {zone}: {z.function}{self.type_text(z)}, {self.region_text(z)} of {z.space} ({self.state.zone_area_m2(zone):.1f} m2, "
            f"of which {clear:.1f} m2 stays clear in front of doors and along the main path). "
            f"Floor covered: {self.floor_share(zone):.0%} (limit {self.budget(zone):.0%}).",
            f"Allowed categories{' now' if cats is not None else ''}: "
            f"{', '.join(cats if cats is not None else z.allowed_categories) or 'any'}",
            f"Still required: {', '.join(missing) or 'none'}",
            *([f"At most, in this zone: {self.counts_text(z)}"] if z.max_counts else []),
            *self.lamp_text(zone)]

    def _walls_text(self, space: str) -> list[str]:
        sp, ops = self.state.spaces[space], self.state.openings
        walls = []
        for w in sp.walls:
            extra = ", ".join(f"{ops[o].kind} {o}" + (f" {ops[o].width_m:.2f} m wide, top {ops[o].top_m:.2f} m"
                                                      if ops[o].kind == "window" and ops[o].top_m is not None else "")
                              for o in w.openings)
            walls.append(f"  {w.id} {w.side} {w.length_m:.2f} m from ({w.start[0]:.2f}, {w.start[1]:.2f}) "
                         f"to ({w.end[0]:.2f}, {w.end[1]:.2f})" + (f" [{extra}]" if extra else ""))
        return [f"Walls of {space}:", *walls]

    def _placed_text(self, placements, tag_zone: bool = False) -> list[str]:
        lines = [("  " + (f"[{p.zone}] " if tag_zone else "") + self.placement_line(p)) for p in placements]
        return ["Placed:", *lines] if lines else ["Placed: nothing yet"]

    def _rules_text(self, cats: list[str]) -> list[str]:
        rules = self.state.rules.describe(cats) if self.state.rules else []
        return ["Rules the engine applies by itself (no need to state these relations):",
                *[f"  {line}" for line in rules]] if rules else []

    def zone_text(self, zone: str) -> str:
        z = self.state.zones[zone]
        return "\n".join([*self._zone_head(zone), *self._walls_text(z.space),
                          *self._placed_text(self._zone_placements(zone)),
                          *self._rules_text(z.allowed_categories or self.placeable())])

    def session_text(self) -> str:
        """The space of a furnish or decorate session: every zone, the walls once, everything placed."""
        zones = self.session
        space = self.state.zones[zones[0]].space
        cats = {z: self.stage_categories(z) for z in zones}
        head = [] if len(zones) == 1 else [f"Space {space} holds {len(zones)} zones, furnished together: "
                                           f"{', '.join(zones)}. Give zone_id with every call."]
        for z in zones:
            head += self._zone_head(z, cats[z])
        union = sorted(set().union(*cats.values()))
        return "\n".join([*head, *self._walls_text(space),
                          *self._placed_text(self._session_placements(), tag_zone=len(zones) > 1),
                          *self._rules_text(union)])

    # ---- tool definitions ---------------------------------------------------------------------
    def _specs(self) -> list[ToolSpec]:
        st = self.state
        cats = self.placeable()
        area_ids = [a.id for sp in st.summary.spaces if len(sp.areas) > 1 for a in sp.areas]
        # Groups of whole categories (`counter` = kitchen_base or kitchen_cabinet_set) for max_counts.
        kinds = {k: v.categories for k, v in (st.rules.kinds.items() if st.rules else [])
                 if len(v.categories) > 1 and not v.keywords and not v.mount}

        def relation_schema():
            return {"type": "array", "description": "how the object should sit; positions are ranked by these",
                    "items": {"type": "object", "properties": {
                        "kind": {"type": "string", "enum": RELATION_KINDS},
                        "target": {"type": "string", "description": "placement id (p3), wall id (S1.W2) or 'center'"},
                        "distance_m": {"type": "number"}}, "required": ["kind"]}}

        def allowed(zone):
            return self.stage_categories(zone)

        def object_ids():
            zones = self.session if self._in_session() else list(self.seen)
            return set().union(*(self.seen.get(z, set()) for z in zones)) if zones else set()

        def relations(args) -> list[Relation]:
            return [Relation.model_validate(r) for r in args.get("relations") or []]

        def result(r, zone) -> str:
            if not r.ok:
                self.failures += 1
                return f"FAILED: {r.reason}"
            return (f"placed {self.placement_line(r.placement)}. "
                    f"Zone floor covered: {self.floor_share(zone):.0%}.")

        # plan --------------------------------------------------------------------------------
        def define_zone(a):
            side = a.get("side") or "whole"
            if a.get("areas"):
                region = ZoneRegion(areas=list(dict.fromkeys(a["areas"])))
            elif side == "whole":
                region = ZoneRegion()
            else:
                region = ZoneRegion(side=side, fraction=float(a.get("fraction", 0.5)))
            bad = [c for c in a.get("allowed_categories", []) + a.get("required_categories", []) if c not in cats]
            if bad:
                raise LayoutError(f"unknown or unplaceable categories {bad}; use names from list_categories")
            req = [c for c in a.get("required_categories", []) if c not in a.get("allowed_categories", [])]
            counts = a.get("max_counts") or {}
            bad = [k for k in counts if k not in cats and k not in kinds]
            if bad:
                raise LayoutError(f"max_counts: unknown {bad}; use categories or {', '.join(kinds)}")
            ztype = a.get("zone_type") or None
            if ztype is not None and ztype not in self.domains.zone_types:
                raise LayoutError(f"unknown zone_type {ztype!r}; use one of {', '.join(self.domains.zone_type_names())}, "
                                  f"or leave it out when none fits")
            sets = self.domains.asset_sets_for(ztype)
            ok = (lambda c: True) if sets is None else (lambda c: bool(set(st.catalog.sets_of(c)) & set(sets)))
            allowed_in = list(dict.fromkeys(a.get("allowed_categories", []) + req))
            left_out = [c for c in allowed_in if not ok(c)]
            zone = Zone(id=a["zone_id"], space=a["space"], function=a["function"], zone_type=ztype, region=region,
                        allowed_categories=[c for c in allowed_in if ok(c)],
                        required_categories=[c for c in a.get("required_categories", []) if ok(c)],
                        max_counts={k: max(0, int(n)) for k, n in counts.items()})
            st.add_zone(zone)
            text = f"zone {zone.id} defined: {st.zone_area_m2(zone.id):.1f} m2 of {zone.space}."
            if left_out:
                text += f" Left out, as no object of them suits a {ztype} zone: {', '.join(left_out)}."
            if ztype is None:
                areas = [x for x in st.spaces[zone.space].areas if not region.areas or x.id in region.areas]
                fits = self.domains.zone_types_for(x.room_type for x in areas)
                if fits:
                    text += f" zone_type not set; types that fit this space: {', '.join(fits)}."
            return text

        def remove_zone(a):
            zid = a["zone_id"]
            if zid not in st.zones:
                raise LayoutError(f"no zone {zid!r}")
            if self._zone_placements(zid):
                raise LayoutError(f"zone {zid} has objects; remove them first")
            st.zones.pop(zid)
            st.zone_cells.pop(zid)
            return f"zone {zid} removed"

        def finish_plan(a):
            if not st.zones:
                return "NOT DONE: define at least one zone first"
            return "plan accepted:\n" + self.zones_text()

        # furnish ---------------------------------------------------------------------------
        def find_objects(a):
            zone = self._zone_arg(a)
            cat = a["category"]
            if cat not in allowed(zone):
                raise LayoutError(f"{cat} is not allowed in zone {zone}")
            mount = "floor" if self.stage == "furnish" else None  # only floor pieces while the floor is done
            hits, total = st.catalog.find_objects(cat, keyword=a.get("keyword"), mount=mount,
                                                  max_length_m=a.get("max_length_m"),
                                                  min_length_m=a.get("min_length_m"),
                                                  max_width_m=a.get("max_width_m"), max_height_m=a.get("max_height_m"),
                                                  seed=self.seed,
                                                  used={p.object_id for p in st.placements.values()},
                                                  sets=self.sets(zone))
            self.seen.setdefault(zone, set()).update(e.id for e in hits)
            key = json.dumps([zone, {k: v for k, v in a.items() if k != "zone"}], sort_keys=True)
            self.queries[key] = self.queries.get(key, 0) + 1
            repeat = ("\n(same query as before, same results: place one of these, change the filters, "
                      "or skip this category)") if self.queries[key] > 1 else ""
            if not hits:
                return f"no {cat} matches those filters" + repeat
            more = f" (showing {len(hits)} of {total})" if total > len(hits) else ""
            return (f"{cat}{more}: id | description | size W x D x H | mount\n"
                    + "\n".join(entry_line(e) for e in hits) + repeat)

        def check_budget(zone, object_id):
            e = st.entry(object_id)
            share = self.floor_share(zone) + self.floor_area(object_id) / max(st.zone_area_m2(zone), 1e-6)
            if share > self.budget(zone):
                raise LayoutError(f"zone {zone} would be {share:.0%} covered (limit {self.budget(zone):.0%}); "
                                  f"choose something smaller or finish the zone")
            return e

        def check_set(zone, e):
            sets = self.sets(zone)
            if sets is not None and e.asset_set not in sets:
                raise LayoutError(f"{e.id} does not suit zone {zone}; use find_objects to get ids")

        def check_count(zone, object_id):
            z, e = st.zones[zone], st.entry(object_id)
            check_set(zone, e)
            for k, n in z.max_counts.items():
                if (st.rules.is_kind(e, k) if st.rules else e.category == k) and self.count_kind(zone, k) >= n:
                    raise LayoutError(f"zone {zone} holds at most {n} {k} and has {self.count_kind(zone, k)}: "
                                      f"leave it out, or remove one first")

        def floor(a):
            zone = self._zone_arg(a)
            check_count(zone, a["object_id"])
            check_budget(zone, a["object_id"])
            r = place_on_floor(st, a["object_id"], zone, relations(a), a.get("clearance_m"))
            return result(r, zone) + ("" if r.ok or a.get("clearance_m") is not None else others_text(zone, a))

        def others_text(zone, a):
            """After a floor placement that does not fit: which other models of the category would."""
            e = st.entry(a["object_id"])
            key = json.dumps([e.category, zone, a.get("relations") or []], sort_keys=True)
            if key not in self.fits:
                def allow(c):
                    try:
                        check_set(zone, c)
                        check_budget(zone, c.id)
                        return True
                    except LayoutError:
                        return False
                fits, tried = fitting_models(st, e.id, zone, relations(a), allow)
                if fits:
                    self.seen.setdefault(zone, set()).update(c.id for c in fits)
                    self.fits[key] = (f"\nOther {e.category} models that fit here with these relations: "
                                      + ", ".join(f"{c.id} ({c.size_m[0]:.2f} x {c.size_m[1]:.2f} m)" for c in fits))
                else:
                    pinned = any(r.get("target") in st.walls for r in a.get("relations") or [])
                    self.fits[key] = (f"\nNo other {e.category} model fits here with these relations "
                                      f"({tried} tried)" + ("; another wall may do" if pinned else
                                                            ": leave it out"))
            return self.fits[key]

        def pattern(a):
            zone = self._zone_arg(a)
            e = st.entry(a["object_id"])
            mounts = PATTERN_STAGES.get(self.stage, (None, ()))[1]
            if e.mount not in mounts:
                raise LayoutError(f"{e.id} is mounted '{e.mount}'; place_pattern here takes "
                                  f"{' or '.join(mounts)} objects")
            if zone not in self.pattern_zones(e.mount):
                raise LayoutError(f"place_pattern is not for {e.mount} objects in zone {zone}; "
                                  f"use {'place_on_floor' if e.mount == 'floor' else 'place_on_ceiling'}")
            count, aisle = int(a["count"]), float(a.get("aisle_m", 3.0))
            if count < 1 or aisle < 0:
                raise LayoutError("count must be 1 or more and aisle_m 0 or more")
            if e.mount == "ceiling":
                return lamps(zone, e, count)
            axis = {"east-west": 0, "north-south": 1}.get(a.get("along") or "", None)
            rows, fit = pattern_spots(st, e.id, zone, count, aisle, axis)
            if not rows:
                self.failures += 1
                return f"FAILED: not even one row of {e.category} {e.size_m[0]:.2f} x {e.size_m[1]:.2f} m fits in zone {zone} with {aisle:.1f} m aisles"
            placed, why = [], {}  # reason -> copies it stopped; 0: it stopped the rest
            for spot in [s for row in rows for s in row]:
                try:
                    check_count(zone, e.id)
                    check_budget(zone, e.id)
                    r = place_on_floor(st, e.id, zone, [], at=spot)
                except LayoutError as err:  # a limit: nothing more can go in
                    why[str(err)] = 0
                    break
                if r.ok:
                    placed.append(r.placement)
                else:
                    why[r.reason] = why.get(r.reason, 0) + 1
            asked = sum(len(row) for row in rows)
            left = [f"{n}: {w}" if n else w for w, n in why.items()]
            short = f" Room for {fit} in this zone." if count > fit else ""
            if not placed:
                self.failures += 1
                return f"FAILED: none of {asked} {e.category} could be placed ({'; '.join(left)})." + short
            along = "east-west" if rows[0][0].axis == 0 else "north-south"
            text = (f"placed {len(placed)} of {count} {e.category} ({e.id}) in {len(rows)} row{'s' if len(rows) > 1 else ''} running {along}, "
                    f"{aisle:.1f} m apart: {', '.join(p.id for p in placed)}.")
            if left:
                text += f" Not placed: {'; '.join(left)}."
            return text + short + f" Zone floor covered: {self.floor_share(zone):.0%}."

        def lamps(zone, e, count):
            rule = st.rule_for(e)
            limit = st.per_zone_limit(rule, zone) if rule else None
            room = count if limit is None else limit - len([q for q in st.of_kind(rule.kind, st.zones[zone].space)
                                                             if q.zone == zone])
            if room < 1:
                raise LayoutError(f"zone {zone} already holds {limit} {rule.kind}, its limit")
            spots, cols, rows = ceiling_spots(st, zone, min(count, room))
            placed, why = [], {}
            for spot in spots:
                try:
                    check_count(zone, e.id)
                    r = place_on_ceiling(st, e.id, zone, [], at=spot)
                except LayoutError as err:  # the zone's limit: nothing more can go in
                    why[str(err)] = 0
                    break
                if r.ok:
                    placed.append(r.placement)
                else:
                    why[r.reason] = why.get(r.reason, 0) + 1
            left = [f"{n}: {w}" if n else w for w, n in why.items()]
            if not placed:
                self.failures += 1
                return f"FAILED: none of {count} {e.category} could be hung ({'; '.join(left)})."
            text = (f"hung {len(placed)} of {count} {e.category} ({e.id}) as a grid of {cols} x {rows} over the "
                    f"zone: {', '.join(p.id for p in placed)}.")
            if room < count:
                text += f" The zone holds at most {limit} {rule.kind}."
            return text + (f" Not placed: {'; '.join(left)}." if left else "")

        def wall(a):
            zone = self._zone_arg(a)
            check_count(zone, a["object_id"])
            return result(place_on_wall(st, a["object_id"], zone, a.get("wall_id"), a.get("height_m"), relations(a)), zone)

        def ceiling(a):
            zone = self._zone_arg(a)
            check_count(zone, a["object_id"])
            rel = [Relation(kind="above", target=a["above_id"])] if a.get("above_id") else []
            return result(place_on_ceiling(st, a["object_id"], zone, rel), zone)

        def curtain(a):
            zone = self._zone_arg(a)
            check_set(zone, st.entry(a["object_id"]))
            return result(place_curtain(st, a["object_id"], zone, a["window_id"]), zone)

        def zone_windows():
            spaces = [st.zones[self.session[0]].space] if self._in_session() else list(st.spaces)
            return sorted({oid for sp in spaces for w in st.spaces[sp].walls for oid in w.openings
                           if st.openings[oid].kind == "window"})

        def on_object(a):
            parent = a["parent_id"]
            if parent not in st.placements:
                raise LayoutError(f"no placement {parent!r}")
            rel = [Relation(kind="near", target=a["near_id"])] if a.get("near_id") else []
            check_count(st.placements[parent].zone, a["object_id"])
            return result(place_on_object(st, a["object_id"], parent, rel, bool(a.get("inside"))), st.placements[parent].zone)

        def remove(a):
            pid = a["placement_id"]
            if self._in_session() and pid in st.placements and st.placements[pid].zone not in self.session:
                raise LayoutError(f"{pid} belongs to another space")
            return "removed " + ", ".join(st.remove(pid))

        def get_zone(a):
            return self.session_text() if self._in_session() else self.zone_text(self._zone_arg(a))

        def finish_zone(a):
            zones = self.session or ([self.zone] if self.zone else [])
            missing = []
            for z in zones:
                have = {p.category for p in self._zone_placements(z)}
                missing += [f"{c} ({z})" for c in st.zones[z].required_categories
                            if c not in have and c in self.stage_categories(z)]
            key = f"{self.stage}:{'+'.join(zones)}"
            if missing and key not in self.warned_missing:
                self.warned_missing.add(key)
                return (f"NOT DONE: required {', '.join(missing)} not placed yet. Place them, or call finish_zone "
                        f"again if they cannot fit.")
            return f"{self.stage} of {', '.join(zones)} finished with {len(self._session_placements())} objects"

        # review ----------------------------------------------------------------------------
        def check(a):
            issues = check_layout(st)
            if not issues:
                return "no issues"
            return "\n".join(f"{i['severity']}: {i['message']}" for i in issues)

        def finish_review(a):
            errors = [i for i in check_layout(st) if i["severity"] == "error"]
            return f"review finished with {len(errors)} errors left"

        zone_ids = lambda: _enum_or_string(st.zones, "zone")  # noqa: E731
        placement_ids = lambda: _enum_or_string(  # noqa: E731
            [p.id for p in self._session_placements()], "placement id")
        cat_param = lambda: _enum_or_string(  # noqa: E731
            sorted(set().union(*(allowed(z) for z in self.session))) if self._in_session() else cats,
            "object category")
        obj_param = lambda: _enum_or_string(object_ids(), "object id returned by find_objects")  # noqa: E731

        def obj_tool(extra: dict, required: list[str]):
            def build():
                props = {**self._zone_param(), "object_id": obj_param(), **{k: v() for k, v in extra.items()}}
                req = self._needs_zone() + required
                return {"type": "object", "properties": props, "required": req}
            return build

        def pattern_params(extra: dict, required: list[str]):
            base = obj_tool(extra, required)

            def build():  # only the zones it is for
                schema = base()
                if "zone_id" in schema["properties"]:
                    schema["properties"]["zone_id"] = _enum_or_string(self.pattern_zones(), "zone to work in")
                if self.stage == "equip":  # a grid of lamps: no rows
                    for k in ("aisle_m", "along"):
                        schema["properties"].pop(k)
                return schema
            return build

        return [
            ToolSpec("get_scene", "Spaces, walls, doors and windows of the empty scene, and the zones so far.",
                     lambda: {"type": "object", "properties": {}},
                     lambda a: scene_text(st.summary) + "\n\nZones:\n" + self.zones_text()),
            ToolSpec("list_categories", "Every object category in the catalog, with counts.",
                     lambda: {"type": "object", "properties": {}}, lambda a: self.categories_text()),
            ToolSpec("define_zone",
                     "Define a functional zone in one space: the whole space, some of its designed areas (`areas`), "
                     "or the band reaching `fraction` of it in from `side`. Zones in a space never overlap; later "
                     "ones get what is left. allowed_categories lists every category that may go in the zone.",
                     lambda: {"type": "object", "properties": {
                         "zone_id": {"type": "string", "description": "short id, e.g. kitchen"},
                         "space": _enum_or_string(st.spaces, "space id"),
                         "function": {"type": "string", "description": "what the zone is for"},
                         "zone_type": {"type": "string", "enum": self.domains.zone_type_names(),
                                       "description": "the zone type that fits; leave out when none does"},
                         **({"areas": {"type": "array", "items": _enum_or_string(area_ids, "designed area id"),
                                       "description": "designed areas of the space this zone covers; "
                                                      "leave out for the whole space or a side band"}}
                            if area_ids else {}),
                         "side": {"type": "string", "enum": ["whole", "north", "south", "east", "west"]},
                         "fraction": {"type": "number", "description": "0-1, share of the space from `side`"},
                         "allowed_categories": {"type": "array", "items": {"type": "string", "enum": cats}},
                         "required_categories": {"type": "array", "items": {"type": "string", "enum": cats}},
                         "max_counts": {"type": "object", "additionalProperties": {"type": "integer"},
                                        "description": "at most this many of a category in the zone, as the "
                                                       "request needs; a key may also be a group: "
                                                       + "; ".join(f"{k} = {' or '.join(c)}" for k, c in kinds.items())}},
                         "required": ["zone_id", "space", "function", "side", "allowed_categories"]},
                     define_zone),
            ToolSpec("remove_zone", "Remove an empty zone.",
                     lambda: {"type": "object", "properties": {"zone_id": zone_ids()}, "required": ["zone_id"]},
                     remove_zone),
            ToolSpec("finish_plan", "Call when every zone is defined.",
                     lambda: {"type": "object", "properties": {}}, finish_plan),
            ToolSpec("get_zone", "The zone's walls, what is placed in it, and what is still required.",
                     lambda: {"type": "object", "properties": {} if self._in_session() else self._zone_param(),
                              "required": [] if self._in_session() else ["zone_id"]}, get_zone),
            ToolSpec("find_objects",
                     "Objects of one category (at most 8), with ids, descriptions and sizes. Length is the longer "
                     "horizontal side, width the shorter.",
                     lambda: {"type": "object", "properties": {
                         **self._zone_param(), "category": cat_param(),
                         "keyword": {"type": "string"}, "max_length_m": {"type": "number"},
                         "min_length_m": {"type": "number", "description": "e.g. a curtain set at least as wide as the window"},
                         "max_width_m": {"type": "number"}, "max_height_m": {"type": "number"}},
                         "required": self._needs_zone() + ["category"]},
                     find_objects),
            ToolSpec("place_on_floor",
                     "Stand an object on the floor of the zone. The engine finds the position; relations rank the "
                     "options. Anchor large pieces first, then relate others to them by placement id.",
                     obj_tool({"relations": relation_schema, "clearance_m": lambda: {"type": "number"}}, ["object_id"]),
                     floor),
            ToolSpec("place_pattern",
                     "Stand `count` copies of one object on the floor of the zone in parallel rows (racks, beds of a "
                     "ward, rows of seats): copies end to end, `aisle_m` between rows and half that to the zone's "
                     "edges, rows centred in the zone, along its longer side unless `along` says. Each copy is "
                     "checked like place_on_floor; one that does not fit is left out. Given a ceiling lamp, it "
                     "hangs `count` of it as an even grid over the zone instead.",
                     pattern_params({"count": lambda: {"type": "integer", "description": "copies to place"},
                               "aisle_m": lambda: {"type": "number", "description": "free floor between rows (default 3)"},
                               "along": lambda: {"type": "string", "enum": ["east-west", "north-south"],
                                                 "description": "direction the rows run"}},
                              ["object_id", "count"]),
                     pattern),
            ToolSpec("place_on_wall",
                     "Hang a wall-mounted object (range hood, TV without stand, towel rail, wall cabinet). Use "
                     "relation `above` with a placement id to centre it over that object, or `inside` to hang it "
                     "within it (a shower in its enclosure).",
                     obj_tool({"wall_id": lambda: {"type": "string", "description": "wall id, e.g. S1.W2"},
                               "height_m": lambda: {"type": "number", "description": "bottom above the floor"},
                               "relations": relation_schema}, ["object_id"]),
                     wall),
            ToolSpec("place_on_ceiling",
                     "Hang a ceiling lamp, its top at the ceiling: over the middle of the zone, or centred over a "
                     "placed object (above_id: a dining table, a bed, a coffee table).",
                     obj_tool({"above_id": lambda: _enum_or_string(
                         [p.id for p in self._session_placements() if p.parent is None and p.mount == "floor"],
                         "optional placement to hang over")}, ["object_id"]),
                     ceiling),
            ToolSpec("place_curtain",
                     "Hang a curtain at a window of the zone. The engine sets the height (top above the window, "
                     "bottom never below the floor) and the position: a curtain set is centred over the window "
                     "and must be at least as wide; a left or right panel (named so; as seen from the room) goes "
                     "on that side, reaching into the window. Use a set alone, or a left and a right panel.",
                     obj_tool({"window_id": lambda: _enum_or_string(zone_windows(), "window id, e.g. N1")},
                              ["object_id", "window_id"]),
                     curtain),
            ToolSpec("place_on_object",
                     "Put a small object on top of a placed one (a lamp on a desk, a kettle on a counter).",
                     lambda: {"type": "object", "properties": {
                         "object_id": obj_param(), "parent_id": placement_ids(),
                         "near_id": {"type": "string", "description": "optional placement to sit next to"},
                         "inside": {"type": "boolean", "description": "allow inner shelves"}},
                         "required": ["object_id", "parent_id"]},
                     on_object),
            ToolSpec("remove_object", "Remove a placement (and what stands on it).",
                     lambda: {"type": "object", "properties": {"placement_id": placement_ids()},
                              "required": ["placement_id"]}, remove),
            ToolSpec("finish_zone", "Call when this step is done for the space.",
                     lambda: {"type": "object", "properties": {}}, finish_zone),
            ToolSpec("check_layout", "List every rule the layout breaks.",
                     lambda: {"type": "object", "properties": {}}, check),
            ToolSpec("finish_review", "Call when the layout has no errors left, or nothing more can be fixed.",
                     lambda: {"type": "object", "properties": {}}, finish_review),
        ]


def describe_args(args: dict | None) -> str:
    return json.dumps(args, ensure_ascii=False)[:300] if args is not None else "<invalid JSON>"
