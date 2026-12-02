"""Domain packs: what kinds of rooms and zones there are, as data (domains/<pack>/).

A pack holds
    domain.yaml       name, description, plan_notes (sentences about several of its zone types),
                      asset_sets (the sets its zones take objects from first, in order)
    room_types.yaml   room types for the floor plan, and connection_notes
    zone_types.yaml   zone types for the agent: description, required, optional, hints, settings
All installed packs load together: a scene may mix zones of several packs. Objects and their rules
stay shared (configs/placement_rules.yaml); a pack only names categories. This module gives the core
the merged lists and the text for its prompts; it does not depend on the agent or the layout.
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from spatial_variety.core.config import resolve

STAGES = ("furnish", "equip", "decorate")
# What a zone type may set for itself: floor_budget (agent.floor_budget in the config), patterns
# (place_pattern offered in its furnish sessions), ceiling_lamp_per_m2 (one ceiling lamp per this many
# m2 instead of the rule's per_zone, and place_pattern for a grid of them in its equip sessions).
SETTINGS = {"floor_budget", "patterns", "ceiling_lamp_per_m2"}
UNNAMED = "unknown"  # the room type of floor the designer left unnamed (scene/rooms.py, scene/summary.py)


class DomainError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoomType(_Strict):
    area_m2: tuple[float, float]
    min_side_m: float = 1.0
    window: bool = False
    hall: bool = False
    wall_height_m: float | None = None  # the building's ceiling is the highest of its rooms' (floorplan.wall_height_m without)
    door_width_m: float | None = None  # clear width of doors into a room of this type (floorplan.door_width_m without)
    label: str | None = None
    use: str | None = None
    domain: str = ""


class ZoneType(_Strict):
    description: str
    room_types: list[str] | None = None  # None: the room type of the same name, if there is one
    required: list[str] = Field(default_factory=list)
    typical: list[str] = Field(default_factory=list)
    optional: str | None = None
    max_counts_example: dict[str, int] = Field(default_factory=dict)
    max_counts_note: str | None = None  # said after the example, e.g. "if it allows one"
    plan_notes: list[str] = Field(default_factory=list)
    furnish_hints: str | None = None
    equip_hints: str | None = None
    decorate_hints: str | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    asset_sets: list[str] | None = None  # None: the pack's
    domain: str = ""

    def hints(self, stage: str) -> str | None:
        return getattr(self, f"{stage}_hints", None)


class Pack(_Strict):
    name: str
    description: str
    plan_notes: list[str] = Field(default_factory=list)
    connection_notes: list[str] = Field(default_factory=list)
    asset_sets: list[str] = Field(default_factory=list)


def _yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise DomainError(f"{path}: expected a mapping")
    return data


def _key(name: str) -> str:
    return name.replace(" ", "_")


class Domains:
    """Every loaded pack, merged. Ids of room types and zone types are unique across packs."""

    def __init__(self, packs: list[Pack], room_types: dict[str, RoomType], zone_types: dict[str, ZoneType]):
        self.packs, self.room_types, self.zone_types = packs, room_types, zone_types
        for name, z in zone_types.items():
            if z.room_types is None:
                z.room_types = [name] if name in room_types else []
            for r in z.room_types:
                if r not in room_types:
                    raise DomainError(f"zone type {name!r}: unknown room type {r!r}")
            for k in set(z.settings) - SETTINGS:
                raise DomainError(f"zone type {name!r}: unknown setting {k!r}; known: {', '.join(sorted(SETTINGS))}")

    # ---- floor plan ----
    def room_type_names(self) -> list[str]:
        return list(self.room_types)

    def min_side(self) -> dict[str, float]:
        return {n: r.min_side_m for n, r in self.room_types.items()}

    def hall_types(self) -> set[str]:
        return {n for n, r in self.room_types.items() if r.hall}

    def floorplan_text(self) -> dict[str, str]:
        """Pieces of the floor plan prompt: `room_types` (names and sizes), `connection_notes`, `windows`."""
        def lo_hi(r):
            return "-".join(f"{v:g}" for v in r.area_m2)
        names = [f"{n} for {r.use}" if r.use else n for n, r in self.room_types.items()]
        listed = ", ".join(names[:-1]) + ", or " + names[-1] if len(names) > 1 else names[0]
        sizes = ", ".join(f"{r.label or n} {lo_hi(r)}" for n, r in self.room_types.items())
        return {
            "room_types": f"- name: unique, e.g. bedroom_1. room_type: {listed}.\n- area_m2, ordinary sizes: {sizes}.",
            "connection_notes": "\n".join(f"- {n}" for p in self.packs for n in p.connection_notes),
            "windows": ", ".join(n for n, r in self.room_types.items() if r.window),
        }

    # ---- agent ----
    def zone_type_names(self) -> list[str]:
        return list(self.zone_types)

    def zone_types_for(self, room_types) -> list[str]:
        """Zone types that fit floor of any of these room types, in registry order."""
        rooms = set(room_types)
        return [n for n, z in self.zone_types.items() if rooms & set(z.room_types)]

    def asset_sets_for(self, zone_type: str | None) -> list[str] | None:
        """The only asset sets a zone of this type takes objects from, in order of preference; None (any
        loaded set) without a type, or when neither the type nor its pack names any."""
        z = self.zone_types.get(zone_type or "")
        if z is None:
            return None
        sets = z.asset_sets if z.asset_sets is not None else next(p.asset_sets for p in self.packs if p.name == z.domain)
        return sets or None

    def check_asset_sets(self, available: list[str]) -> None:
        """Every set a pack or zone type names must exist in sv_assets (loaded or not)."""
        named = [(p.name, s) for p in self.packs for s in p.asset_sets]
        named += [(f"zone type {n}", s) for n, z in self.zone_types.items() for s in z.asset_sets or []]
        bad = [f"{who}: {s}" for who, s in named if s not in available]
        if bad:
            raise DomainError(f"asset_sets not in sv_assets ({', '.join(available) or 'none'}): {'; '.join(bad)}")

    def setting(self, zone_type: str | None, name: str, default):
        z = self.zone_types.get(zone_type or "")
        return z.settings.get(name, default) if z else default

    def plan_text(self) -> str:
        """The zone type library for the plan step: one entry per type, then each pack's notes."""
        lines = ["Zone types (give `zone_type` in `define_zone` when one fits; a zone none fits has none):"]
        for name, z in self.zone_types.items():
            parts = [f"- {name}: {z.description}."]
            if z.room_types:
                fits = ["unnamed floor" if r == UNNAMED else f"areas designed as {r}" for r in z.room_types]
                parts.append("Fits " + " or ".join(fits) + ".")
            if z.required:
                parts.append("Required: " + ", ".join(f"`{c}`" for c in z.required) + ".")
            if z.typical:
                parts.append("Typical: " + ", ".join(f"`{c}`" for c in z.typical) + ".")
            if z.optional:
                parts.append(z.optional)
            if z.max_counts_example:
                parts.append("max_counts e.g. {" + ", ".join(f"{k}: {v}" for k, v in z.max_counts_example.items())
                             + "}" + (f" {z.max_counts_note}" if z.max_counts_note else "") + ".")
            parts += z.plan_notes
            lines.append(" ".join(parts))
        for p in self.packs:
            if p.plan_notes:
                lines.append(f"\nNotes for {p.name} zones:")
                lines += [f"- {n}" for n in p.plan_notes]
        return "\n".join(lines)

    def session_hints(self, stage: str, zone_types: list[str | None]) -> str:
        """The `stage` hints of the zone types in a session, each once; empty without any."""
        seen, lines = set(), []
        for t in zone_types:
            z = self.zone_types.get(t or "")
            if z is None or t in seen or not z.hints(stage):
                continue
            seen.add(t)
            lines.append(f"- {t[0].upper() + t[1:]}: {z.hints(stage)}")
        return "\n".join(lines)

    def missing_categories(self, categories: set[str]) -> list[str]:
        """Categories the zone types name that the catalog lacks: a pack of assets not installed."""
        return sorted({f"{n}: {c}" for n, z in self.zone_types.items() for c in z.required + z.typical
                       if c not in categories})


def load_pack(folder: Path) -> tuple[Pack, dict[str, RoomType], dict[str, ZoneType]]:
    meta, rooms, zones = _yaml(folder / "domain.yaml"), _yaml(folder / "room_types.yaml"), _yaml(folder / "zone_types.yaml")
    try:
        pack = Pack(name=meta.get("name", folder.name), description=meta.get("description", folder.name),
                    plan_notes=meta.get("plan_notes") or [], connection_notes=rooms.get("connection_notes") or [],
                    asset_sets=meta.get("asset_sets") or [])
        room_types = {n: RoomType(**v, domain=pack.name) for n, v in (rooms.get("room_types") or {}).items()}
        zone_types = {n: ZoneType(**v, domain=pack.name) for n, v in (zones.get("zone_types") or {}).items()}
    except (TypeError, ValueError) as e:
        raise DomainError(f"domain pack {folder}: {e}") from e
    return pack, room_types, zone_types


def load_domains(config: dict | None = None) -> Domains:
    """Every pack in `domains_dir` (default domains/), or only those listed in `domains`."""
    config = config or {}
    root = resolve(config.get("domains_dir") or "domains")
    wanted = config.get("domains")
    folders = [root / n for n in wanted] if wanted else sorted(p for p in root.iterdir() if p.is_dir()) \
        if root.is_dir() else []
    if not folders:
        raise DomainError(f"no domain packs in {root}")
    packs, room_types, zone_types = [], {}, {}
    for folder in folders:
        if not folder.is_dir():
            raise DomainError(f"domain pack {folder} not found")
        pack, rooms, zones = load_pack(folder)
        for kind, have, new in (("room type", room_types, rooms), ("zone type", zone_types, zones)):
            for n in new:
                if n in have:
                    raise DomainError(f"{kind} {n!r} is in both {have[n].domain} and {pack.name}")
            have.update(new)
        packs.append(pack)
    domains = Domains(packs, room_types, zone_types)
    from spatial_variety.catalog.assets import set_names  # the folders only; nothing is loaded
    from spatial_variety.core.config import assets_dir

    available = set_names(assets_dir(config))
    if available:  # without sv_assets at all, loading the assets fails anyway, with its own message
        domains.check_asset_sets(available)
    return domains
