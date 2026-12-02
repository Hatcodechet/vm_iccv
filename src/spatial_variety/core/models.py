"""Records passed between pipeline steps as JSON lines.

All lengths are metres in the asset's normalised frame: Z up, origin and orientation as authored.
To place an asset, apply `ObjectRecord.normalize` first, then the placement transform.
"""

from typing import Literal

from pydantic import BaseModel, Field

SCHEMA_VERSION = 1

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


class Normalize(BaseModel):
    """How the authored stage maps into the normalised frame."""

    up_axis: str  # as authored: "Y" or "Z"
    meters_per_unit: float


class SupportSurface(BaseModel):
    """An upward-facing flat area where smaller things can rest."""

    height_m: float  # above the object's bottom
    area_m2: float
    min_xy: Vec2
    max_xy: Vec2


class ObjectRecord(BaseModel):
    schema_version: int = SCHEMA_VERSION
    id: str  # "<source>/<package>", stable across rescans
    source: str
    package: str
    usd: str  # absolute path of the main USD file
    content_hash: str | None = None  # from the package definition, to spot changed assets
    license: str | None = None
    thumbnail: str | None = None  # for human review only

    normalize: Normalize
    default_prim: str | None = None
    bbox_min: Vec3
    bbox_max: Vec3
    size_m: Vec3
    footprint: list[Vec2] = Field(default_factory=list)  # convex hull of the top-down outline
    footprint_area_m2: float = 0.0
    support_surfaces: list[SupportSurface] = Field(default_factory=list)
    triangles: int = 0

    mass_kg: float | None = None
    rigid_bodies: int = 0
    colliders: int = 0
    joints: int = 0
    lights: int = 0

    labels: list[str] = Field(default_factory=list)  # semantic labels authored in the USD
    materials: list[str] = Field(default_factory=list)  # readable material names only
    parts: list[str] = Field(default_factory=list)  # readable mesh names only
    validation_passed: list[str] = Field(default_factory=list)  # SimReady features that passed
    warnings: list[str] = Field(default_factory=list)


Mount = Literal["floor", "wall", "ceiling", "on_surface"]


class Annotation(BaseModel):
    """What an object is, written once per object (A2) and reviewed by a person."""

    schema_version: int = SCHEMA_VERSION
    id: str
    content_hash: str | None = None  # of the object when annotated; a mismatch marks the note stale
    category: str  # a specific kind of thing, snake_case: "chopstick_holder", never "kitchenware"
    description: str  # one short sentence that tells objects of the same category apart
    mount: Mount  # how it is normally placed
    needs_front: bool  # whether it has a front that should face somewhere
    size_plausible: bool  # False when the measured size does not fit what it is
    note: str | None = None
    author: str = "claude"


class CatalogEntry(BaseModel):
    """One object as the layout agent sees it."""

    id: str
    category: str
    description: str
    mount: Mount
    size_m: Vec3
    footprint_area_m2: float
    needs_front: bool
    front: str | None = None  # "+X", "-X", "+Y", "-Y" or None while unknown (A3)
    top_height_m: float | None = None  # highest support surface big enough to hold something
    mass_kg: float | None = None
    size_plausible: bool = True
    note: str | None = None
    usd: str
    asset_set: str = Field("", exclude=True)  # the set it came from, given when loaded; never written


class CategorySummary(BaseModel):
    name: str
    count: int
    mounts: list[Mount]


Direction = Literal["+X", "-X", "+Y", "-Y"]


class FrontRecord(BaseModel):
    """Which way an object's front faces in its normalised frame (A3)."""

    schema_version: int = SCHEMA_VERSION
    id: str
    front: Direction | None  # None when nothing settles it
    method: Literal["override", "source_convention", "geometry", "none"] = "none"
    rule: str | None = None  # geometric cue for the category, from data/catalog/front_rules.json
    geometry_front: Direction | None = None  # what geometry alone says, to spot disagreements
    margin: float = 0.0  # how far the geometric winner beat the runner-up
    reason: str = ""
    scores: dict[str, float] = Field(default_factory=dict)
    symmetry: dict[str, float] = Field(default_factory=dict)  # mirror overlap across X and Y


Side = Literal["north", "south", "east", "west"]  # +Y is north, +X is east


class Grid(BaseModel):
    """Top-down raster shared by all scene masks: cell (i, j) covers x = x0 + i*cell, y = y0 + j*cell."""

    x0: float
    y0: float
    cell: float
    shape: tuple[int, int]  # (nx, ny)


class Opening(BaseModel):
    id: str  # "D1" for doors, "N1" for windows
    kind: Literal["door", "window"]
    center: Vec2
    width_m: float
    along: Literal["x", "y"]  # direction of the wall it sits in
    spaces: list[str]  # space ids it touches; "outside" when only one side is a space
    sill_m: float | None = None  # windows: bottom above the floor
    top_m: float | None = None  # windows: top above the floor


class WallSegment(BaseModel):
    id: str  # "S1.W3"
    side: Side  # which side of the space the wall is on
    start: Vec2
    end: Vec2
    length_m: float
    openings: list[str] = Field(default_factory=list)  # ids of doors and windows on this wall
    # Where the wall surface really is, on the axis across the wall (y for north/south walls). The
    # segment itself runs along the edge of the free grid, which sits 5-10 cm in front of the
    # surface; objects are pushed back to `face`. None: not measured (no wall surface found).
    face: float | None = None


class DesignedArea(BaseModel):
    """Part of a space that the scene's designer named, from a rooms.json (the floor plan's, or --rooms).

    The areas of a space cover it completely. `room_type` "unknown" is floor the designer left
    unnamed: a passage, a gap between rooms, or free floor that may take any fitting use.
    """

    id: str  # "S1.A2"
    label: int  # value of this area in masks.npz `areas`
    room_type: str  # "living room", "kitchen", ..., "unknown"
    area_m2: float
    bbox_min: Vec2
    bbox_max: Vec2


class Space(BaseModel):
    """A floor area enclosed by walls. Open-plan areas stay one space; the agent zones them."""

    id: str  # "S1"
    area_m2: float
    bbox_min: Vec2
    bbox_max: Vec2
    centroid: Vec2
    walls: list[WallSegment]
    openings: list[str]
    neighbors: list[str]  # spaces reachable through a door
    areas: list[DesignedArea] = Field(default_factory=list)  # empty when the scene came without rooms


class SceneSummary(BaseModel):
    schema_version: int = SCHEMA_VERSION
    name: str
    usd: str
    floor_z: float
    ceiling_height_m: float | None
    grid: Grid
    spaces: list[Space]
    openings: list[Opening]
    warnings: list[str] = Field(default_factory=list)


class ZoneRegion(BaseModel):
    """Part of a space: designed areas by id, or else the band reaching `fraction` of its extent in
    from `side`. Neither: the rest of the space."""

    side: Side | None = None
    fraction: float = 1.0
    areas: list[str] = Field(default_factory=list)  # DesignedArea ids, e.g. ["S1.A1", "S1.A3"]


class Zone(BaseModel):
    """A functional area the agent plans: a whole space, or part of an open-plan one."""

    id: str  # e.g. "kitchen"
    space: str  # "S1"
    function: str  # free text from the agent, e.g. "kitchen"
    zone_type: str | None = None  # a zone type of the domain packs (domains/*/zone_types.yaml); None: none fits
    region: ZoneRegion = Field(default_factory=ZoneRegion)
    allowed_categories: list[str] = Field(default_factory=list)  # empty: anything
    required_categories: list[str] = Field(default_factory=list)
    # How many of a kind the zone may hold, from the request (a home kitchen: one counter, one fridge);
    # a key is a category or a kind of configs/placement_rules.yaml (`counter`). Missing: no limit.
    max_counts: dict[str, int] = Field(default_factory=dict)


RelationKind = Literal["against_wall", "in_corner", "facing", "near", "beside", "in_front_of",
                       "centered", "away_from_doors", "above", "inside"]


class Relation(BaseModel):
    kind: RelationKind
    target: str | None = None  # placement id, wall id ("S1.W3"), or "center"
    distance_m: float | None = None


class Placement(BaseModel):
    id: str  # "p1"
    object_id: str  # catalog id
    category: str
    zone: str
    mount: Mount
    position: Vec3  # world position of the asset's origin
    yaw_deg: int  # 0, 90, 180 or 270, counter-clockwise about +Z
    z_base: float  # world height of the object's bottom
    rect_min: Vec2  # world top-down box of the object
    rect_max: Vec2
    height_m: float
    front: Direction | None = None  # world direction the front faces
    parent: str | None = None  # placement it stands on
    relations: list[Relation] = Field(default_factory=list)
    satisfied: list[str] = Field(default_factory=list)  # relation kinds the position met
    asked: list[Relation] | None = None  # the agent's own relations (`relations` adds the rule's); None: not kept


class Layout(BaseModel):
    schema_version: int = SCHEMA_VERSION
    scene: str
    zones: list[Zone] = Field(default_factory=list)
    placements: list[Placement] = Field(default_factory=list)


class RejectedRecord(BaseModel):
    schema_version: int = SCHEMA_VERSION
    id: str
    source: str
    package: str
    usd: str | None = None
    reason: str
