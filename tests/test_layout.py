"""B2 on a processed synthetic two-room flat (tests/fixtures/flat), with a small made-up catalog.

The flat is 8 x 4 m: room A at x 0..4, room B at x 4..8, a door between them at x = 4 and a window on
room A's south wall. The fixture is written by preprocess/prep_tests/make_gen_fixtures.py.
"""

from collections import defaultdict
from pathlib import Path

import pytest

from spatial_variety.catalog.query import Catalog
from spatial_variety.catalog.store import write_catalog
import numpy as np

from spatial_variety.core.models import (CatalogEntry, DesignedArea, Normalize, ObjectRecord, Opening, Relation,
                                      SceneSummary, SupportSurface, Zone, ZoneRegion)
from spatial_variety.layout.checks import check_layout, doors_connected
from spatial_variety.layout.placement import place_curtain, place_on_floor, place_on_object, place_on_wall
from spatial_variety.layout.render import layout_map
from spatial_variety.layout.state import LayoutError, LayoutState
from spatial_variety.scene.masks import SceneMasks
from spatial_variety.scene.summary import scene_text

FLAT = Path(__file__).parent / "fixtures" / "flat"


def load_flat() -> tuple[SceneSummary, SceneMasks]:
    summary = SceneSummary.model_validate_json((FLAT / "scene.json").read_text())
    return summary, SceneMasks.load(FLAT / "masks.npz", summary.grid)

# id: (category, size, mount, front, top surface height or None)
ITEMS = {
    "t/fridge": ("refrigerator", (0.7, 0.7, 1.8), "floor", "-Y", None),
    "t/counter": ("kitchen_base_cabinet", (0.6, 0.6, 0.9), "floor", "-Y", 0.9),
    "t/hood": ("range_hood", (0.6, 0.5, 0.5), "wall", "-Y", None),
    "t/table": ("table", (1.2, 0.8, 0.75), "floor", None, 0.75),
    "t/chair": ("dining_chair", (0.45, 0.45, 0.85), "floor", "-Y", None),
    "t/mug": ("mug", (0.1, 0.1, 0.1), "on_surface", None, None),
    "t/curtain_set": ("curtain", (2.2, 0.15, 2.5), "wall", "-Y", None),
    "t/curtain_narrow": ("curtain", (1.0, 0.1, 2.4), "wall", "-Y", None),
    "t/curtain_tall": ("curtain", (2.2, 0.1, 3.0), "wall", "-Y", None),
    "t/curtain_short": ("curtain", (2.0, 0.1, 1.3), "wall", "-Y", None),
    "t/curtain_tiny": ("curtain", (2.0, 0.1, 1.0), "wall", "-Y", None),
    "t/curtain_left_a": ("curtain", (0.8, 0.12, 2.4), "wall", "-Y", None),
    "t/curtain_right_a": ("curtain", (0.8, 0.12, 2.4), "wall", "-Y", None),
    "t/enclosure": ("shower_enclosure", (0.9, 0.9, 2.1), "floor", None, None),
    "t/shower": ("shower", (0.3, 0.3, 1.5), "wall", "-Y", None),
}


@pytest.fixture
def state(tmp_path):
    return make_state(tmp_path, *load_flat())


def make_state(tmp_path, summary, masks) -> LayoutState:
    objects, groups = [], defaultdict(list)
    for oid, (cat, (w, d, h), mount, front, top) in ITEMS.items():
        supports = [SupportSurface(height_m=top, area_m2=w * d, min_xy=(-w / 2, -d / 2), max_xy=(w / 2, d / 2))] if top else []
        objects.append(ObjectRecord(id=oid, source="t", package=oid[2:], usd=f"/x/{oid}.usd",
                                    normalize=Normalize(up_axis="Z", meters_per_unit=1.0),
                                    bbox_min=(-w / 2, -d / 2, 0), bbox_max=(w / 2, d / 2, h), size_m=(w, d, h),
                                    support_surfaces=supports))
        groups[cat].append(CatalogEntry(id=oid, category=cat, description=cat, mount=mount, size_m=(w, d, h),
                                        footprint_area_m2=w * d, needs_front=front is not None, front=front,
                                        top_height_m=top, usd=f"/x/{oid}.usd"))
    write_catalog(tmp_path / "catalog", dict(groups))
    # one set, named as the home pack's, so typed home zones take objects from it
    catalog = Catalog(tmp_path / "catalog", names=["home_assets"])
    return LayoutState(summary, masks, catalog, {o.id: o for o in objects})


def room_a(state):
    return next(s.id for s in state.summary.spaces if s.centroid[0] < 4)


def kitchen(state):
    state.add_zone(Zone(id="kitchen", space=room_a(state), function="kitchen",
                        allowed_categories=["refrigerator", "kitchen_base_cabinet", "range_hood", "mug"]))


def test_zone_split_and_allowed_categories(state):
    sa = room_a(state)
    a = state.add_zone(Zone(id="cook", space=sa, function="kitchen", region=ZoneRegion(side="west", fraction=0.5),
                            allowed_categories=["refrigerator"]))
    b = state.add_zone(Zone(id="eat", space=sa, function="dining"))
    assert not (a & b).any() and abs(a.sum() - b.sum()) / b.sum() < 0.3
    with pytest.raises(LayoutError, match="not allowed"):
        place_on_floor(state, "t/table", "cook")


def test_fridge_backs_onto_the_north_wall_and_faces_in(state):
    kitchen(state)
    north = next(w.id for w in state.spaces[room_a(state)].walls if w.side == "north")
    r = place_on_floor(state, "t/fridge", "kitchen", [Relation(kind="against_wall", target=north)])
    assert r.ok, r.reason
    p = r.placement
    assert p.front == "-Y" and p.rect_max[1] > 3.85  # back within a cell or two of the wall at y = 4
    assert "against_wall" in p.satisfied


def test_cabinet_beside_fridge_hood_above_and_mug_on_top(state):
    kitchen(state)
    north = next(w.id for w in state.spaces[room_a(state)].walls if w.side == "north")
    fridge = place_on_floor(state, "t/fridge", "kitchen", [Relation(kind="against_wall", target=north)]).placement
    cab = place_on_floor(state, "t/counter", "kitchen", [Relation(kind="beside", target=fridge.id)])
    assert cab.ok, cab.reason
    c = cab.placement
    assert c.front == fridge.front
    gap = max(fridge.rect_min[0] - c.rect_max[0], c.rect_min[0] - fridge.rect_max[0])
    assert 0 <= gap <= 0.1 and abs(c.rect_max[1] - fridge.rect_max[1]) < 0.06
    hood = place_on_wall(state, "t/hood", "kitchen", relations=[Relation(kind="above", target=c.id)])
    assert hood.ok, hood.reason
    assert hood.placement.z_base == pytest.approx(0.9 + 0.6, abs=1e-6)
    assert abs((hood.placement.rect_min[0] + hood.placement.rect_max[0]) / 2 - (c.rect_min[0] + c.rect_max[0]) / 2) < 0.01
    mug = place_on_object(state, "t/mug", c.id)
    assert mug.ok and mug.placement.z_base == pytest.approx(0.9)
    m = mug.placement
    assert c.rect_min[0] <= m.rect_min[0] and m.rect_max[0] <= c.rect_max[0]
    assert check_layout(state) == []


def test_chair_in_front_of_table_faces_it(state):
    sb = next(s.id for s in state.summary.spaces if s.centroid[0] > 4)
    state.add_zone(Zone(id="dining", space=sb, function="dining"))
    table = place_on_floor(state, "t/table", "dining", [Relation(kind="centered")]).placement
    chair = place_on_floor(state, "t/chair", "dining", [Relation(kind="in_front_of", target=table.id, distance_m=0.2),
                                                        Relation(kind="facing", target=table.id)])
    assert chair.ok, chair.reason
    assert {"facing"} <= set(chair.placement.satisfied)


def test_doors_stay_reachable_when_the_room_fills(state):
    sb = next(s.id for s in state.summary.spaces if s.centroid[0] > 4)
    state.add_zone(Zone(id="store", space=sb, function="storage"))
    placed = 0
    for _ in range(30):
        r = place_on_floor(state, "t/table", "store")
        if not r.ok:
            break
        placed += 1
    assert placed >= 3
    assert doors_connected(state, state.floor_occupancy()) is None
    assert not [i for i in check_layout(state) if i["kind"] in ("blocks_door", "path_blocked")]


def test_failures_explain_themselves(state):
    kitchen(state)
    with pytest.raises(LayoutError, match="unknown object"):
        place_on_floor(state, "t/nothing", "kitchen")
    with pytest.raises(LayoutError, match="place_on_wall"):
        place_on_floor(state, "t/hood", "kitchen")
    r = place_on_object(state, "t/mug", place_on_floor(state, "t/fridge", "kitchen").placement.id)
    assert not r.ok and "no surface" in r.reason


def test_later_objects_keep_out_of_a_front_clearance(state):
    kitchen(state)
    north = next(w.id for w in state.spaces[room_a(state)].walls if w.side == "north")
    fridge = place_on_floor(state, "t/fridge", "kitchen", [Relation(kind="against_wall", target=north)]).placement
    for _ in range(12):  # fill the room with cabinets; none may land in front of the fridge
        if not place_on_floor(state, "t/counter", "kitchen").ok:
            break
    assert not [i for i in check_layout(state) if i["kind"] == "front_unreachable"]
    strip = state.reserved_fronts() & state.floor_occupancy(exclude={fridge.id})
    assert not strip.any()


def test_remove_takes_children_and_map_renders(state):
    kitchen(state)
    cab = place_on_floor(state, "t/counter", "kitchen").placement
    mug = place_on_object(state, "t/mug", cab.id).placement
    assert set(state.remove(cab.id)) == {cab.id, mug.id} and not state.placements
    img = layout_map(state)
    assert img.ndim == 3


def test_objects_stand_flush_with_the_measured_wall(state):
    """The grid leaves a gap; a side at a wall is pushed back to the wall's face."""
    kitchen(state)
    space = state.spaces[room_a(state)]
    north = next(w for w in space.walls if w.side == "north")
    north.face = north.start[1] + 0.07  # as measured: the surface 7 cm behind the grid edge
    fridge = place_on_floor(state, "t/fridge", "kitchen", [Relation(kind="against_wall", target=north.id)]).placement
    assert fridge.rect_max[1] == pytest.approx(north.face - 0.005, abs=1e-3)
    assert not [i for i in check_layout(state) if i["kind"] == "outside_zone"]
    over = place_on_wall(state, "t/hood", "kitchen", north.id, relations=[Relation(kind="above", target=fridge.id)])
    assert not over.ok and "ceiling" in over.reason  # above a 1.8 m fridge it would not fit under the ceiling
    hood = place_on_wall(state, "t/hood", "kitchen", north.id)
    assert hood.ok, hood.reason
    assert hood.placement.rect_max[1] == pytest.approx(north.face - 0.005, abs=1e-3)


def fill_with_counters(state, zone="kitchen", n=20):
    for _ in range(n):
        if not place_on_floor(state, "t/counter", zone).ok:
            break


def test_floor_in_front_of_a_door_stays_clear(state):
    """Door D1 sits in room A's east wall; the 0.9 m in front of it, inside room A, takes nothing."""
    kitchen(state)
    i, j = state.world_to_cell(3.6, 1.97)  # 0.35 m in front of the doorway
    assert state.door_approach[i, j] and state.keep_clear[i, j]
    i, j = state.world_to_cell(2.5, 1.97)  # 1.45 m away: free
    assert not state.door_approach[i, j]
    fill_with_counters(state)
    assert len(state.placements) >= 5
    assert not (state.floor_occupancy() & state.keep_clear).any()
    assert not [x for x in check_layout(state) if x["kind"] in ("blocks_door", "on_main_path")]


def with_second_door(tmp_path) -> LayoutState:
    """The flat with a front door in room A's south wall at x 0.6..1.6."""
    summary, masks = load_flat()
    summary = summary.model_copy(deep=True)
    summary.openings.append(Opening(id="D9", kind="door", center=(1.1, -0.05), width_m=1.0, along="x",
                                    spaces=[room_id(summary), "outside"]))
    g = summary.grid
    i0, i1 = int((0.6 - g.x0) / g.cell), int((1.6 - g.x0) / g.cell)
    j0, j1 = int((-0.15 - g.y0) / g.cell), int((0.1 - g.y0) / g.cell)
    masks.door[i0:i1, j0:j1] = True
    return make_state(tmp_path, summary, masks)


def room_id(summary):
    return next(s.id for s in summary.spaces if s.centroid[0] < 4)


def test_main_path_links_the_doors_of_a_space(tmp_path):
    state = with_second_door(tmp_path)
    assert state.main_path.any()
    path = state.main_path & (state.masks.labels == int(room_a(state)[1:]))
    # The route leaves the front door and reaches the door to room B.
    assert path[state.world_to_cell(1.1, 0.4)] and path[state.world_to_cell(3.7, 1.97)]
    assert path.sum() * state.grid.cell ** 2 < 0.5 * state.spaces[room_a(state)].area_m2
    kitchen(state)
    fill_with_counters(state)
    assert state.placements and not (state.floor_occupancy() & state.keep_clear).any()


def test_zone_from_designed_areas(tmp_path):
    summary, masks = load_flat()
    summary = summary.model_copy(deep=True)
    sid = room_id(summary)
    space = next(s for s in summary.spaces if s.id == sid)
    cells = masks.labels == int(sid[1:])
    xs = summary.grid.x0 + (np.arange(summary.grid.shape[0]) + 0.5) * summary.grid.cell
    west = cells & (xs < 2.0)[:, None]
    masks.areas = np.where(west, 1, np.where(cells, 2, 0)).astype(np.int32)
    space.areas = [DesignedArea(id=f"{sid}.A1", label=1, room_type="kitchen", area_m2=7.7,
                                bbox_min=(0.1, 0.1), bbox_max=(2.0, 3.95)),
                   DesignedArea(id=f"{sid}.A2", label=2, room_type="unknown", area_m2=7.7,
                                bbox_min=(2.0, 0.1), bbox_max=(3.95, 3.95))]
    state = make_state(tmp_path, summary, masks)
    z = state.add_zone(Zone(id="eat", space=sid, function="dining", region=ZoneRegion(areas=[f"{sid}.A2"])))
    assert z.any() and not (z & west).any() and (z == (cells & ~west)).all()
    with pytest.raises(LayoutError, match="not areas of"):
        state.add_zone(Zone(id="x", space=sid, function="x", region=ZoneRegion(areas=["S9.A1"])))
    text = scene_text(summary)
    assert "designed as kitchen" in text and "unnamed floor" in text


# ---- curtains: window N1 in room A's south wall, x 1.0..2.55, sill 0.9 m, top 2.0 m; room 2.6 m tall
def bedroom(state):
    state.add_zone(Zone(id="bed", space=room_a(state), function="bedroom", allowed_categories=["curtain"]))


def test_curtain_set_is_centred_over_the_window_and_stands_above_the_floor(state):
    bedroom(state)
    r = place_curtain(state, "t/curtain_set", "bed", "N1")
    assert r.ok, r.reason
    p = r.placement
    assert p.rect_min[0] <= 1.0 and p.rect_max[0] >= 2.55  # covers the whole window
    assert abs((p.rect_min[0] + p.rect_max[0]) / 2 - 1.77) < 0.01  # centred on it
    assert 0 < p.z_base <= 0.02  # just above the floor, never in it
    assert p.z_base + p.height_m >= 2.05  # top edge above the window's top
    assert p.front == "+Y" and p.rect_min[1] < 0.05  # hangs against the south wall, facing in


def test_curtain_failures_say_why(state):
    bedroom(state)
    assert "narrower" in place_curtain(state, "t/curtain_narrow", "bed", "N1").reason
    assert "room only" in place_curtain(state, "t/curtain_tall", "bed", "N1").reason
    assert "sill" in place_curtain(state, "t/curtain_tiny", "bed", "N1").reason
    with pytest.raises(LayoutError, match="place_curtain"):
        place_on_wall(state, "t/curtain_set", "bed")
    with pytest.raises(LayoutError, match="not a window"):
        place_curtain(state, "t/curtain_set", "bed", "D1")


def test_short_curtain_hangs_from_above_the_window_past_the_sill(state):
    bedroom(state)
    p = place_curtain(state, "t/curtain_short", "bed", "N1").placement
    assert p.z_base + p.height_m == pytest.approx(2.15)
    assert p.z_base <= 0.9


def test_left_and_right_panels_frame_the_window_from_inside(state):
    """Facing the south window from the room, left is east (+X)."""
    bedroom(state)
    left = place_curtain(state, "t/curtain_left_a", "bed", "N1").placement
    assert left.rect_min[0] < 2.55 < left.rect_max[0]  # reaches into the window past its east edge
    second = place_curtain(state, "t/curtain_right_a", "bed", "N1")
    assert not second.ok and "one per window" in second.reason
    state.remove(left.id)
    right = place_curtain(state, "t/curtain_right_a", "bed", "N1").placement
    assert right.rect_min[0] < 1.0 < right.rect_max[0]  # ... and past its west edge
    assert right.rect_max[0] < left.rect_min[0]  # the middle of the window stays open


def test_a_wall_item_inside_its_target_hangs_in_its_hollow(state):
    """A shower inside its enclosure: on a wall the enclosure stands against, within it, under its top."""
    state.add_zone(Zone(id="bath", space=room_a(state), function="bathroom",
                        allowed_categories=["shower_enclosure", "shower"]))
    box = place_on_floor(state, "t/enclosure", "bath", [Relation(kind="in_corner")]).placement
    r = place_on_wall(state, "t/shower", "bath", relations=[Relation(kind="inside", target=box.id)])
    assert r.ok, r.reason
    p = r.placement
    assert p.parent == box.id and "inside" in p.satisfied
    assert all(box.rect_min[k] - 0.15 <= p.rect_min[k] and p.rect_max[k] <= box.rect_max[k] + 0.15 for k in (0, 1))
    assert box.z_base <= p.z_base and p.z_base + p.height_m <= box.z_base + box.height_m
    assert not [i for i in check_layout(state) if i["kind"] == "overlap"]


def test_wall_items_on_one_wall_clash_whatever_their_depth():
    from spatial_variety.core.models import Placement
    from spatial_variety.layout.checks import boxes_overlap

    def wall_item(pid, x0, x1, y0, y1, z0, h, front="-Y"):
        return Placement(id=pid, object_id=pid, category="x", zone="z", mount="wall", position=(0, 0, 0),
                         yaw_deg=0, z_base=z0, rect_min=(x0, y0), rect_max=(x1, y1), height_m=h, front=front)

    painting = wall_item("a", 0.0, 0.8, 4.58, 4.62, 1.5, 0.9)  # flat on the wall
    lamp = wall_item("b", 0.3, 0.5, 4.40, 4.55, 1.8, 0.3)  # deeper, standing off the wall, same patch
    assert boxes_overlap(painting, lamp)
    assert not boxes_overlap(painting, wall_item("c", 1.0, 1.4, 4.40, 4.55, 1.8, 0.3))  # beside it
    assert not boxes_overlap(painting, wall_item("d", 0.3, 0.5, 4.40, 4.55, 1.8, 0.3, "+Y"))  # other wall
