"""Reading an empty scene, on a synthetic flat: two rooms split by a wall with a door, a window,
an open doorway."""

import pytest

from spatial_variety.scene.reader import SceneSettings, read_scene
from spatial_variety.scene.rooms import add_designed_areas
from spatial_variety.scene.summary import scene_text
from tests.usd_fixtures import add_box, new_stage

WALL_T = 0.1
H = 2.6


def flat(tmp_path, with_door=True):
    """8 x 4 m flat: room A is x 0..4, room B x 4..8. The wall at x=4 has a 0.9 m doorway at y 1.5..2.4."""
    stage = new_stage(tmp_path / "flat.usda")
    add_box(stage, "/Model/floor/Slab", (-0.2, -0.2, -0.1), (8.2, 4.2, 0.0))
    add_box(stage, "/Model/ceiling/Slab", (-0.2, -0.2, H), (8.2, 4.2, H + 0.1))
    walls = {
        "south": ((-0.1, -0.1, 0), (8.1, 0.0, H)), "north": ((-0.1, 4.0, 0), (8.1, 4.1, H)),
        "west": ((-0.1, 0, 0), (0.0, 4, H)), "east": ((8.0, 0, 0), (8.1, 4, H)),
        "mid_a": ((4.0, 0, 0), (4.1, 1.5, H)), "mid_b": ((4.0, 2.4, 0), (4.1, 4, H)),
        "mid_top": ((4.0, 1.5, 2.1), (4.1, 2.4, H)),
    }
    for name, (lo, hi) in walls.items():
        add_box(stage, f"/Model/wall/{name}", lo, hi)
    if with_door:
        # Only the frame sides are modelled, as in the Kujiale scenes: the doorway itself is open.
        add_box(stage, "/Model/door_0000/frame_l", (3.98, 1.45, 0), (4.12, 1.52, 2.1))
        add_box(stage, "/Model/door_0000/frame_r", (3.98, 2.38, 0), (4.12, 2.45, 2.1))
    add_box(stage, "/Model/window_0000/glass", (1.0, -0.06, 0.9), (2.5, -0.04, 2.0))
    return stage


@pytest.fixture
def reading(tmp_path):
    return read_scene(flat(tmp_path), "flat", "flat.usda", SceneSettings())


def test_rooms_split_at_the_door_and_connect_through_it(reading):
    summary, masks = reading
    assert len(summary.spaces) == 2
    assert all(abs(s.area_m2 - 16) < 2 for s in summary.spaces)
    [door] = [o for o in summary.openings if o.kind == "door"]
    assert sorted(door.spaces) == ["S1", "S2"] and door.along == "y"
    assert door.width_m == pytest.approx(1.0, abs=0.15)  # frame included
    assert summary.ceiling_height_m == pytest.approx(H, abs=0.02)


def test_window_sits_on_the_south_wall(reading):
    summary, _ = reading
    [win] = [o for o in summary.openings if o.kind == "window"]
    assert win.width_m == pytest.approx(1.5, abs=0.15) and win.along == "x"
    assert win.sill_m == pytest.approx(0.9, abs=0.02)
    room_a = next(s for s in summary.spaces if s.centroid[0] < 4)
    south = [w for w in room_a.walls if w.side == "south"]
    assert any(win.id in w.openings for w in south)
    assert not any(win.id in w.openings for w in room_a.walls if w.side != "south")


def test_wall_faces_are_the_real_surfaces(reading):
    """Segments run on the grid in front of the wall; `face` is the surface itself, never past it."""
    summary, _ = reading
    room_a = next(s for s in summary.spaces if s.centroid[0] < 4)
    surface = {"south": 0.0, "north": 4.0, "west": 0.0, "east": 4.0}
    into_room = {"south": 1, "north": -1, "west": 1, "east": -1}
    for side in surface:
        walls = [w for w in room_a.walls if w.side == side and w.length_m > 1]
        assert walls, side
        for w in walls:
            assert w.face is not None, w.id
            off = (w.face - surface[side]) * into_room[side]  # how far in front of the surface
            assert 0 <= off <= 0.011, (w.id, w.face)
            line = w.start[1] if side in ("north", "south") else w.start[0]
            assert abs(line - w.face) >= 0.03  # the grid edge is clearly off the wall


def test_designed_rooms_become_areas_that_cover_each_space(reading):
    """Room B is one space; the designer split it into a kitchen and an unnamed strip."""
    summary, masks = reading
    rooms = [{"room_type": "bedroom", "polygon": [[0, 0], [4, 0], [4, 4], [0, 4]]},
             {"room_type": "kitchen", "polygon": [[4, 0], [6.5, 0], [6.5, 4], [4, 4]]},
             {"room_type": "unknown", "polygon": [[6.5, 0], [8, 0], [8, 4], [6.5, 4]]}]
    report = add_designed_areas(summary, masks, rooms)
    assert report["spaces_with_areas"] == 2
    a = next(s for s in summary.spaces if s.centroid[0] < 4)
    b = next(s for s in summary.spaces if s.centroid[0] > 4)
    assert [x.room_type for x in a.areas] == ["bedroom"]
    assert sorted(x.room_type for x in b.areas) == ["kitchen", "unknown"]
    for sp in (a, b):
        cells = masks.labels == int(sp.id[1:])
        assert (masks.areas[cells] > 0).all()  # every cell of the space belongs to an area
        assert abs(sum(x.area_m2 for x in sp.areas) - sp.area_m2) < 0.05
    unknown = next(x for x in b.areas if x.room_type == "unknown")
    assert unknown.bbox_min[0] == pytest.approx(6.5, abs=0.06)


def test_without_door_names_the_rooms_merge_and_warn(tmp_path):
    summary, _ = read_scene(flat(tmp_path, with_door=False), "flat", "flat.usda", SceneSettings())
    assert len(summary.spaces) == 1  # the open doorway joins them; nothing marks it as a door
    assert any("no door prims" in w for w in summary.warnings)


def test_text(reading):
    summary, _ = reading
    text = scene_text(summary)
    assert "S1" in text and "door D1" in text and "+Y is north" in text
