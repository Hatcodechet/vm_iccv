"""Placement rules (configs/placement_rules.yaml): hard relations refuse, preferences fall back, `on` limits parents."""

import pytest

from spatial_variety.agent.tools import Toolbox
from spatial_variety.core.config import PROJECT_ROOT
from spatial_variety.core.models import CatalogEntry, Relation, Zone
from spatial_variety.layout.checks import check_layout
from spatial_variety.layout.placement import place_on_floor, place_on_object, place_on_wall
from spatial_variety.layout.rules import Rules
from spatial_variety.layout.state import LayoutError
from tests.test_layout import load_flat, make_state, room_a

RULES = {
    "kinds": {"counter": {"category": "kitchen_base_cabinet", "mount": "floor"}},
    "rules": {
        "dining_chair": {"hard": [{"kind": "near", "target": "table", "distance_m": 0.1},
                                  {"kind": "facing", "target": "table"}]},
        "mug": {"on": ["table"]},
        "range_hood": {"hard": [{"kind": "above", "target": "counter"}]},
        "refrigerator": {"prefer": [[{"kind": "beside", "target": "counter"}], ["against_wall"]]},
    },
}


@pytest.fixture
def state(tmp_path):
    st = make_state(tmp_path, *load_flat())
    st.rules = Rules.from_dict(RULES)
    st.add_zone(Zone(id="room", space=room_a(st), function="kitchen and dining"))
    return st


def test_hard_rule_sets_the_order_and_the_position(state):
    with pytest.raises(LayoutError, match="place a table first"):
        place_on_floor(state, "t/chair", "room")
    table = place_on_floor(state, "t/table", "room", []).placement
    r = place_on_floor(state, "t/chair", "room")  # no relations from the agent: the rule supplies them
    assert r.ok, r.reason
    chair = r.placement
    assert {"near", "facing"} <= set(chair.satisfied)
    assert any(x.kind == "facing" and x.target == table.id for x in chair.relations)
    gap = max(table.rect_min[0] - chair.rect_max[0], chair.rect_min[0] - table.rect_max[0],
              table.rect_min[1] - chair.rect_max[1], chair.rect_min[1] - table.rect_max[1])
    assert gap <= 0.5


def test_on_rule_limits_the_parent(state):
    with pytest.raises(LayoutError, match="goes only on table"):
        place_on_floor(state, "t/mug", "room")
    counter = place_on_floor(state, "t/counter", "room").placement
    with pytest.raises(LayoutError, match="goes only on table"):
        place_on_object(state, "t/mug", counter.id)
    table = place_on_floor(state, "t/table", "room").placement
    assert place_on_object(state, "t/mug", table.id).ok


def test_wall_object_goes_above_its_target_by_itself(state):
    with pytest.raises(LayoutError, match="place a counter first"):
        place_on_wall(state, "t/hood", "room")
    north = next(w.id for w in state.spaces[room_a(state)].walls if w.side == "north")
    c = place_on_floor(state, "t/counter", "room", [Relation(kind="against_wall", target=north)]).placement
    r = place_on_wall(state, "t/hood", "room")
    assert r.ok, r.reason
    hood = r.placement
    assert "above" in hood.satisfied
    assert c.rect_min[0] - 0.06 <= hood.rect_min[0] and hood.rect_max[0] <= c.rect_max[0] + 0.06  # over it


def test_preference_puts_the_fridge_beside_the_counter(state):
    north = next(w.id for w in state.spaces[room_a(state)].walls if w.side == "north")
    c = place_on_floor(state, "t/counter", "room", [Relation(kind="against_wall", target=north)]).placement
    f = place_on_floor(state, "t/fridge", "room").placement
    assert "beside" in f.satisfied
    gap = max(c.rect_min[0] - f.rect_max[0], f.rect_min[0] - c.rect_max[0])
    assert 0 <= gap <= 0.1


def test_preference_falls_back_when_its_target_is_missing(state):
    f = place_on_floor(state, "t/fridge", "room")  # no counter: the next option, against a wall
    assert f.ok and "against_wall" in f.placement.satisfied


def test_check_reports_a_broken_rule_and_the_zone_lists_the_rules(state):
    table = place_on_floor(state, "t/table", "room").placement
    chair = place_on_floor(state, "t/chair", "room").placement
    assert not [i for i in check_layout(state) if i["kind"] == "rule"]
    state.remove(table.id)
    issues = [i for i in check_layout(state) if i["kind"] == "rule"]
    assert issues and issues[0]["placements"] == [chair.id]
    text = Toolbox(state).zone_text("room")
    assert "dining_chair: must be near table and facing table" in text and "mug: only on table" in text


def entry(cat, desc, mount="floor"):
    return CatalogEntry(id=f"s/{desc.replace(' ', '_')}_001", category=cat, description=desc, mount=mount,
                        size_m=(1, 1, 1), footprint_area_m2=1, needs_front=False, usd="x.usd")


def test_shipped_rules_pick_the_specific_kind():
    rules = Rules.load(PROJECT_ROOT / "configs" / "placement_rules.yaml")
    assert rules.rule_for(entry("table", "coffee table")).kind == "coffee_table"
    assert rules.rule_for(entry("table", "dining table")) is None
    assert rules.rule_for(entry("chair", "dining chair")).kind == "dining_chair"
    assert rules.rule_for(entry("sofa", "armchair")).kind == "armchair"
    assert rules.rule_for(entry("sofa", "sofa")).kind == "sofa"
    assert rules.rule_for(entry("television", "television", "wall")).kind == "wall_tv"
    assert rules.is_kind(entry("kitchen_base", "kitchen base"), "counter")
    assert not rules.is_kind(entry("kitchen_cabinet", "kitchen cabinet"), "counter")  # the tall one
    assert not rules.is_kind(entry("kitchen_wall_cabinet", "kitchen cabinet wall mounted", "wall"), "counter")
    assert rules.rule_for(entry("gas_stove", "gas stove", "on_surface")).on == ["counter"]


def test_above_if_present_keeps_the_target_direction(state):
    state.rules = Rules.from_dict({"kinds": RULES["kinds"], "rules": {
        "range_hood": {"hard_if_present": [{"kind": "above", "target": "counter"}]}}})
    free = place_on_wall(state, "t/hood", "room")  # no counter: any wall will do
    assert free.ok and not free.placement.satisfied
    state.remove(free.placement.id)
    walls = {w.side: w.id for w in state.spaces[room_a(state)].walls}
    # A counter in the north-west corner also touches the west wall with its side.
    c = place_on_floor(state, "t/counter", "room", [Relation(kind="against_wall", target=walls["north"]),
                                                     Relation(kind="in_corner")]).placement
    assert c.front == "-Y" and c.rect_min[0] < 0.2
    hood = place_on_wall(state, "t/hood", "room").placement
    assert hood.front == c.front and "above" in hood.satisfied  # on the north wall, not the west one


def test_holds_limits_what_goes_on_an_object(state):
    state.rules = Rules.from_dict({"rules": {"kitchen_base_cabinet": {"holds": ["table"]}}})
    counter = place_on_floor(state, "t/counter", "room").placement
    with pytest.raises(LayoutError, match="holds only table"):
        place_on_object(state, "t/mug", counter.id)
    table = place_on_floor(state, "t/table", "room").placement
    mug = place_on_object(state, "t/mug", table.id).placement  # the table holds anything
    assert mug.parent == table.id
    state.placements[mug.id].parent = counter.id
    assert any(i["kind"] == "rule" and "may not stand on" in i["message"] for i in check_layout(state))
    assert "holds only table" in "\n".join(state.rules.describe())


def test_spacing_keeps_wall_objects_of_a_kind_apart(tmp_path):
    st = make_state(tmp_path, *load_flat())
    st.rules = Rules.from_dict({"rules": {"range_hood": {"spacing_m": 0.8}}})
    st.add_zone(Zone(id="room", space=room_a(st), function="kitchen"))
    north = next(w.id for w in st.spaces[room_a(st)].walls if w.side == "north")
    a = place_on_wall(st, "t/hood", "room", north).placement
    r = place_on_wall(st, "t/hood", "room", north)
    assert r.ok, r.reason
    b = r.placement
    assert max(a.rect_min[0] - b.rect_max[0], b.rect_min[0] - a.rect_max[0]) >= 0.8 - 1e-6


def test_rearrange_places_again_what_went_in_too_early(state):
    from spatial_variety.layout.rearrange import rearrange
    walls = {w.side: w.id for w in state.spaces[room_a(state)].walls}
    f = place_on_floor(state, "t/fridge", "room", [Relation(kind="against_wall", target=walls["south"])]).placement
    assert "beside" not in f.satisfied  # no counter yet
    place_on_floor(state, "t/counter", "room", [Relation(kind="against_wall", target=walls["north"])])
    moved = rearrange(state, ["room"])
    assert moved and moved[0].startswith(f.id)
    again = state.placements[f.id]  # same id, new spot
    assert "beside" in again.satisfied


def test_rearrange_leaves_a_layout_placed_in_order_as_it_is(state):
    from spatial_variety.layout.rearrange import rearrange
    north = next(w.id for w in state.spaces[room_a(state)].walls if w.side == "north")
    place_on_floor(state, "t/counter", "room", [Relation(kind="against_wall", target=north)])
    place_on_floor(state, "t/fridge", "room")
    before = {p.id: (p.rect_min, p.rect_max) for p in state.placements.values()}
    assert rearrange(state, ["room"]) == []
    assert {p.id: (p.rect_min, p.rect_max) for p in state.placements.values()} == before


def test_a_floor_object_that_does_not_fit_names_the_models_that_would(tmp_path, monkeypatch):
    import tests.test_layout as tl
    from spatial_variety.layout.placement import fitting_models
    for oid, size in {"t/bed_huge": (9.0, 9.0, 0.5), "t/bed_double": (1.6, 2.0, 0.5),
                      "t/bed_single": (0.9, 2.0, 0.5), "t/bed_vast": (8.0, 8.0, 0.5)}.items():
        monkeypatch.setitem(tl.ITEMS, oid, ("bed", size, "floor", None, None))
    st = make_state(tmp_path, *load_flat())
    st.add_zone(Zone(id="room", space=room_a(st), function="bedroom"))
    assert not place_on_floor(st, "t/bed_huge", "room").ok
    before = (dict(st.placements), st._next_id)
    fits, tried = fitting_models(st, "t/bed_huge", "room")
    assert [e.id for e in fits] == ["t/bed_double", "t/bed_single"]  # the closest in size first; t/bed_vast fails too
    assert tried == 3
    assert (dict(st.placements), st._next_id) == before  # nothing placed

    box = Toolbox(st)
    box.begin("furnish", ["room"])
    box.floor_budget = 10.0  # let the huge bed through to the engine
    text, _ = box.call("place_on_floor", {"object_id": "t/bed_huge"})
    assert text.startswith("FAILED") and "t/bed_double" in text and "t/bed_single" in text
    assert {"t/bed_double", "t/bed_single"} <= box.seen["room"]  # offered: they may be placed now


def test_a_ceiling_lamp_hangs_from_the_ceiling_above_the_robot_one_per_zone(tmp_path, monkeypatch):
    import tests.test_layout as tl
    from spatial_variety.layout.placement import place_on_ceiling
    monkeypatch.setitem(tl.ITEMS, "t/lamp", ("chandelier", (0.6, 0.6, 0.5), "ceiling", None, None))
    monkeypatch.setitem(tl.ITEMS, "t/lamp_long", ("chandelier", (0.6, 0.6, 0.9), "ceiling", None, None))
    st = make_state(tmp_path, *load_flat())  # ceiling 2.6 m
    st.rules = Rules.from_dict({"kinds": {"ceiling_lamp": {"category": ["chandelier"]}},
                                "rules": {"ceiling_lamp": {"per_zone": 1}}})
    space = room_a(st)
    st.add_zone(Zone(id="a", space=space, function="living", region={"side": "west", "fraction": 0.5}))
    st.add_zone(Zone(id="b", space=space, function="kitchen"))
    long = place_on_ceiling(st, "t/lamp_long", "a")
    assert not long.ok and "robot" in long.reason  # down to 1.7 m: under the robot's 2 m
    table = place_on_floor(st, "t/table", "a").placement
    p = place_on_ceiling(st, "t/lamp", "a", [Relation(kind="above", target=table.id)]).placement
    floor = st.floor_z()
    assert p.mount == "ceiling" and p.z_base + p.height_m - floor == pytest.approx(2.6)
    assert (p.rect_min[0] + p.rect_max[0]) / 2 == pytest.approx((table.rect_min[0] + table.rect_max[0]) / 2)
    assert not st.is_floor_level(p)  # takes no floor
    with pytest.raises(LayoutError, match="at most 1"):
        place_on_ceiling(st, "t/lamp", "a")  # a second one in the same zone
    assert place_on_ceiling(st, "t/lamp", "b").ok  # the other zone of the open space has its own


def test_wall_objects_stay_below_the_wall_reach_under_a_high_ceiling(tmp_path):
    summary, masks = load_flat()
    summary.ceiling_height_m = 3.5
    st = make_state(tmp_path, summary, masks)
    st.add_zone(Zone(id="room", space=room_a(st), function="kitchen"))
    north = next(w.id for w in st.spaces[room_a(st)].walls if w.side == "north")
    r = place_on_wall(st, "t/hood", "room", north, height_m=2.5)  # top at 3.0 m
    assert not r.ok and "2.80 m wall reach" in r.reason
    assert place_on_wall(st, "t/hood", "room", north, height_m=1.5).ok


def test_models_offered_instead_keep_the_kind(tmp_path, monkeypatch):
    import tests.test_layout as tl
    from spatial_variety.layout.placement import fitting_models
    for oid, desc in {"t/coffee_a": "coffee table", "t/coffee_b": "coffee table", "t/dining_a": "dining table"}.items():
        monkeypatch.setitem(tl.ITEMS, oid, ("table", (0.8, 0.8, 0.4), "floor", None, None))
    st = make_state(tmp_path, *load_flat())
    st.add_zone(Zone(id="room", space=room_a(st), function="living"))
    for e in st.catalog.objects("table"):  # make_state labels by category; give these their descriptions
        e.description = {"t/coffee_a": "coffee table", "t/coffee_b": "coffee table", "t/dining_a": "dining table"}.get(e.id, e.description)
    st.rules = Rules.from_dict({"kinds": {"coffee_table": {"category": "table", "keyword": ["coffee"]},
                                          "dining_table": {"category": "table", "keyword": ["dining"]}}})
    fits, _ = fitting_models(st, "t/coffee_a", "room")
    assert [e.id for e in fits] == ["t/coffee_b"]  # not the dining table, nor the plain t/table


def test_a_surface_takes_a_few_things_by_its_area(state):
    t = place_on_floor(state, "t/table", "room").placement  # 1.2 x 0.8 m: 0.96 m2 -> at most 4
    placed = [place_on_object(state, "t/mug", t.id).ok for _ in range(6)]
    assert placed == [True] * 4 + [False] * 2
    r = place_on_object(state, "t/mug", t.id)
    assert "is full" in r.reason
