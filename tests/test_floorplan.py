"""The floor plan from a prompt, with a scripted model: program checks, layout, GLB -> USD, reading it back."""

import json

import pytest

from spatial_variety.agent.llm import Reply, ToolCall
from spatial_variety.scene.reader import SceneSettings, read_scene
from spatial_variety.scene.rooms import add_designed_areas
from spatial_variety.floorplan.build import build_meshes, export_glb, glb_to_usd
from spatial_variety.floorplan.plan import (PlanSettings, check_program, layout_program, load_rooms,
                                              make_plan, resolve_plan)
from spatial_variety.agent.trace import Trace
from spatial_variety.usd.stage import open_stage


def rect(x, y, w, d):
    return {"x": x, "y": y, "width": w, "depth": d}


# Living room open to the kitchen; a hall leads to a bedroom and a bathroom; entrance into the hall.
FLAT = {
    "rooms": [
        {"name": "living", "room_type": "living room", "rects": [rect(0, 0, 5, 4)]},
        {"name": "kitchen", "room_type": "kitchen", "rects": [rect(5, 0, 3, 4)]},
        {"name": "hall", "room_type": "unknown", "rects": [rect(0, 4, 8, 1.8)]},
        {"name": "bedroom", "room_type": "bedroom", "rects": [rect(0, 5.8, 4, 3.6)]},
        {"name": "bath", "room_type": "bathroom", "rects": [rect(4, 5.8, 2.5, 2.4)]},
    ],
    "connections": [
        {"rooms": ["living", "kitchen"], "kind": "open"},
        {"rooms": ["living", "hall"], "kind": "door"},
        {"rooms": ["hall", "bedroom"], "kind": "door"},
        {"rooms": ["hall", "bath"], "kind": "door"},
        {"rooms": ["hall", "outside"], "kind": "door"},
    ],
    "windows": [{"room": "living", "side": "south"}, {"room": "kitchen", "side": "east"},
                {"room": "bedroom", "side": "north"}],
}


# The same flat as Qwen states it: no coordinates.
PROGRAM = {
    "rooms": [
        {"name": "living", "room_type": "living room", "area_m2": 22},
        {"name": "kitchen", "room_type": "kitchen", "area_m2": 10},
        {"name": "hall", "room_type": "unknown", "area_m2": 7},
        {"name": "bedroom_1", "room_type": "bedroom", "area_m2": 13},
        {"name": "bedroom_2", "room_type": "bedroom", "area_m2": 11},
        {"name": "bath", "room_type": "bathroom", "area_m2": 5},
    ],
    "connections": [
        {"rooms": ["living", "outside"], "kind": "door"},
        {"rooms": ["living", "kitchen"], "kind": "open"},
        {"rooms": ["living", "hall"], "kind": "door"},
        {"rooms": ["hall", "bedroom_1"], "kind": "door"},
        {"rooms": ["hall", "bedroom_2"], "kind": "door"},
        {"rooms": ["hall", "bath"], "kind": "door"},
    ],
    "windows": ["living", "kitchen", "bedroom_1", "bedroom_2"],
}


class Scripted:
    def __init__(self, *plans):
        self.plans, self.seen = list(plans), []

    def chat(self, messages, tools, stage):
        self.seen.append(messages)
        args = self.plans.pop(0)
        return Reply(content=None, tool_calls=[ToolCall(id="c1", name="submit_program", arguments=args,
                                                        raw=json.dumps(args))])


def test_plan_resolves_openings():
    plan, problems = resolve_plan(FLAT, PlanSettings())
    assert problems == []
    assert [r["room_type"] for r in plan["rooms"]][:2] == ["living room", "kitchen"]
    entrance = next(d for d in plan["doors"] if d["rooms"][1] == "outside")
    (x0, y0), (x1, y1) = entrance["wall"]
    assert {x0, x1} == {8.0} or {y0, y1} <= {4.0, 5.8}  # an outside wall of the hall
    assert len(plan["windows"]) == 3


def test_plan_problems_are_reported():
    bad = json.loads(json.dumps(FLAT))
    bad["rooms"][3]["rects"] = [rect(0, 5.4, 4, 3.6)]  # overlaps the hall
    plan, problems = resolve_plan(bad, PlanSettings())
    assert plan is None and any("overlap" in p for p in problems)
    bad = json.loads(json.dumps(FLAT))
    bad["connections"].append({"rooms": ["bedroom", "kitchen"], "kind": "door"})  # they do not touch
    plan, problems = resolve_plan(bad, PlanSettings())
    assert plan is None and any("do not share a wall" in p for p in problems)


def test_program_is_laid_out_with_touching_rooms():
    prog, problems = check_program(PROGRAM)
    assert problems == []
    plan, problems = layout_program(prog, PlanSettings())
    assert problems == [], problems
    assert {d["kind"] for d in plan["doors"]} == {"door", "open"} and len(plan["doors"]) == 6
    total = sum(r["area_m2"] for r in plan["rooms"])
    assert total == pytest.approx(68, abs=1.5)


def test_retry_is_a_fresh_call_with_the_problems(tmp_path):
    bad = json.loads(json.dumps(PROGRAM))
    bad["connections"] = [c for c in bad["connections"] if c["rooms"][1] != "outside"]
    llm = Scripted(bad, PROGRAM)
    plan = make_plan(llm, "a small flat", PlanSettings(), Trace(None))
    assert plan["rooms"]
    second = llm.seen[1]
    assert len(second) == 2 and "no entrance" in second[1]["content"]


def test_built_scene_reads_back(tmp_path):
    plan, _ = resolve_plan(FLAT, PlanSettings())
    (tmp_path / "rooms.json").write_text(json.dumps(plan))
    export_glb(build_meshes(plan), tmp_path / "house.glb")
    paths = glb_to_usd(tmp_path / "house.glb", tmp_path / "flat_structure.usda")
    assert "/Root/Openings/door_2" in paths and "/Root/Meshes/ceiling" in paths
    summary, masks = read_scene(open_stage(tmp_path / "flat_structure.usda"), "flat", "x", SceneSettings())
    # Living + kitchen are one open space; hall, bedroom, bath are their own.
    assert len(summary.spaces) == 4
    doors = [o for o in summary.openings if o.kind == "door"]
    assert len(doors) == 4 and sum("outside" in o.spaces for o in doors) == 1
    # 1.2 m clear between the jambs; the read doorway spans the jambs too (1.3 m, to the 5 cm grid).
    assert all(1.25 <= o.width_m <= 1.4 for o in doors), [o.width_m for o in doors]
    assert sum(o.kind == "window" for o in summary.openings) == 3
    assert summary.ceiling_height_m == pytest.approx(3.5, abs=0.02)
    add_designed_areas(summary, masks, load_rooms(tmp_path / "rooms.json"))
    open_space = max(summary.spaces, key=lambda s: s.area_m2)
    assert sorted(a.room_type for a in open_space.areas) == ["kitchen", "living room"]


def test_room_types_may_raise_the_ceiling_and_widen_their_doors(tmp_path):
    from spatial_variety.core.domains import load_domains
    from tests.test_domains import write_pack

    write_pack(tmp_path, "shed", {
        "store": {"area_m2": [100, 300], "min_side_m": 8, "wall_height_m": 8, "door_width_m": 3.5},
        "office": {"area_m2": [12, 30], "min_side_m": 3, "window": True, "wall_height_m": 3}})
    s = PlanSettings(domains=load_domains({"domains_dir": str(tmp_path)}))
    prog, problems = check_program({
        "rooms": [{"name": "store", "room_type": "store", "area_m2": 200},
                  {"name": "office", "room_type": "office", "area_m2": 20}],
        "connections": [{"rooms": ["store", "outside"], "kind": "door"},
                        {"rooms": ["office", "store"], "kind": "door"}],
        "windows": ["office"]}, s.domains)
    assert problems == [], problems  # 200 m2: over 80, but within twice the type's ordinary 300
    plan, problems = layout_program(prog, s)
    assert problems == [], problems
    assert plan["wall_height"] == 8  # the highest room type's
    clear = {tuple(d["rooms"]): d["clear_width"] for d in plan["doors"]}
    assert clear == {("store", "outside"): 3.5, ("office", "store"): 3.5}  # the wider of the two rooms
    export_glb(build_meshes(plan), tmp_path / "shed.glb")  # and the scene reads back so
    glb_to_usd(tmp_path / "shed.glb", tmp_path / "shed.usda")
    summary, _ = read_scene(open_stage(tmp_path / "shed.usda"), "shed", "x", SceneSettings())
    assert summary.ceiling_height_m == pytest.approx(8, abs=0.02)
    assert sorted(round(o.width_m, 1) for o in summary.openings if o.kind == "door") == [3.6, 3.6]

    big = {**PROGRAM, "rooms": [{**PROGRAM["rooms"][0], "area_m2": 81}] + PROGRAM["rooms"][1:]}
    assert "area_m2 81.0 should be between 2 and 80" in check_program(big)[1][0]  # home: as before
    home, _ = layout_program(check_program(PROGRAM)[0], PlanSettings())  # nothing declared: the config's
    assert home["wall_height"] == PlanSettings().wall_height_m
    assert {d["clear_width"] for d in home["doors"] if d["kind"] == "door"} == {PlanSettings().door_width_m}
