"""B3 with a scripted model, on the synthetic flat and catalog from test_layout."""

import json

from spatial_variety.agent import mcp_server
from spatial_variety.agent.llm import Reply, ToolCall
from spatial_variety.agent.runner import AgentSettings, generate
from spatial_variety.agent.tools import Toolbox
from spatial_variety.agent.trace import Trace
from tests.test_layout import room_a, state  # noqa: F401  (pytest fixture)


class ScriptedLLM:
    """Plays a list of tool calls per stage; records the tools it was offered."""

    def __init__(self, script: dict[str, list]):
        self.script = {k: list(v) for k, v in script.items()}
        self.offered: dict[str, list[dict]] = {}

    def chat(self, messages, tools, stage):
        self.offered.setdefault(stage, []).append(tools)
        steps = self.script.get(stage) or self.script.get(stage.split(":")[0]) or []
        if not steps:
            return Reply(content="nothing to do", tool_calls=[])
        name, args = steps.pop(0)
        return Reply(content=None, tool_calls=[ToolCall(id=f"c{len(steps)}", name=name, arguments=args,
                                                        raw=json.dumps(args))])


def tool_schema(tools, name):
    return next(t["function"]["parameters"] for t in tools if t["function"]["name"] == name)


def test_full_run_plans_checks_furnishes(state, tmp_path):
    sa = room_a(state)
    llm = ScriptedLLM({
        "plan": [("define_zone", {"zone_id": "kitchen", "space": sa, "function": "kitchen", "side": "whole",
                                  "allowed_categories": ["refrigerator", "kitchen_base_cabinet", "range_hood", "table"],
                                  "required_categories": ["refrigerator"]}),
                 ("finish_plan", {})],
        "check": [("report_misfits", {"misfits": ["table"], "reason": "no table in this tiny kitchen"})],
        "furnish": [("find_objects", {"category": "refrigerator"}),
                    ("place_on_floor", {"object_id": "t/fridge", "relations": [{"kind": "in_corner"}]}),
                    ("find_objects", {"category": "kitchen_base_cabinet"}),
                    ("place_on_floor", {"object_id": "t/counter", "relations": [{"kind": "beside", "target": "p1"}]}),
                    ("finish_zone", {})],
        "equip": [("finish_zone", {})],
        "decorate": [("finish_zone", {})],
    })
    box = Toolbox(state)
    report = generate(llm, box, "a small kitchen", AgentSettings(), Trace(tmp_path / "trace.jsonl"))
    assert report["plan_check_removed"] == ["kitchen: table"]
    assert "table" not in state.zones["kitchen"].allowed_categories
    assert [p.category for p in state.placements.values()] == ["refrigerator", "kitchen_base_cabinet"]
    assert all(s["finished"] for s in report["stages"])
    # Once found, ids are offered as an enum; categories are limited to the zone's.
    last = llm.offered["furnish:kitchen"][-1]
    assert tool_schema(last, "place_on_floor")["properties"]["object_id"]["enum"] == ["t/counter", "t/fridge"]
    assert "table" not in tool_schema(last, "find_objects")["properties"]["category"]["enum"]
    lines = (tmp_path / "trace.jsonl").read_text().splitlines()
    assert any(json.loads(line)["kind"] == "tool" for line in lines)


def test_tools_refuse_bad_calls_with_reasons(state):
    box = Toolbox(state, floor_budget=0.05)
    text, _ = box.call("place_on_floor", {"object_id": "t/fridge"})
    assert text.startswith("ERROR") and "not available" in text  # plan stage has no placing
    box.call("define_zone", {"zone_id": "k", "space": room_a(state), "function": "kitchen", "side": "whole",
                             "allowed_categories": ["refrigerator", "table"], "required_categories": ["refrigerator"]})
    text, _ = box.call("define_zone", {"zone_id": "x", "space": room_a(state), "function": "x", "side": "whole",
                                       "allowed_categories": ["spaceship"]})
    assert "unknown or unplaceable categories" in text
    box.begin("furnish", ["k"])
    text, _ = box.call("find_objects", {"category": "mug"})
    assert "not allowed" in text
    text, _ = box.call("place_on_floor", {"object_id": "t/table"})
    assert "covered" in text  # 1.2 x 0.8 m is over 5% of the room
    text, done = box.call("finish_zone", {})
    assert text.startswith("NOT DONE") and not done  # required fridge missing: warned once
    text, done = box.call("finish_zone", {})
    assert done


def test_mcp_tools_share_the_toolbox(state):
    mcp_server._session["box"] = Toolbox(state)
    out = mcp_server.define_zone("k", room_a(state), "kitchen", "whole", ["refrigerator"])
    assert "defined" in out
    assert "refrigerator" in mcp_server.find_objects("k", "refrigerator")
    assert mcp_server.place_on_floor("k", "t/fridge", [{"kind": "in_corner"}]).startswith("placed p1")
    assert mcp_server.place_on_floor("k", "t/nothing").startswith("ERROR")
    assert mcp_server.check_layout() == "no issues"
    mcp_server._session.clear()


def test_loop_guards_stop_searching_and_repeated_failures(state):
    box = Toolbox(state, find_limit=2)
    box.call("define_zone", {"zone_id": "k", "space": room_a(state), "function": "kitchen", "side": "whole",
                             "allowed_categories": ["refrigerator", "table", "mug"]})
    box.begin("furnish", ["k"])
    assert not box.call("find_objects", {"category": "table"})[0].startswith("ERROR")
    assert not box.call("find_objects", {"category": "refrigerator"})[0].startswith("ERROR")
    text, _ = box.call("find_objects", {"category": "table", "max_length_m": 2})
    assert "searches without placing" in text and "t/fridge" in text
    bad = {"object_id": "t/fridge", "relations": [{"kind": "against_wall", "target": "S9.W9"}]}
    first, _ = box.call("place_on_floor", bad)
    again, _ = box.call("place_on_floor", bad)
    assert "unknown wall" in first and "already failed (unknown wall" in again
    assert box.call("find_objects", {"category": "table"})[0].startswith("table")  # a placing call resets the count
    assert box.call("place_on_floor", {"object_id": "t/table"})[0].startswith("placed")
    assert "already failed" not in box.call("place_on_floor", bad)[0]  # the scene changed: tried again
    other = {"object_id": "t/fridge", "relations": [{"kind": "against_wall", "target": "S9.W8"}]}
    assert "unknown wall" in box.call("place_on_floor", other)[0]  # third failure of t/fridge
    text, _ = box.call("place_on_floor", {"object_id": "t/fridge"})
    assert "t/fridge failed 3 times" in text  # left out for the rest of the stage, whatever the arguments


def test_open_space_is_one_session_and_decor_comes_after(state):
    sa = room_a(state)
    llm = ScriptedLLM({
        "plan": [("define_zone", {"zone_id": "cook", "space": sa, "function": "kitchen", "side": "west",
                                  "fraction": 0.5, "allowed_categories": ["refrigerator", "curtain"]}),
                 ("define_zone", {"zone_id": "eat", "space": sa, "function": "dining", "side": "whole",
                                  "allowed_categories": ["table", "mug", "curtain"]}),
                 ("finish_plan", {})],
        "furnish": [("find_objects", {"zone_id": "cook", "category": "refrigerator"}),
                    ("place_on_floor", {"zone_id": "cook", "object_id": "t/fridge"}),
                    ("find_objects", {"zone_id": "eat", "category": "table"}),
                    ("place_on_floor", {"zone_id": "eat", "object_id": "t/table"}),
                    ("finish_zone", {})],
        "equip": [("finish_zone", {})],
        "decorate": [("find_objects", {"zone_id": "eat", "category": "mug"}),
                     ("place_on_object", {"object_id": "t/mug", "parent_id": "p2"}),
                     ("finish_zone", {})],
    })
    box = Toolbox(state)
    report = generate(llm, box, "a kitchen with a dining corner", AgentSettings(), Trace(state_trace(state)))
    assert [s["stage"] for s in report["stages"]][1:] == ["furnish:cook+eat", "equip:cook+eat", "decorate:cook+eat"]
    assert all(s["finished"] for s in report["stages"])
    assert [p.category for p in state.placements.values()] == ["refrigerator", "table", "mug"]
    furnish_tools = llm.offered["furnish:cook+eat"][0]
    names = [t["function"]["name"] for t in furnish_tools]
    assert "place_on_floor" in names and not {"place_curtain", "place_on_wall", "place_on_object"} & set(names)
    equip = [t["function"]["name"] for t in llm.offered["equip:cook+eat"][0]]
    assert {"place_on_wall", "place_on_object"} <= set(equip) and "place_on_floor" not in equip
    assert "mug" not in tool_schema(furnish_tools, "find_objects")["properties"]["category"]["enum"]  # on_surface
    assert "curtain" not in tool_schema(furnish_tools, "find_objects")["properties"]["category"]["enum"]
    deco = tool_schema(llm.offered["decorate:cook+eat"][0], "find_objects")["properties"]["category"]["enum"]
    assert "curtain" in deco and "mug" in deco and "refrigerator" not in deco and "table" not in deco


def state_trace(state):
    import tempfile
    return tempfile.mkdtemp() + "/trace.jsonl"


def test_a_plan_change_lets_a_refused_zone_be_tried_again(state):
    box = Toolbox(state)
    sa = room_a(state)
    whole = {"zone_id": "k", "space": sa, "function": "kitchen", "side": "whole", "allowed_categories": ["table"]}
    other = {"zone_id": "e", "space": sa, "function": "dining", "side": "whole", "allowed_categories": ["table"]}
    assert box.call("define_zone", whole)[0].startswith("zone k defined")
    first, _ = box.call("define_zone", other)
    assert "already covered by zone k" in first
    assert box.call("remove_zone", {"zone_id": "k"})[0].startswith("zone k removed")
    assert box.call("define_zone", other)[0].startswith("zone e defined")  # not refused as a repeat


def test_a_turn_repeated_three_times_is_refused(state, tmp_path):
    from spatial_variety.agent.runner import run_stage
    sa = room_a(state)
    box = Toolbox(state)
    box.call("define_zone", {"zone_id": "kitchen", "space": sa, "function": "kitchen", "side": "whole",
                             "allowed_categories": ["range_hood"]})

    class Looping:
        def chat(self, messages, tools, stage):
            calls = [ToolCall(id=f"c{i}", name="find_objects", arguments={"category": "range_hood", "n": i},
                              raw="{}") for i in range(2)]
            return Reply(content=None, tool_calls=calls)

    trace = Trace(tmp_path / "trace.jsonl")
    box.begin("furnish")
    box.session = ["kitchen"]
    run_stage(Looping(), box, "furnish", "sys", "user", 4, trace)
    results = [json.loads(line)["result"] for line in (tmp_path / "trace.jsonl").read_text().splitlines()
               if json.loads(line)["kind"] == "tool"]
    assert not any("repeats your last" in r for r in results[:4])
    assert all("repeats your last" in r for r in results[4:])


def test_max_counts_caps_a_kind_in_the_zone(state):
    sa = room_a(state)
    box = Toolbox(state)
    text, _ = box.call("define_zone", {"zone_id": "kitchen", "space": sa, "function": "kitchen", "side": "whole",
                                       "allowed_categories": ["refrigerator"], "max_counts": {"refrigerator": 1}})
    assert "defined" in text, text
    box.begin("furnish")
    box.session = ["kitchen"]
    first, _ = box.call("place_on_floor", {"object_id": "t/fridge", "zone_id": "kitchen"})
    second, _ = box.call("place_on_floor", {"object_id": "t/fridge", "zone_id": "kitchen", "relations": [{"kind": "in_corner"}]})
    assert first.startswith("placed"), first
    assert "at most 1 refrigerator" in second, second


def test_a_stage_ends_after_five_turns_of_refused_calls(state, tmp_path):
    from spatial_variety.agent.runner import run_stage
    sa = room_a(state)
    box = Toolbox(state)
    box.call("define_zone", {"zone_id": "kitchen", "space": sa, "function": "kitchen", "side": "whole",
                             "allowed_categories": ["range_hood"]})

    class Stuck:  # one call per turn, always the same failing one
        turns = 0

        def chat(self, messages, tools, stage):
            Stuck.turns += 1
            return Reply(content=None, tool_calls=[ToolCall(
                id="c", name="place_on_floor", arguments={"object_id": "no_such_object"}, raw="{}")])

    box.begin("furnish")
    box.session = ["kitchen"]
    log = run_stage(Stuck(), box, "furnish", "sys", "user", 30, Trace(tmp_path / "trace.jsonl"))
    assert Stuck.turns == 6  # one real failure, then five refused turns
    assert not log.finished


def test_zone_type_is_checked_shown_and_sent_to_the_check(state, tmp_path):
    sa = room_a(state)
    box = Toolbox(state)
    text, _ = box.call("define_zone", {"zone_id": "z", "space": sa, "function": "kitchen", "side": "whole",
                                       "zone_type": "laboratory", "allowed_categories": []})
    assert "unknown zone_type 'laboratory'" in text and "z" not in state.zones
    box.call("define_zone", {"zone_id": "kitchen", "space": sa, "function": "kitchen", "side": "whole",
                             "zone_type": "kitchen", "allowed_categories": ["refrigerator"]})
    assert state.zones["kitchen"].zone_type == "kitchen"
    assert "kitchen: kitchen (zone type kitchen) in" in box.zones_text()
    assert "Zone kitchen: kitchen (zone type kitchen)," in box.zone_text("kitchen")
    seen = []

    class Check:
        def chat(self, messages, tools, stage):
            seen.append(messages)
            return Reply(content=None, tool_calls=[])

    from spatial_variety.agent.runner import check_plan
    check_plan(Check(), box, Trace(tmp_path / "t.jsonl"))
    assert "Zone type: kitchen, a home's kitchen" in seen[0][1]["content"]


def test_plan_prompt_carries_the_zone_types_and_old_layouts_load(state, tmp_path):
    from spatial_variety.core.models import Layout, Zone
    llm = ScriptedLLM({"plan": [("finish_plan", {})]})
    sent = []
    llm.chat = (lambda chat: lambda messages, tools, stage: (sent.append(messages), chat(messages, tools, stage))[1])(llm.chat)
    generate(llm, Toolbox(state), "a flat", AgentSettings(plan_turns=1), Trace(tmp_path / "t.jsonl"))
    system = sent[0][0]["content"]
    assert "{zone_types}" not in system and "- kitchen: a home's kitchen" in system
    assert "no toilet in a bedroom" in system and system.count("no toilet in a bedroom") == 1
    old = Layout.model_validate({"scene": "s", "zones": [{"id": "k", "space": "S1", "function": "kitchen"}]})
    assert old.zones[0].zone_type is None and isinstance(old.zones[0], Zone)


def test_stage_prompts_get_the_hints_of_their_zone_types_only():
    from spatial_variety.agent.runner import prompt, with_hints
    from spatial_variety.core.domains import load_domains
    d = load_domains()
    for stage in ("furnish", "equip", "decorate"):
        text = with_hints(prompt(stage), d.session_hints(stage, ["kitchen", "living room"]))
        assert "- Kitchen:" in text and "- Living room:" in text and "Bathroom" not in text
        bare = with_hints(prompt(stage), d.session_hints(stage, [None]))
        assert "{zone_hints}" not in bare and "In these zones" not in bare and "Kitchen" not in bare
    assert "keyword `tabletop`" in with_hints(prompt("equip"), d.session_hints("equip", ["living room"]))


def test_a_zone_type_may_set_its_own_floor_budget(state, tmp_path):
    from tests.test_domains import write_pack
    from spatial_variety.core.domains import load_domains
    write_pack(tmp_path, "shop", {"sales floor": {"area_m2": [30, 80]}},
               {"tight": {"description": "x", "settings": {"floor_budget": 0.05}}, "plain": {"description": "y"}})
    box = Toolbox(state, floor_budget=0.9, domains=load_domains({"domains_dir": str(tmp_path)}))
    for zid, ztype in (("t", "tight"), ("p", "plain")):
        box.call("define_zone", {"zone_id": zid, "space": room_a(state), "function": zid, "zone_type": ztype,
                                 "side": "west" if zid == "t" else "whole", "fraction": 0.5,
                                 "allowed_categories": ["table"]})
    assert box.budget("t") == 0.05 and box.budget("p") == 0.9  # no setting: the config's
    assert "(limit 5%)" in box.zone_text("t") and "(limit 90%)" in box.zone_text("p")
    box.begin("furnish", ["t"])
    text, _ = box.call("place_on_floor", {"object_id": "t/table"})
    assert "covered" in text and "limit 5%" in text


def test_unknown_zone_type_settings_are_refused(tmp_path):
    import pytest
    from tests.test_domains import write_pack
    from spatial_variety.core.domains import DomainError, load_domains
    write_pack(tmp_path, "a", {}, {"z": {"description": "x", "settings": {"floor_budjet": 0.3}}})
    with pytest.raises(DomainError, match="unknown setting 'floor_budjet'"):
        load_domains({"domains_dir": str(tmp_path)})


def test_mcp_define_zone_takes_areas_and_max_counts_like_the_toolbox(state):
    sa = room_a(state)
    box = Toolbox(state)
    mcp_server._session["box"] = box
    try:
        bad_counts = {"zone_id": "k", "space": sa, "function": "kitchen", "side": "whole",
                      "allowed_categories": ["refrigerator"], "max_counts": {"spaceship": 1}}
        bad_areas = {**bad_counts, "zone_id": "e", "max_counts": None, "areas": ["S9.A1"]}
        for args in (bad_counts, bad_areas):
            direct, _ = Toolbox(state).call("define_zone", {k: v for k, v in args.items() if v is not None})
            assert mcp_server.define_zone(**args) == direct and direct.startswith("ERROR"), direct
        assert "max_counts: unknown ['spaceship']" in mcp_server.define_zone(**bad_counts)
        out = mcp_server.define_zone("k", sa, "kitchen", "whole", ["refrigerator"], max_counts={"refrigerator": 1})
        assert "defined" in out and state.zones["k"].max_counts == {"refrigerator": 1}
    finally:
        mcp_server._session.clear()


def test_define_zone_without_a_type_suggests_the_types_that_fit(state):
    from spatial_variety.core.models import DesignedArea

    sa = room_a(state)
    state.spaces[sa].areas = [DesignedArea(id=f"{sa}.A1", label=1, room_type="balcony", area_m2=10.0,
                                           bbox_min=(0, 0), bbox_max=(3, 3))]
    box = Toolbox(state)
    base = {"space": sa, "function": "balcony", "side": "whole", "allowed_categories": []}
    text, _ = box.call("define_zone", {"zone_id": "b", **base})
    assert text.startswith("zone b defined") and text.endswith("zone_type not set; types that fit this space: balcony.")
    assert state.zones["b"].zone_type is None  # a hint only: the zone is kept without a type
    box.call("remove_zone", {"zone_id": "b"})
    text, _ = box.call("define_zone", {"zone_id": "b", "zone_type": "balcony", **base})
    assert "zone_type not set" not in text
    state.spaces[sa].areas[0].room_type = "unknown"
    box.call("remove_zone", {"zone_id": "b"})
    mcp_server._session["box"] = box
    try:
        assert mcp_server.define_zone("b", sa, "passage", "whole", []).endswith("types that fit this space: hall.")
    finally:
        mcp_server._session.clear()


def test_place_pattern_sets_rows_only_where_a_zone_type_turns_it_on(state, tmp_path):
    from tests.test_domains import write_pack
    from spatial_variety.core.domains import load_domains
    from spatial_variety.layout.checks import check_layout
    home = Toolbox(state)
    for stage in ("plan", "furnish", "equip", "decorate", "review", "free"):
        assert "place_pattern" not in home.names(stage)  # the home pack never shows it
    write_pack(tmp_path, "hall", {"ward": {"area_m2": [30, 80]}},
               {"rows": {"description": "x", "settings": {"patterns": True}}, "plain": {"description": "y"}})
    box = Toolbox(state, floor_budget=0.9, domains=load_domains({"domains_dir": str(tmp_path)}))
    other = next(s.id for s in state.summary.spaces if s.id != room_a(state))
    for zid, space, ztype in (("r", room_a(state), "rows"), ("p", other, "plain")):
        box.call("define_zone", {"zone_id": zid, "space": space, "function": zid, "zone_type": ztype,
                                 "side": "whole", "allowed_categories": ["table"]})
    box.begin("furnish", ["p"])
    assert "place_pattern" not in [t["function"]["name"] for t in box.tools()]
    assert box.call("place_pattern", {"object_id": "t/table", "count": 2})[0].startswith("ERROR: place_pattern is not")
    box.begin("furnish", ["r"])
    names = [t["function"]["name"] for t in box.tools()]
    assert names[names.index("place_on_floor") + 1] == "place_pattern"
    text, _ = box.call("place_pattern", {"object_id": "t/table", "count": 4, "aisle_m": 1.0})
    assert text.startswith("placed 4 of 4 table (t/table) in 2 rows"), text
    tables = [p for p in state.placements.values() if p.category == "table"]
    axis = 0 if "east-west" in text else 1
    across = sorted((p.rect_min[1 - axis] + p.rect_max[1 - axis]) / 2 for p in tables)
    gaps = [b - a for a, b in zip(across, across[1:])]
    assert max(gaps[0], gaps[2]) <= 0.5 and gaps[1] >= 0.8 + 1.0 - 0.5  # two rows: depth + aisle apart
    assert all(p.rect_max[axis] - p.rect_min[axis] > p.rect_max[1 - axis] - p.rect_min[1 - axis] for p in tables)
    assert not [i for i in check_layout(state) if i["severity"] == "error"]
    for t in tables:
        box.call("remove_object", {"placement_id": t.id})
    text, _ = box.call("place_pattern", {"object_id": "t/table", "count": 99, "aisle_m": 1.0})
    assert text.startswith("placed 4 of 99") and "Room for 4 in this zone." in text, text
    box.stage = "free"  # MCP: offered where the scene has such a zone, refused in the others
    assert "place_pattern" in box.names() and "not for floor objects in zone p" in box.call(
        "place_pattern", {"zone_id": "p", "object_id": "t/table", "count": 1})[0]


def test_a_zone_type_may_give_large_zones_one_ceiling_lamp_per_so_many_m2(tmp_path, monkeypatch):
    from tests.test_domains import write_pack
    from tests.test_layout import ITEMS, load_flat, make_state
    from spatial_variety.core.domains import load_domains
    from spatial_variety.layout.rules import load_rules
    monkeypatch.setitem(ITEMS, "t/lamp", ("ceiling_light", (0.3, 0.3, 0.2), "ceiling", None, None))
    state = make_state(tmp_path, *load_flat())
    state.rules = load_rules({"layout": {"rules_file": "configs/placement_rules.yaml"}})
    write_pack(tmp_path / "packs", "hall", {"ward": {"area_m2": [30, 80]}},
               {"big": {"description": "x", "settings": {"ceiling_lamp_per_m2": 4}}, "plain": {"description": "y"}})
    box = Toolbox(state, domains=load_domains({"domains_dir": str(tmp_path / "packs")}))
    other = next(s.id for s in state.summary.spaces if s.id != room_a(state))
    for zid, space, ztype in (("b", room_a(state), "big"), ("p", other, "plain")):
        box.call("define_zone", {"zone_id": zid, "space": space, "function": zid, "zone_type": ztype,
                                 "side": "whole", "allowed_categories": ["ceiling_light"]})
    want = -(-state.zone_area_m2("b") // 4)
    assert want >= 2 and f"Ceiling lamps: up to {want:.0f} in this zone (one per 4 m2)" in box.zone_text("b")
    assert "Ceiling lamps" not in box.zone_text("p")
    box.begin("equip", ["p"])  # the rule's one per zone, and no grid tool
    assert "place_pattern" not in box.names()
    assert box.call("place_on_ceiling", {"object_id": "t/lamp"})[0].startswith("placed")
    assert "a zone holds at most 1" in box.call("place_on_ceiling", {"object_id": "t/lamp"})[0]
    box.begin("furnish", ["b"])
    assert "place_pattern" not in box.names()  # rows need `patterns`; this type only sets the lamps
    box.begin("equip", ["b"])
    names = [t["function"]["name"] for t in box.tools()]
    assert names[names.index("place_on_ceiling") + 1] == "place_pattern"
    assert "aisle_m" not in tool_schema(box.tools(), "place_pattern")["properties"]
    text, _ = box.call("place_pattern", {"object_id": "t/lamp", "count": int(want) + 3})
    assert text.startswith(f"hung {want:.0f} of {want + 3:.0f} ceiling_light") and \
        text.endswith(f"The zone holds at most {want:.0f} ceiling_lamp."), text
    lamps = [p for p in state.placements.values() if p.zone == "b"]
    assert len({(round(p.rect_min[0], 1), round(p.rect_min[1], 1)) for p in lamps}) == len(lamps) == want
