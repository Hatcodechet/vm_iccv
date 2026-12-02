"""`sv run` end to end without Isaac Sim or an LLM server: scripted model, a tiny sv_assets."""

import json

import pytest

from spatial_variety.agent.tools import Toolbox
from spatial_variety.catalog.assets import AssetsMissing, load_assets
from spatial_variety.catalog.store import write_catalog
from spatial_variety.core.domains import DomainError, load_domains
from spatial_variety.core.models import CatalogEntry, Layout, Normalize, ObjectRecord, Zone
from spatial_variety.export.writer import write_scene
from spatial_variety.layout.state import LayoutError, LayoutState
from spatial_variety.pipeline import run_all
from tests.test_agent import ScriptedLLM
from tests.test_export import make_asset, placement
from tests.test_layout import load_flat
from tests.usd_fixtures import new_stage
from tests.test_floorplan import PROGRAM


def tiny_assets(root, name="nightstand_001", category="nightstand"):
    """One asset set with one cabinet, laid out as the release is: catalog + assets/<type>/<name>/."""
    rel = f"assets/{category}/{name}/{name}.usd"
    (root / rel).parent.mkdir(parents=True)
    make_asset(root / rel)
    rec = ObjectRecord(id=name, source="sv_assets", package=name, usd=rel,
                       normalize=Normalize(up_axis="Z", meters_per_unit=1.0), bbox_min=(-0.2, -0.2, 0),
                       bbox_max=(0.2, 0.2, 0.4), size_m=(0.4, 0.4, 0.4))
    write_catalog(root / "catalog", {category: [CatalogEntry(
        id=name, category=category, description=category, mount="floor",
        size_m=(0.4, 0.4, 0.4), footprint_area_m2=0.16, needs_front=True, front="-Y", usd=rel)]})
    (root / "catalog" / "objects.jsonl").write_text(rec.model_dump_json() + "\n")
    (root / "manifest.json").write_text(json.dumps({"name": root.name, "version": "test"}))
    return root


def test_missing_assets_say_where_to_put_them(tmp_path):
    with pytest.raises(AssetsMissing, match="download sv_assets"):
        load_assets(tmp_path / "nowhere")


def test_sets_load_as_one_catalog(tmp_path):
    tiny_assets(tmp_path / "sv_assets" / "home_assets")
    tiny_assets(tmp_path / "sv_assets" / "industry_assets", "nightstand_901")
    tiny_assets(tmp_path / "sv_assets" / "industry_assets2", "rack_001", "shelf")
    assets = load_assets(tmp_path / "sv_assets")
    assert [s.name for s in assets.sets] == ["home_assets", "industry_assets", "industry_assets2"]
    assert assets.version == "home_assets test, industry_assets test, industry_assets2 test"
    assert assets.catalog.categories["nightstand"].count == 2  # one category serves every set
    assert [e.id for e in assets.catalog.objects("nightstand")] == ["nightstand_001", "nightstand_901"]
    assert "/industry_assets2/assets/shelf/" in assets.objects["rack_001"].usd
    only = load_assets(tmp_path / "sv_assets", ["industry_assets2"])
    assert list(only.catalog.categories) == ["shelf"] and list(only.objects) == ["rack_001"]
    with pytest.raises(AssetsMissing, match="asset_sets medical_assets not in"):
        load_assets(tmp_path / "sv_assets", ["medical_assets"])
    one = load_assets(tmp_path / "sv_assets" / "home_assets")  # a set given directly: the older layout
    assert [s.name for s in one.sets] == ["home_assets"] and list(one.objects) == ["nightstand_001"]


def several(root, names, category="nightstand", add=False):
    """A set of several assets of one category (tiny_assets writes one); `add=True` adds the
    category to a set written before."""
    entries, recs = [], []
    for name in names:
        rel = f"assets/{category}/{name}/{name}.usd"
        (root / rel).parent.mkdir(parents=True)
        make_asset(root / rel)
        recs.append(ObjectRecord(id=name, source="sv_assets", package=name, usd=rel,
                                 normalize=Normalize(up_axis="Z", meters_per_unit=1.0), bbox_min=(-0.2, -0.2, 0),
                                 bbox_max=(0.2, 0.2, 0.4), size_m=(0.4, 0.4, 0.4)))
        entries.append(CatalogEntry(id=name, category=category, description=category, mount="floor",
                                    size_m=(0.4, 0.4, 0.4), footprint_area_m2=0.16, needs_front=True, front="-Y",
                                    usd=rel))
    groups = {category: entries}
    lines = "".join(r.model_dump_json() + "\n" for r in recs)
    if add:
        for c in json.loads((root / "catalog" / "categories.json").read_text())["categories"]:
            groups[c["name"]] = [CatalogEntry.model_validate(o) for o in json.loads(
                (root / "catalog" / "by_category" / f"{c['name']}.json").read_text())["objects"]]
        lines = (root / "catalog" / "objects.jsonl").read_text() + lines
    write_catalog(root / "catalog", groups)
    (root / "catalog" / "objects.jsonl").write_text(lines)
    (root / "manifest.json").write_text(json.dumps({"name": root.name, "version": "test"}))
    return root


def test_an_id_in_several_sets_gets_the_later_sets_name(tmp_path):
    sv = tmp_path / "sv_assets"
    for name in ("home_assets", "b_assets", "c_assets"):
        several(sv / name, ["nightstand_001", f"nightstand_{name[0]}"])
    assets = load_assets(sv, ["c_assets", "b_assets", "home_assets"])  # home first, then as listed
    assert [s.name for s in assets.sets] == ["home_assets", "c_assets", "b_assets"]
    ids = ["nightstand_001", "nightstand_h", "c_assets/nightstand_001", "nightstand_c",
           "b_assets/nightstand_001", "nightstand_b"]
    assert list(assets.objects) == ids  # home keeps its ids, as do ids no other set has
    entries = assets.catalog.objects("nightstand")
    assert [e.id for e in entries] == ids
    assert [e.asset_set for e in entries][::2] == ["home_assets", "c_assets", "b_assets"]
    assert "asset_set" not in entries[0].model_dump()  # never written into a catalog or a layout
    for oid, folder in (("nightstand_001", "home_assets"), ("c_assets/nightstand_001", "c_assets")):
        assert assets.objects[oid].usd == str(sv / folder / "assets/nightstand/nightstand_001/nightstand_001.usd")
        assert assets.catalog.get(oid).asset_set == folder

    # export references each set's own file
    summary, masks = load_flat()
    structure = new_stage(tmp_path / "flat.usda")
    structure.GetRootLayer().Save()
    layout = Layout(scene="flat", zones=[Zone(id="z", space="S1", function="test")],
                    placements=[placement("p1", "nightstand_001", (1, 1, 0), 0),
                                placement("p2", "b_assets/nightstand_001", (2, 1, 0), 0)])
    (tmp_path / "run").mkdir()
    info = write_scene(layout, summary, assets.objects, str(tmp_path / "flat.usda"), tmp_path / "run" / "scene.usda")
    text = (tmp_path / "run" / "scene.usda").read_text()
    assert "home_assets/assets/nightstand/nightstand_001/" in text and "b_assets/assets/nightstand/nightstand_001/" in text
    assert [p["object_id"] for p in info["placements"]] == ["nightstand_001", "b_assets/nightstand_001"]

    # an id that is not there: the error names the ids meant
    state = LayoutState(summary, masks, assets.catalog, assets.objects)
    with pytest.raises(LayoutError, match=r"unknown object id 'd_assets/nightstand_001' \(did you mean "
                                          r"nightstand_001, c_assets/nightstand_001, b_assets/nightstand_001\?\)"):
        state.entry("d_assets/nightstand_001")
    assert state.entry("nightstand_001").asset_set == "home_assets"  # an older layout's id still loads


def test_zones_take_objects_only_from_the_asset_sets_of_their_type(tmp_path, monkeypatch):
    monkeypatch.delenv("SV_ASSETS", raising=False)
    sv = tmp_path / "sv_assets"
    several(sv / "home_assets", [f"nightstand_h{i}" for i in range(4)])
    several(sv / "industry_assets", [f"nightstand_i{i}" for i in range(4)])
    several(sv / "industry_assets", ["sink_i0"], "sink", add=True)
    several(sv / "industry_assets", ["bay_i0"], "warehouse_bay", add=True)
    several(sv / "medical_assets", ["nightstand_m0"])  # in sv_assets, not loaded: a pack may name it
    packs = tmp_path / "domains"
    for pack, sets, zones in (
            ("home", "[home_assets]", "bedroom: {description: a bedroom}\n"),
            ("industry", "[industry_assets, medical_assets]",
             "workshop: {description: a workshop}\n"
             "  office: {description: an office, asset_sets: [home_assets, industry_assets]}\n")):
        (packs / pack).mkdir(parents=True)
        (packs / pack / "domain.yaml").write_text(f"name: {pack}\ndescription: {pack}\nasset_sets: {sets}\n")
        (packs / pack / "zone_types.yaml").write_text("zone_types:\n  " + zones)
    config = {"domains_dir": str(packs), "assets_dir": str(sv)}
    domains = load_domains(config)
    assert domains.asset_sets_for("workshop") == ["industry_assets", "medical_assets"]
    assert domains.asset_sets_for("office") == ["home_assets", "industry_assets"]
    assert domains.asset_sets_for(None) is None

    assets = load_assets(sv, ["home_assets", "industry_assets"], hidden=["warehouse_bay"])
    assert "warehouse_bay" not in assets.catalog.categories and assets.catalog.get("bay_i0") is None
    assert assets.catalog.sets_of("sink") == ["industry_assets"]
    summary, masks = load_flat()
    state = LayoutState(summary, masks, assets.catalog, assets.objects)
    box = Toolbox(state, domains=domains)
    assert "warehouse_bay" not in box.categories_text() and "sink" in box.categories_text()  # the plan sees all
    spaces = [s.id for s in summary.spaces]
    for zid, space, side, ztype in (("shop", spaces[0], "west", "workshop"), ("office", spaces[0], "whole", "office"),
                                    ("bed", spaces[1], "west", "bedroom"), ("misc", spaces[1], "whole", None)):
        args = {"zone_id": zid, "space": space, "function": zid, "side": side, "fraction": 0.5,
                "allowed_categories": ["nightstand", "sink"], "required_categories": ["sink"],
                **({"zone_type": ztype} if ztype else {})}
        text = box.call("define_zone", args)[0]
        assert "defined" in text, text
        if zid == "bed":  # sink: only industry has it, and a bedroom takes home objects only
            assert text.endswith("Left out, as no object of them suits a bedroom zone: sink.")
            assert state.zones["bed"].allowed_categories == ["nightstand"] and not state.zones["bed"].required_categories
        else:
            assert "Left out" not in text and state.zones[zid].required_categories == ["sink"]
    box.begin("furnish")

    def listed(zone):
        box.session = [zone]
        text, _ = box.call("find_objects", {"zone_id": zone, "category": "nightstand"})
        return [line.split(" | ")[0].strip() for line in text.splitlines()
                if line.strip().startswith("nightstand_")]

    plain = [e.id for e in assets.catalog.find_objects("nightstand", seed=box.seed)[0]]
    home, industry = [i for i in plain if "_h" in i], [i for i in plain if "_i" in i]
    assert plain != home + industry  # the shuffle mixes the sets, so the orders below are not by chance
    assert listed("misc") == plain  # no type: every set, the order as before
    assert listed("shop") == industry  # only its sets; medical is not loaded
    assert listed("bed") == home
    assert listed("office") == home + industry  # both, home first, the shuffle kept within each
    again, _ = assets.catalog.find_objects("nightstand", seed=box.seed, used={home[0]},
                                           sets=["home_assets", "industry_assets"])
    assert [e.id for e in again] == home[1:] + home[:1] + industry  # used last, within its set
    box.session = ["bed"]
    text, _ = box.call("place_on_floor", {"zone_id": "bed", "object_id": industry[0]})
    assert text.startswith("ERROR") and "does not suit zone bed" in text

    (packs / "home" / "domain.yaml").write_text("name: home\ndescription: home\nasset_sets: [garden_assets]\n")
    with pytest.raises(DomainError, match="home: garden_assets"):
        load_domains(config)


def test_one_prompt_gives_a_furnished_scene(tmp_path):
    tiny_assets(tmp_path / "sv_assets" / "home_assets")
    assets = load_assets(tmp_path / "sv_assets")
    assert assets.objects["nightstand_001"].usd.startswith(str(tmp_path))  # made absolute on load
    llm = ScriptedLLM({
        "floorplan": [("submit_program", PROGRAM)],
        "plan": [("define_zone", {"zone_id": "bedroom", "space": "S1", "function": "bedroom", "side": "whole",
                                  "allowed_categories": ["nightstand"]}),
                 ("finish_plan", {})],
        "check": [("report_misfits", {"misfits": [], "reason": "fine"})],
        "furnish": [("find_objects", {"category": "nightstand"}),
                    ("place_on_floor", {"object_id": "nightstand_001", "relations": [{"kind": "against_wall"}]}),
                    ("finish_zone", {})],
        "equip": [("finish_zone", {})],
        "decorate": [("finish_zone", {})],
    })
    config = {"output_dir": str(tmp_path / "output")}
    out = run_all(config, "a two-bedroom flat", name="flat", settle=False, llm=llm, assets=assets)
    for f in ["scene.usda", "layout.json", "map.png", "report.md", "structure/structure.usda",
              "structure/structure.glb", "structure/rooms.json", "structure/scene.json", "structure/masks.npz",
              "logs/trace.jsonl", "logs/floorplan_trace.jsonl", "logs/export_info.json", "logs/report.json"]:
        assert (out / f).is_file(), f
    layout = json.loads((out / "layout.json").read_text())
    assert [p["object_id"] for p in layout["placements"]] == ["nightstand_001"]
    usda = (out / "scene.usda").read_text()
    assert "@structure/structure.usda@" in usda and "@../../sv_assets/home_assets/assets/nightstand/" in usda
    report = (out / "report.md").read_text()
    assert "a two-bedroom flat" in report and "nightstand `nightstand_001`" in report
    doors = [d for d in json.loads((out / "structure/rooms.json").read_text())["doors"] if d["kind"] == "door"]
    assert doors and all(d["clear_width"] == pytest.approx(1.2) for d in doors)
