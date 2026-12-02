"""Domain packs: the home pack loads, gives the old floor plan values, and a new pack is only a folder."""

import pytest
import yaml

from spatial_variety.core.domains import DomainError, load_domains

OLD_ROOM_TYPES = ["living room", "dining room", "kitchen", "bedroom", "bathroom", "study room",
                  "balcony", "storage", "unknown"]
OLD_MIN_SIDE = {"living room": 2.8, "bedroom": 2.4, "dining room": 2.2, "kitchen": 1.8, "study room": 2.2,
                "bathroom": 1.4, "balcony": 1.2, "storage": 1.0, "unknown": 1.1}


def write_pack(root, name, rooms=None, zones=None):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "domain.yaml").write_text(yaml.safe_dump({"name": name, "description": f"{name} things"}))
    (folder / "room_types.yaml").write_text(yaml.safe_dump({"room_types": rooms or {}}, sort_keys=False))
    (folder / "zone_types.yaml").write_text(yaml.safe_dump({"zone_types": zones or {}}, sort_keys=False))
    return folder


def test_home_pack_gives_the_old_floor_plan_values():
    d = load_domains({"domains": ["home"]})
    assert d.room_type_names() == OLD_ROOM_TYPES
    assert d.min_side() == OLD_MIN_SIDE
    assert d.hall_types() == {"unknown"}
    assert d.zone_types["kitchen"].room_types == ["kitchen"]  # by default, the room type of its name
    assert d.zone_types["hall"].room_types == ["unknown"]
    assert "Fits unnamed floor" in d.plan_text()


def test_a_new_pack_is_only_a_folder(tmp_path):
    write_pack(tmp_path, "home2", {"den": {"area_m2": [8, 12]}}, {"den": {"description": "a den"}})
    write_pack(tmp_path, "shop", {"sales floor": {"area_m2": [30, 80], "min_side_m": 4}},
               {"checkout": {"description": "tills", "room_types": ["sales floor"],
                             "furnish_hints": "tills by the door", "settings": {"floor_budget": 0.3}}})
    d = load_domains({"domains_dir": str(tmp_path)})
    assert d.room_type_names() == ["den", "sales floor"]
    assert d.setting("checkout", "floor_budget", 0.45) == 0.3
    assert d.setting("den", "floor_budget", 0.45) == 0.45
    assert d.setting(None, "floor_budget", 0.45) == 0.45
    assert d.session_hints("furnish", ["checkout", "den", "checkout", None]) == "- Checkout: tills by the door"


def test_same_id_in_two_packs_is_an_error(tmp_path):
    write_pack(tmp_path, "a", {"office": {"area_m2": [8, 12]}})
    write_pack(tmp_path, "b", {"office": {"area_m2": [10, 20]}})
    with pytest.raises(DomainError, match="room type 'office' is in both a and b"):
        load_domains({"domains_dir": str(tmp_path)})


def test_bad_packs_are_refused(tmp_path):
    write_pack(tmp_path, "a", {"office": {"area_m2": [8, 12]}}, {"desk": {"description": "x", "room_types": ["lab"]}})
    with pytest.raises(DomainError, match="unknown room type 'lab'"):
        load_domains({"domains_dir": str(tmp_path)})
    write_pack(tmp_path / "x", "b", {"office": {"area_m2": [8, 12], "colour": "red"}})
    with pytest.raises(DomainError, match="colour"):
        load_domains({"domains_dir": str(tmp_path / "x")})


def test_the_floor_plan_takes_room_types_and_halls_from_the_packs(tmp_path):
    from spatial_variety.floorplan.plan import check_program, floorplan_prompt

    write_pack(tmp_path, "shop", {"sales floor": {"area_m2": [30, 80], "window": True},
                                  "aisle": {"area_m2": [8, 20], "hall": True, "use": "aisles"}})
    d = load_domains({"domains_dir": str(tmp_path)})
    rooms = [{"name": "aisle", "room_type": "aisle", "area_m2": 12}] + [
        {"name": f"s{i}", "room_type": "sales floor", "area_m2": 30} for i in range(5)]
    conns = [{"rooms": ["aisle", "outside"], "kind": "door"}] + [
        {"rooms": ["aisle", f"s{i}"], "kind": "door"} for i in range(5)]
    prog, problems = check_program({"rooms": rooms, "connections": conns, "windows": []}, d)
    assert prog and not problems  # a hall joins up to 6
    bad = {"rooms": rooms + [{"name": "x", "room_type": "bedroom", "area_m2": 12}], "connections": conns}
    assert any("room_type must be one of sales floor, aisle" in p for p in check_program(bad, d)[1])
    text = floorplan_prompt(d)
    assert "room_type: sales floor, or aisle for aisles." in text and "usually these types: sales floor." in text
    assert "{" not in text


def test_the_industry_config_differs_from_the_default_only_where_it_says():
    import yaml

    from spatial_variety.core.config import resolve

    base = yaml.safe_load(resolve("configs/spatial_variety.yaml").read_text())
    ind = yaml.safe_load(resolve("configs/industry.yaml").read_text())
    assert base["domains"] == ["home"] and base["asset_sets"] == ["home_assets"] and "hidden_categories" not in base
    assert ind.pop("domains") == ["home", "industry"] and ind.pop("asset_sets") == ["home_assets", "industry_assets"]
    assert ind.pop("hidden_categories") == ["warehouse_bay"]
    assert ind == {k: v for k, v in base.items() if k not in ("domains", "asset_sets")}
