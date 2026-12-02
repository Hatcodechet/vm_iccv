"""Which catalog objects find_objects shows."""

import json

from spatial_variety.catalog.query import Catalog


def make_catalog(tmp_path, n=30) -> Catalog:
    objs = [{"id": f"t/bed_{i:02d}", "category": "bed", "description": "a bed", "mount": "floor",
             "size_m": [1.6, 2.0, 1.0], "footprint_area_m2": 3.2, "needs_front": True, "front": "-Y",
             "usd": f"bed_{i:02d}.usd"} for i in range(n)]
    (tmp_path / "by_category").mkdir()
    (tmp_path / "by_category" / "bed.json").write_text(json.dumps({"objects": objs}))
    (tmp_path / "categories.json").write_text(json.dumps(
        {"categories": [{"name": "bed", "count": n, "mounts": ["floor"]}]}))
    return Catalog(tmp_path)


def test_find_objects_samples_per_seed_and_puts_used_last(tmp_path):
    cat = make_catalog(tmp_path)
    plain, total = cat.find_objects("bed")
    assert total == 30 and [e.id for e in plain] == [f"t/bed_{i:02d}" for i in range(8)]  # file order
    a, _ = cat.find_objects("bed", seed=1)
    b, _ = cat.find_objects("bed", seed=1)
    c, _ = cat.find_objects("bed", seed=2)
    assert [e.id for e in a] == [e.id for e in b]  # same seed, same choice
    assert [e.id for e in a] != [e.id for e in c]
    shown = {e.id for e in a}
    d, _ = cat.find_objects("bed", seed=1, used=shown)
    assert not shown & {e.id for e in d}  # 22 unused beds remain, so none of the used ones show


def test_same_query_same_list_and_filters_keep_the_order(tmp_path):
    cat = make_catalog(tmp_path)
    first = [e.id for e in cat.find_objects("bed", seed=7)[0]]
    assert first == [e.id for e in cat.find_objects("bed", seed=7)[0]]  # calls do not reshuffle
    # A filter that every bed passes changes nothing: the order is fixed per (seed, category), not per call.
    assert first == [e.id for e in cat.find_objects("bed", seed=7, max_width_m=2.0)[0]]
