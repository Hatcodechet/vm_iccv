"""On-disk format of the released catalog. Preprocessing writes it; the layout agent reads it (query.py).

    <catalog dir>/categories.json            level 1: {"categories": [CategorySummary, ...]}
    <catalog dir>/by_category/<name>.json    level 2: {"category": name, "objects": [CatalogEntry, ...]}
    <catalog dir>/objects.jsonl              ObjectRecord per object: geometry for placing and export
"""

import json
from pathlib import Path

from spatial_variety.core.models import SCHEMA_VERSION, CatalogEntry, CategorySummary


def summaries(groups: dict[str, list[CatalogEntry]]) -> list[CategorySummary]:
    return [CategorySummary(name=k, count=len(v), mounts=sorted({e.mount for e in v}))
            for k, v in groups.items()]


def write_catalog(out: Path, groups: dict[str, list[CatalogEntry]]) -> None:
    """Write level 1 (categories.json) and level 2 (by_category/*.json) into `out`."""
    out = Path(out)
    cat_dir = out / "by_category"
    cat_dir.mkdir(parents=True, exist_ok=True)
    for old in cat_dir.glob("*.json"):
        old.unlink()  # categories can disappear after a merge
    for name, entries in groups.items():
        (cat_dir / f"{name}.json").write_text(json.dumps(
            {"schema_version": SCHEMA_VERSION, "category": name,
             "objects": [e.model_dump() for e in entries]}, indent=1))
    (out / "categories.json").write_text(json.dumps(
        {"schema_version": SCHEMA_VERSION, "categories": [s.model_dump() for s in summaries(groups)]}, indent=1))
