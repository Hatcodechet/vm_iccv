"""The released assets (`sv_assets`), as generation reads them. Nothing in them is processed here.

`sv_assets` holds one folder per asset set (e.g. `home_assets`); every set loads at once (or only
those listed under `asset_sets:` in the config) into one catalog, so a category such as `sofa` serves
every domain. One set laid out as below, pointed at directly, works too (the older single-set layout).

    <set>/manifest.json
    <set>/catalog/categories.json, by_category/<type>.json   what the agent browses (query.py)
    <set>/catalog/objects.jsonl                              geometry the engine places with
    <set>/assets/<type>/<name>/<name>.usd                    the asset files

Catalog `usd` paths are relative to their set; `load_assets` makes them absolute.

Sets load home_assets first (when present), then the others in the order of `asset_sets:` (or by
name). An id an earlier set already has becomes `<set>/<id>` in the later one, in its objects and its
catalog entries alike (industry_assets/ceiling_light_001); every other id stays as it is, so layouts
made with home_assets alone still load.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from spatial_variety.catalog.query import Catalog
from spatial_variety.core.config import assets_dir
from spatial_variety.core.io import read_jsonl
from spatial_variety.core.models import ObjectRecord


FIRST_SET = "home_assets"  # keeps its ids whatever else is loaded


class AssetsMissing(FileNotFoundError):
    pass


@dataclass
class AssetSet:
    name: str  # its folder name
    root: Path
    manifest: dict


@dataclass
class Assets:
    root: Path  # the sv_assets folder (or the one set given directly)
    sets: list[AssetSet]
    catalog: Catalog
    objects: dict[str, ObjectRecord]  # usd made absolute

    @property
    def version(self) -> str:
        """For the run report: `home_assets 1.0.4, industry_assets 1.0.0`."""
        return ", ".join(f"{s.name} {s.manifest.get('version', '?')}" for s in self.sets)


def _is_set(folder: Path) -> bool:
    return (folder / "manifest.json").is_file() and (folder / "catalog" / "objects.jsonl").is_file()


def find_sets(root: Path, names: list[str] | None = None) -> list[Path]:
    """The set folders under `root` (sorted, or in the order of `names`); `root` itself if it is one."""
    if _is_set(root):
        return [root]
    found = {p.name: p for p in sorted(root.iterdir()) if _is_set(p)} if root.is_dir() else {}
    if not found:
        raise AssetsMissing(
            f"no asset sets in {root}: download sv_assets and put it there, or set SV_ASSETS "
            f"(or assets_dir in configs/spatial_variety.yaml) to where it is")
    if names is None:
        return list(found.values())
    unknown = [n for n in names if n not in found]
    if unknown:
        raise AssetsMissing(f"asset_sets {', '.join(unknown)} not in {root}; it has {', '.join(found)}")
    return [found[n] for n in names]


def set_names(root: str | Path) -> list[str]:
    """Names of the sets under `root` (or `root` itself if it is one), without loading them; [] if none."""
    root = Path(root)
    if _is_set(root):
        return [root.name]
    return [p.name for p in sorted(root.iterdir()) if _is_set(p)] if root.is_dir() else []


def load_assets(root: str | Path, names: list[str] | None = None, hidden: list[str] | None = None) -> Assets:
    """The sets under `root` (or only `names`) as one catalog; `hidden` categories are left out of it."""
    root = Path(root).resolve()
    folders = sorted(find_sets(root, names), key=lambda f: f.name != FIRST_SET)  # stable: the rest keep order
    sets, objects, owner, renames = [], {}, {}, {}
    for folder in folders:
        sets.append(AssetSet(folder.name, folder, json.loads((folder / "manifest.json").read_text())))
        moved = renames.setdefault(folder.name, {})
        for o in read_jsonl(folder / "catalog" / "objects.jsonl", ObjectRecord):
            if o.id in objects:
                new = f"{folder.name}/{o.id}"
                if new in objects or o.id in moved:
                    raise ValueError(f"asset {o.id} is twice in {folder.name}, or {new} is taken")
                moved[o.id], o.id = new, new
            o.usd = str(folder / o.usd)
            objects[o.id], owner[o.id] = o, folder.name
    catalog = Catalog([s.root / "catalog" for s in sets], names=[s.name for s in sets], renames=renames,
                      hidden=hidden)
    return Assets(root=root, sets=sets, catalog=catalog, objects=objects)


def assets_from_config(config: dict) -> Assets:
    return load_assets(assets_dir(config), config.get("asset_sets"), config.get("hidden_categories"))
