"""Read the catalog the way the layout agent does: categories first, then a few objects of one category."""

import difflib
import json
import random
from pathlib import Path

from spatial_variety.core.models import CatalogEntry, CategorySummary

DEFAULT_LIMIT = 8


class UnknownCategory(KeyError):
    def __init__(self, name: str, suggestions: list[str]):
        super().__init__(name)
        self.name, self.suggestions = name, suggestions

    def __str__(self):
        hint = f"; did you mean {', '.join(self.suggestions)}?" if self.suggestions else ""
        return f"unknown category {self.name!r}{hint}"


class Catalog:
    """One catalog folder, or several (one per asset set) read as one: a category found in several sets
    lists the objects of all of them. `names`: the set of each folder (default: the folder above
    `catalog/`); `renames`: per set, ids that load under another id (assets.py); `hidden`: categories
    left out altogether (never listed, found or placed)."""

    def __init__(self, catalog_dirs: str | Path | list[str | Path], names: list[str] | None = None,
                 renames: dict[str, dict[str, str]] | None = None, hidden: list[str] | None = None):
        dirs = [catalog_dirs] if isinstance(catalog_dirs, (str, Path)) else catalog_dirs
        self.dirs = [Path(d) for d in dirs]
        self.set_of = dict(zip(self.dirs, names or [d.parent.name for d in self.dirs]))
        self.renames = renames or {}
        self.categories: dict[str, CategorySummary] = {}
        self._sources: dict[str, list[Path]] = {}
        for d in self.dirs:
            for c in json.loads((d / "categories.json").read_text())["categories"]:
                s = CategorySummary.model_validate(c)
                if s.name in (hidden or ()):
                    continue
                if old := self.categories.get(s.name):
                    s = CategorySummary(name=s.name, count=old.count + s.count,
                                        mounts=old.mounts + [m for m in s.mounts if m not in old.mounts])
                self.categories[s.name] = s
                self._sources.setdefault(s.name, []).append(d)
        if len(self.dirs) > 1:
            self.categories = dict(sorted(self.categories.items()))
        self._objects: dict[str, list[CatalogEntry]] = {}

    def sets_of(self, category: str) -> list[str]:
        """The asset sets that have objects of `category`."""
        return [self.set_of[d] for d in self._sources.get(category, [])]

    def list_categories(self) -> list[CategorySummary]:
        return list(self.categories.values())

    def categories_text(self) -> str:
        """Level 1 as one compact line, for a prompt: `bowl (2), chair (1), ...`."""
        return ", ".join(f"{c.name} ({c.count})" for c in self.categories.values())

    def objects(self, category: str) -> list[CatalogEntry]:
        if category not in self.categories:
            raise UnknownCategory(category, difflib.get_close_matches(category, self.categories, n=3))
        if category not in self._objects:
            entries = []
            for d in self._sources[category]:
                name = self.set_of[d]
                moved = self.renames.get(name, {})
                for o in json.loads((d / "by_category" / f"{category}.json").read_text())["objects"]:
                    e = CatalogEntry.model_validate(o)
                    e.id, e.asset_set = moved.get(e.id, e.id), name
                    entries.append(e)
            self._objects[category] = entries
        return self._objects[category]

    def get(self, object_id: str) -> CatalogEntry | None:
        if not hasattr(self, "_by_id"):
            self._by_id = {e.id: e for name in self.categories for e in self.objects(name)}
        return self._by_id.get(object_id)

    def similar_ids(self, object_id: str, n: int = 3) -> list[str]:
        """Ids close to one that does not exist: the same name in another set first, then close spellings."""
        self.get(object_id)
        base = object_id.split("/")[-1]
        same = [i for i in self._by_id if i != object_id and i.split("/")[-1] == base]
        close = difflib.get_close_matches(object_id, list(self._by_id), n=n)
        return list(dict.fromkeys(same + close))[:n]

    def find_objects(self, category: str, *, keyword: str | None = None, mount: str | None = None,
                     max_length_m: float | None = None, min_length_m: float | None = None,
                     max_width_m: float | None = None,
                     max_height_m: float | None = None, include_implausible: bool = False,
                     limit: int = DEFAULT_LIMIT, seed: int | None = None,
                     used: set[str] | frozenset = frozenset(),
                     sets: list[str] | None = None) -> tuple[list[CatalogEntry], int]:
        """Objects of one category that pass the filters, and how many passed before `limit`.

        Length is the longer horizontal side and width the shorter, so the filter ignores yaw.
        With `seed` the category is shuffled in an order fixed by (seed, category): each run sees a
        different `limit` of them instead of always the first ones in file order, while the same query
        in one run always returns the same list (and tighter or looser filters keep the order).
        Ids in `used` (already in the scene) go last. `sets`: the only asset sets to take objects from,
        in order of preference: set by set, each keeping the shuffled order with its used ids last;
        None takes every set.
        """
        hits = []
        pool = list(self.objects(category))
        if seed is not None:
            random.Random(f"{seed}:{category}").shuffle(pool)
        for e in pool:
            if sets is not None and e.asset_set not in sets:
                continue
            if not include_implausible and not e.size_plausible:
                continue
            if mount and e.mount != mount:
                continue
            length, width = max(e.size_m[:2]), min(e.size_m[:2])
            if max_length_m is not None and length > max_length_m:
                continue
            if min_length_m is not None and length < min_length_m:
                continue
            if max_width_m is not None and width > max_width_m:
                continue
            if max_height_m is not None and e.size_m[2] > max_height_m:
                continue
            if keyword and keyword.lower() not in f"{e.description} {e.id}".lower():
                continue
            hits.append(e)
        rank = {s: i for i, s in enumerate(sets or [])}
        # stable: keeps the shuffled order within each group
        hits.sort(key=lambda e: (rank.get(e.asset_set, len(rank)), e.id in used))
        return hits[:limit], len(hits)


def entry_line(e: CatalogEntry) -> str:
    """Level 2 row for a prompt: id, description, size, mount."""
    size = " x ".join(f"{v:.2f}" for v in e.size_m)
    return f"{e.id} | {e.description} | {size} m | {e.mount}"
