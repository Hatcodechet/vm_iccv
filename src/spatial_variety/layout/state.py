"""The layout being built: the scene's masks, its zones, and the objects placed so far.

Besides the hard rules for the robot, two kinds of floor are kept clear so a room looks usable, worked
out once when the scene is opened (`keep_clear`):
- door approaches: in front of every door, on each side, `door_approach_m` deep and the door's width
  plus `door_approach_margin_m` on each end; nobody puts a cabinet right at a door;
- the main path: within each space, the walking routes that link its doors (a minimum spanning tree
  of door-to-door routes that keep away from walls), `main_path_width_m` wide.
"""

import math
from dataclasses import dataclass

from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree

from spatial_variety.catalog.query import Catalog
from spatial_variety.layout.rules import Rule, Rules
from spatial_variety.core.models import (CatalogEntry, Layout, ObjectRecord, Placement, SceneSummary, Zone,
                                      ZoneRegion)
from spatial_variety.scene.masks import EIGHT, SceneMasks, cell_center


RECT_TOLERANCE_M = 0.01  # a box must reach this far into a cell to cover it


@dataclass
class LayoutSettings:
    robot_radius_m: float = 0.25  # free path kept between doors and to the front of objects
    front_clearance_m: float = 0.5  # in front of objects that have a front (doors, drawers, a seat)
    floor_level_m: float = 0.5  # objects whose bottom is lower than this occupy the floor
    robot_height_m: float = 2.0  # the robot cannot pass under anything lower: hung below it, a wall object deeper than 0.2 m
                                 # keeps off door approaches, the main path and the room in front of others
    wall_height_m: float = 1.2  # default bottom height of wall-mounted objects
    wall_reach_m: float = 2.8  # wall objects and curtains keep their top below this, however high the ceiling
    above_gap_m: float = 0.6  # default gap for `above`, e.g. a range hood over a cooker
    door_clear_height_m: float = 2.1
    door_approach_m: float = 0.9  # floor kept clear in front of each door, on both sides
    door_approach_margin_m: float = 0.1  # ... and this much past each end of the doorway
    main_path_width_m: float = 0.9  # walking routes between the doors of a space; 0 turns them off
    surface_margin_m: float = 0.02  # small objects keep this far from a surface's edge
    surface_items_min: int = 3  # things on one surface: at most this many, or area x the next if more
    surface_items_per_m2: float = 4.0  # a dining table about 7, a nightstand 3
    max_checked: int = 40  # best-scored candidates tried against the slower checks


class LayoutError(ValueError):
    """A request the layout cannot carry out; the message says why, for the agent to read."""


class LayoutState:
    def __init__(self, summary: SceneSummary, masks: SceneMasks, catalog: Catalog,
                 objects: dict[str, ObjectRecord], settings: LayoutSettings | None = None,
                 rules: Rules | None = None):
        self.summary, self.masks, self.catalog, self.objects = summary, masks, catalog, objects
        self.s = settings or LayoutSettings()
        self.rules = rules  # placement rules per kind of object; None: only the agent's relations
        # zone type -> rule kind -> m2 of zone per object: a per_zone limit that grows with the zone
        self.per_m2: dict[str, dict[str, float]] = {}
        self.grid = masks.grid
        self.zones: dict[str, Zone] = {}
        self.zone_cells: dict[str, np.ndarray] = {}
        self.placements: dict[str, Placement] = {}
        self._next_id = 1
        self.spaces = {sp.id: sp for sp in summary.spaces}
        self.walls = {w.id: w for sp in summary.spaces for w in sp.walls}
        self.openings = {o.id: o for o in summary.openings}
        self.walkable = (masks.labels > 0) | masks.door
        self.wall_mask = masks.blocked & ~masks.door
        self.door_cells = self._door_cells()
        self.robot_struct = self._disk(self.s.robot_radius_m)
        self.door_approach = self._door_approaches()
        self.main_path = self._main_paths()
        self.keep_clear = (self.door_approach | self.main_path) & (masks.labels > 0)

    # ---- geometry helpers -------------------------------------------------------------------
    def _disk(self, radius_m: float) -> np.ndarray:
        r = max(1, int(math.ceil(radius_m / self.grid.cell)))
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        return x * x + y * y <= r * r

    def _door_cells(self) -> dict[str, np.ndarray]:
        """Cells of each door box, found by labelling the door mask and matching door centres."""
        comp, _ = ndimage.label(self.masks.door, EIGHT)
        out = {}
        for o in self.summary.openings:
            if o.kind != "door":
                continue
            i, j = self.world_to_cell(*o.center)
            k = comp[i, j] if self._in_grid(i, j) else 0
            if k:
                out[o.id] = comp == k
        return out

    def _door_approaches(self) -> np.ndarray:
        out = np.zeros(self.grid.shape, dtype=bool)
        depth = int(round(self.s.door_approach_m / self.grid.cell))
        margin = int(round(self.s.door_approach_margin_m / self.grid.cell))
        if depth <= 0:
            return out
        for oid, cells in self.door_cells.items():
            ii, jj = np.nonzero(cells)
            i0, i1, j0, j1 = ii.min(), ii.max() + 1, jj.min(), jj.max() + 1
            if self.openings[oid].along == "x":  # the doorway spans x; people come and go along y
                xs = slice(max(i0 - margin, 0), i1 + margin)
                out[xs, max(j0 - depth, 0):j0] = True
                out[xs, j1:j1 + depth] = True
            else:
                ys = slice(max(j0 - margin, 0), j1 + margin)
                out[max(i0 - depth, 0):i0, ys] = True
                out[i1:i1 + depth, ys] = True
        return out & (self.masks.labels > 0)

    def _main_paths(self) -> np.ndarray:
        """Door-to-door walking routes of every space with two or more doors, as a band of cells."""
        out = np.zeros(self.grid.shape, dtype=bool)
        width = self.s.main_path_width_m
        if width <= 0:
            return out
        cell = self.grid.cell
        half = width / 2
        for sp in self.summary.spaces:
            doors = [d for d in self.space_doors(sp.id) if d in self.door_cells]
            if len(doors) < 2:
                continue
            space = self.masks.labels == int(sp.id[1:])
            nodes = space.copy()
            for d in doors:
                nodes |= self.door_cells[d]
            # Routes keep off walls: steps closer than half the path width to a wall cost more.
            clear = ndimage.distance_transform_edt(nodes) * cell
            cost = 1 + 4 * np.clip((half - clear) / half, 0, None)
            index = -np.ones(self.grid.shape, dtype=np.int64)
            ii, jj = np.nonzero(nodes)
            index[ii, jj] = np.arange(len(ii))
            rows, cols, wts = [], [], []
            nx, ny = self.grid.shape
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                ti, tj = ii + di, jj + dj
                ok = (ti >= 0) & (ti < nx) & (tj >= 0) & (tj < ny)
                a, b = index[ii[ok], jj[ok]], index[ti[ok], tj[ok]]
                keep = b >= 0
                step = math.hypot(di, dj) * cell
                w = step * (cost[ii[ok], jj[ok]][keep] + cost[ti[ok], tj[ok]][keep]) / 2
                rows += [a[keep], b[keep]]
                cols += [b[keep], a[keep]]
                wts += [w, w]
            n = len(ii)
            graph = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
            sources = []
            for d in doors:
                di_, dj_ = np.nonzero(self.door_cells[d])
                c = np.argmin((di_ - di_.mean()) ** 2 + (dj_ - dj_.mean()) ** 2)
                sources.append(index[di_[c], dj_[c]])
            dist, pred = dijkstra(graph, indices=sources, return_predecessors=True)
            between = dist[:, sources]
            between[~np.isfinite(between)] = 0  # unreachable pairs: no route
            tree = minimum_spanning_tree(between).tocoo()
            route = np.zeros(n, dtype=bool)
            for a, b in zip(tree.row, tree.col):
                v = sources[b]
                while v >= 0 and v != sources[a]:
                    route[v] = True
                    v = pred[a, v]
            band = np.zeros(self.grid.shape, dtype=bool)
            band[ii[route], jj[route]] = True
            band = ndimage.binary_dilation(band, self._disk(max(half - cell / 2, cell)))
            out |= band & space
        return out

    def _in_grid(self, i, j) -> bool:
        return 0 <= i < self.grid.shape[0] and 0 <= j < self.grid.shape[1]

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.grid.x0) // self.grid.cell), int((y - self.grid.y0) // self.grid.cell)

    def rect_cells(self, rmin, rmax) -> tuple[slice, slice]:
        """Cells the box reaches into by more than RECT_TOLERANCE (objects pushed flush to a wall sit off the grid)."""
        g = self.grid
        tol = RECT_TOLERANCE_M / g.cell
        i0 = int(math.floor((rmin[0] - g.x0) / g.cell + tol))
        j0 = int(math.floor((rmin[1] - g.y0) / g.cell + tol))
        i1 = int(math.ceil((rmax[0] - g.x0) / g.cell - tol))
        j1 = int(math.ceil((rmax[1] - g.y0) / g.cell - tol))
        nx, ny = g.shape
        return slice(max(i0, 0), min(i1, nx)), slice(max(j0, 0), min(j1, ny))

    def floor_z(self) -> float:
        return self.summary.floor_z

    def wall_reach(self) -> tuple[float, str]:
        """How high above the floor wall objects may reach, and what sets it ("ceiling" or "wall reach")."""
        ceiling = self.summary.ceiling_height_m
        if ceiling and ceiling <= self.s.wall_reach_m:
            return ceiling, "ceiling"
        return self.s.wall_reach_m, "wall reach"

    # ---- zones ------------------------------------------------------------------------------
    def add_zone(self, zone: Zone) -> np.ndarray:
        if zone.id in self.zones:
            raise LayoutError(f"zone {zone.id!r} already exists")
        if zone.space not in self.spaces:
            raise LayoutError(f"unknown space {zone.space!r}; spaces are {', '.join(self.spaces)}")
        k = int(zone.space[1:])
        cells = self.masks.labels == k
        if zone.region.areas:
            by_id = {a.id: a for a in self.spaces[zone.space].areas}
            bad = [a for a in zone.region.areas if a not in by_id]
            if bad or self.masks.areas is None:
                raise LayoutError(f"{', '.join(bad) or zone.region.areas} not areas of {zone.space}; "
                                  f"its areas are {', '.join(by_id) or 'none'}")
            cells = cells & np.isin(self.masks.areas, [by_id[a].label for a in zone.region.areas])
        else:
            cells = cells & self._band(cells, zone.region)
        for other in self.zones.values():  # zones never overlap; later ones take what is left
            if other.space == zone.space:
                cells &= ~self.zone_cells[other.id]
        if not cells.any():
            taken = [o.id for o in self.zones.values() if o.space == zone.space]
            raise LayoutError(f"zone {zone.id!r} would be empty: space {zone.space} is already covered by zone "
                              f"{', '.join(taken)}. Remove that zone and define both again, each with its own "
                              f"areas (or side and fraction), the more specific one first")
        self.zones[zone.id] = zone
        self.zone_cells[zone.id] = cells
        return cells

    def _band(self, space_cells: np.ndarray, region: ZoneRegion) -> np.ndarray:
        if region.side is None or region.fraction >= 1:
            return np.ones_like(space_cells)
        ii, jj = np.nonzero(space_cells)
        x, y = cell_center(self.grid, ii, jj)
        nx, ny = self.grid.shape
        xs, ys = cell_center(self.grid, np.arange(nx), np.arange(ny))
        band = np.zeros_like(space_cells)
        f = region.fraction
        if region.side in ("west", "east"):
            lo, hi = x.min(), x.max()
            sel = xs <= lo + f * (hi - lo) if region.side == "west" else xs >= hi - f * (hi - lo)
            band[sel, :] = True
        else:
            lo, hi = y.min(), y.max()
            sel = ys <= lo + f * (hi - lo) if region.side == "south" else ys >= hi - f * (hi - lo)
            band[:, sel] = True
        return band

    def per_zone_limit(self, rule, zone_id: str) -> int | None:
        """How many of a rule's kind the zone holds: the rule's per_zone, or one per `per_m2` of the zone
        where its zone type says so."""
        per = self.per_m2.get(self.zones[zone_id].zone_type or "", {}).get(rule.kind)
        if per is None or rule.per_zone is None:
            return rule.per_zone
        return max(1, math.ceil(self.zone_area_m2(zone_id) / per - 1e-6))

    def zone_area_m2(self, zone_id: str) -> float:
        return float(self.zone_cells[zone_id].sum() * self.grid.cell ** 2)

    def zone_centroid(self, zone_id: str) -> tuple[float, float]:
        ii, jj = np.nonzero(self.zone_cells[zone_id])
        x, y = cell_center(self.grid, ii, jj)
        return float(x.mean()), float(y.mean())

    def space_doors(self, space_id: str) -> list[str]:
        return [o.id for o in self.summary.openings if o.kind == "door" and space_id in o.spaces]

    # ---- objects ----------------------------------------------------------------------------
    def entry(self, object_id: str) -> CatalogEntry:
        e = self.catalog.get(object_id)
        if e is None:
            near = self.catalog.similar_ids(object_id)
            hint = f" (did you mean {', '.join(near)}?)" if near else ""
            raise LayoutError(f"unknown object id {object_id!r}{hint}; use find_objects to get ids")
        return e

    def rule_for(self, entry: CatalogEntry) -> Rule | None:
        return self.rules.rule_for(entry) if self.rules else None

    def of_kind(self, kind: str, space_id: str) -> list[Placement]:
        """Placements in a space that are of a rule kind (a category or a named subset)."""
        return [p for p in self.placements.values()
                if p.zone in self.zones and self.zones[p.zone].space == space_id
                and self.rules is not None and self.rules.is_kind(self.catalog.get(p.object_id), kind)]

    def is_floor_level(self, p: Placement) -> bool:
        return p.z_base < self.floor_z() + self.s.floor_level_m

    def floor_occupancy(self, exclude: set[str] | None = None) -> np.ndarray:
        occ = np.zeros(self.grid.shape, dtype=bool)
        for p in self.placements.values():
            if exclude and p.id in exclude:
                continue
            if p.parent is None and self.is_floor_level(p):
                occ[self.rect_cells(p.rect_min, p.rect_max)] = True
        return occ

    def reserved_fronts(self, except_ids: set[str] = frozenset()) -> np.ndarray:
        """Cells kept clear in front of placed objects that have a front (fridge doors, drawers)."""
        out = np.zeros(self.grid.shape, dtype=bool)
        depth = self.s.front_clearance_m
        for p in self.placements.values():
            if p.id in except_ids or p.front is None or p.parent or not self.is_floor_level(p):
                continue
            entry = self.catalog.get(p.object_id)
            if entry is None or not entry.needs_front:
                continue
            (x0, y0), (x1, y1) = p.rect_min, p.rect_max
            box = {"+X": ((x1, y0), (x1 + depth, y1)), "-X": ((x0 - depth, y0), (x0, y1)),
                   "+Y": ((x0, y1), (x1, y1 + depth)), "-Y": ((x0, y0 - depth), (x1, y0))}[p.front]
            strip = np.zeros(self.grid.shape, dtype=bool)
            strip[self.rect_cells(*box)] = True
            strip[self.rect_cells(p.rect_min, p.rect_max)] = False  # off the grid, both reach into one cell
            out |= strip
        return out

    def new_id(self) -> str:
        pid = f"p{self._next_id}"
        self._next_id += 1
        return pid

    def add(self, p: Placement) -> None:
        self.placements[p.id] = p

    def remove(self, pid: str) -> list[str]:
        """Remove a placement and everything standing on it; returns the removed ids."""
        if pid not in self.placements:
            raise LayoutError(f"no placement {pid!r}")
        gone = [pid]
        for child in [c.id for c in self.placements.values() if c.parent == pid]:
            gone += self.remove(child)
        self.placements.pop(pid, None)
        return gone

    def layout(self) -> Layout:
        return Layout(scene=self.summary.name, zones=list(self.zones.values()),
                      placements=list(self.placements.values()))

    @classmethod
    def from_scene_dir(cls, scene_dir: str | Path, assets, settings: LayoutSettings | None = None,
                       rules: Rules | None = None) -> "LayoutState":
        """State for an empty scene read into `scene_dir` (scene.json, masks.npz), with `assets` (sv_assets)."""
        scene_dir = Path(scene_dir)
        summary = SceneSummary.model_validate_json((scene_dir / "scene.json").read_text())
        masks = SceneMasks.load(scene_dir / "masks.npz", summary.grid)
        return cls(summary, masks, assets.catalog, assets.objects, settings, rules)

    def load(self, layout: Layout) -> None:
        """Restore zones and placements saved by `layout()`."""
        for z in layout.zones:
            self.add_zone(z)
        for p in layout.placements:
            self.add(p)
            self._next_id = max(self._next_id, int(p.id[1:]) + 1)
