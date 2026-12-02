"""Designed areas: the rooms a scene's designer named (rooms.json), laid onto the spaces.

A space read from the walls may hold several designed rooms (an open living room and kitchen) or
one room may be the whole space. Each room polygon is rasterised on the scene grid; within each
space, every room covering at least MIN_AREA_M2 becomes a DesignedArea. Cells of the space that no
kept room covers (gaps along walls, slivers of rooms that mostly lie elsewhere) go to the nearest
kept area, so the areas of a space cover it completely. "unknown" rooms stay "unknown": floor the
designer left unnamed, with no rule attached.

A space no room touches gets no areas; the agent then plans it from its shape alone.
"""

import numpy as np
from scipy import ndimage

from spatial_variety.core.geometry import points_in_polygon
from spatial_variety.core.models import DesignedArea, SceneSummary
from spatial_variety.scene.masks import SceneMasks, cell_center

MIN_AREA_M2 = 1.0


def _room_label_map(masks: SceneMasks, rooms: list[dict]) -> np.ndarray:
    """int map: r + 1 where room r covers the cell centre (first room wins where outlines overlap)."""
    nx, ny = masks.grid.shape
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    x, y = cell_center(masks.grid, ii.ravel(), jj.ravel())
    centres = np.c_[x, y]
    out = np.zeros(nx * ny, dtype=np.int32)
    for r, room in enumerate(rooms):
        poly = np.asarray(room.get("polygon") or [], dtype=float)
        if len(poly) < 3:
            continue
        inside = points_in_polygon(centres, poly) & (out == 0)
        out[inside] = r + 1
    return out.reshape(nx, ny)


def add_designed_areas(summary: SceneSummary, masks: SceneMasks, rooms: list[dict]) -> dict:
    """Fill `Space.areas` and `masks.areas` from a rooms list; returns a small report."""
    g = masks.grid
    cell_area = g.cell ** 2
    room_map = _room_label_map(masks, rooms)
    areas = np.zeros(g.shape, dtype=np.int32)
    next_label = 1
    report = {"spaces_with_areas": 0, "spaces_without_rooms": []}
    for space in summary.spaces:
        k = int(space.id[1:])
        cells = masks.labels == k
        ids, counts = np.unique(room_map[cells], return_counts=True)
        kept = [int(r) for r, c in sorted(zip(ids, counts), key=lambda t: -t[1])
                if r > 0 and c * cell_area >= MIN_AREA_M2]
        space.areas = []
        if not kept:
            report["spaces_without_rooms"].append(space.id)
            continue
        # Every cell of the space goes to its own kept room, else to the nearest kept room's cells.
        seed = np.where(cells & np.isin(room_map, kept), room_map, 0)
        _, (ni, nj) = ndimage.distance_transform_edt(seed == 0, return_indices=True)
        owner = np.where(cells, seed[ni, nj], 0)
        for n, r in enumerate(kept, 1):
            mine = owner == r
            ii, jj = np.nonzero(mine)
            x, y = cell_center(g, ii, jj)
            half = g.cell / 2
            space.areas.append(DesignedArea(
                id=f"{space.id}.A{n}", label=next_label,
                room_type=str(rooms[r - 1].get("room_type") or "unknown"),
                area_m2=round(float(mine.sum() * cell_area), 2),
                bbox_min=(round(float(x.min() - half), 2), round(float(y.min() - half), 2)),
                bbox_max=(round(float(x.max() + half), 2), round(float(y.max() + half), 2))))
            areas[mine] = next_label
            next_label += 1
        report["spaces_with_areas"] += 1
    masks.areas = areas
    return report
