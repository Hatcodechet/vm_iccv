"""Read an empty scene from its geometry: floor, walls, doors, windows, and the spaces they enclose.

No room labels are used. Everything comes from a horizontal slice through the walls:

1. The floor is the largest upward-facing level in the lower half of the scene; the ceiling is the
   largest downward-facing level above it.
2. A top-down grid (5 cm cells) marks which floor cells are blocked by geometry between 0.2 m and
   1.8 m above the floor. Blocked cells are grown by one cell to seal small gaps in walls.
3. Doors and windows are found by name in the prim path (`/door...`, `/window...`; doorsills are not
   doors). All pieces under one such element form one instance, and the instance's whole top-down
   box is closed off: an open doorway would otherwise join the rooms on both sides, and the box also
   covers the door's swing, which must stay clear of furniture anyway. Rooms therefore separate at
   doors and are joined again through them. A scene without such names reads its doors as walls.
4. Each connected patch of free floor is a space. An open-plan area stays one space; the agent
   zones it later.
5. The outline of each space becomes wall segments, each with the openings beside it. Because of
   the grid and the sealing, a segment runs 5-10 cm in front of the real wall; its `face` records
   where the wall surface is, measured on a 1 cm raster of the same slice, so objects can stand flush.
"""

import re
from dataclasses import dataclass

import numpy as np
from pxr import Usd
from scipy import ndimage

from spatial_variety.core.models import Grid, Opening, SceneSummary, Space, WallSegment
from spatial_variety.scene.masks import EIGHT, FOUR, SceneMasks, cell_center
from spatial_variety.usd.mesh import covered_cells, mesh_triangles, render_meshes
from spatial_variety.usd.stage import normalize_info, normalize_matrix

MIN_OPENING_OVERLAP_M = 0.2  # an opening belongs to a wall it overlaps at least this much along the wall


@dataclass
class SceneSettings:
    cell: float = 0.05
    band_low: float = 0.2  # above the floor: skirting and doorsills stay below the slice
    band_high: float = 1.8
    seal_cells: int = 1  # blocked cells grow this much to close gaps between wall pieces
    min_space_m2: float = 1.0
    min_space_width_m: float = 0.5
    min_wall_m: float = 0.4
    sample_spacing: float = 0.02  # surface points this far apart, to rasterise thin vertical walls
    door_pattern: str = r"/door(?!sill)"
    window_pattern: str = r"/window"
    attach_cells: int = 3  # a door this close to a space belongs to it
    window_attach_cells: int = 8  # windows can sit at the outer face of a thick exterior wall
    face_res: float = 0.01  # raster for measuring where wall surfaces are
    face_reach: float = 0.25  # a wall surface is looked for this far behind a segment
    face_min_share: float = 0.3  # share of the segment that must show a surface


@dataclass
class ClassifiedGeometry:
    structure: np.ndarray  # (T, 3, 3)
    doors: list[np.ndarray]  # one triangle array per door instance
    windows: list[np.ndarray]


def _classify(path: str, s: SceneSettings) -> tuple[str, str | None]:
    """(class, instance key). The key is the path up to the matched element, so all pieces of one
    door (frame, leaf, handle) share it."""
    p = path.lower()
    for kind, pattern in (("window", s.window_pattern), ("door", s.door_pattern)):
        m = re.search(pattern, p)
        if m:
            end = p.find("/", m.end())
            return kind, p if end < 0 else p[:end]
    return "structure", None


def load_classified(stage: Usd.Stage, s: SceneSettings) -> tuple[ClassifiedGeometry, list[str]]:
    to_norm = normalize_matrix(normalize_info(stage))
    meshes, warnings = render_meshes(stage)
    structure: list[np.ndarray] = []
    instances: dict[str, dict[str, list[np.ndarray]]] = {"door": {}, "window": {}}
    for mesh in meshes:
        res = mesh_triangles(mesh, to_norm)
        if res is None or len(res[1]) == 0:
            continue
        pts, tris = res
        kind, key = _classify(str(mesh.GetPath()), s)
        if kind == "structure":
            structure.append(pts[tris])
        else:
            instances[kind].setdefault(key, []).append(pts[tris])
    geo = ClassifiedGeometry(
        structure=np.concatenate(structure) if structure else np.zeros((0, 3, 3)),
        doors=[np.concatenate(v) for _, v in sorted(instances["door"].items())],
        windows=[np.concatenate(v) for _, v in sorted(instances["window"].items())],
    )
    return geo, warnings


def _normals(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(n, axis=1)
    nz = np.divide(n[:, 2], norm, out=np.zeros(len(n)), where=norm > 0)
    return nz, norm / 2


def find_levels(tris: np.ndarray) -> tuple[float, float | None]:
    """(floor z, ceiling z or None) from the largest horizontal levels."""
    nz, area = _normals(tris)
    z = tris[:, :, 2].mean(axis=1)
    zmid = (z.min() + z.max()) / 2

    def biggest(sel):
        if not sel.any():
            return None
        bins = np.round(z[sel] / 0.01).astype(np.int64)
        ub, inv = np.unique(bins, return_inverse=True)
        return float(ub[np.argmax(np.bincount(inv, weights=area[sel]))] * 0.01)

    floor = biggest((nz > 0.95) & (z < zmid))
    if floor is None:
        raise ValueError("no floor found: no large upward-facing surface in the lower half")
    ceiling = biggest((nz < -0.95) & (z > floor + 1.5))
    return floor, ceiling


def sample_band(tris: np.ndarray, low: float, high: float, spacing: float, seed: int = 0) -> np.ndarray:
    """Surface points between heights `low` and `high`, about `spacing` apart."""
    if len(tris) == 0:
        return np.zeros((0, 3))
    zmin, zmax = tris[:, :, 2].min(axis=1), tris[:, :, 2].max(axis=1)
    tris = tris[(zmin <= high) & (zmax >= low)]
    if len(tris) == 0:
        return np.zeros((0, 3))
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    n = int(min(area.sum() / spacing ** 2, 5_000_000))
    rng = np.random.default_rng(seed)
    pts = [tris.reshape(-1, 3)]  # corners too, so slivers are not missed
    if n > 0 and area.sum() > 0:
        pick = rng.choice(len(tris), size=n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        pts.append(a[pick] + u[:, None] * (b[pick] - a[pick]) + v[:, None] * (c[pick] - a[pick]))
    pts = np.concatenate(pts)
    return pts[(pts[:, 2] >= low) & (pts[:, 2] <= high)]


def _mark(points: np.ndarray, grid: Grid) -> np.ndarray:
    mask = np.zeros(grid.shape, dtype=bool)
    if len(points) == 0:
        return mask
    ij = np.floor((points[:, :2] - [grid.x0, grid.y0]) / grid.cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < grid.shape[0]) & (ij[:, 1] < grid.shape[1])
    mask[ij[ok, 0], ij[ok, 1]] = True
    return mask


def _box_cells(tris: np.ndarray, grid: Grid, low: float, high: float) -> tuple[slice, slice] | None:
    """Grid window covered by the top-down box of the triangles that reach into [low, high]."""
    zmin, zmax = tris[:, :, 2].min(axis=1), tris[:, :, 2].max(axis=1)
    tris = tris[(zmin <= high) & (zmax >= low)]
    if len(tris) == 0:
        return None
    lo = np.floor((tris[:, :, :2].reshape(-1, 2).min(axis=0) - [grid.x0, grid.y0]) / grid.cell).astype(int)
    hi = np.floor((tris[:, :, :2].reshape(-1, 2).max(axis=0) - [grid.x0, grid.y0]) / grid.cell).astype(int)
    lo = np.clip(lo, 0, np.array(grid.shape) - 1)
    hi = np.clip(hi, 0, np.array(grid.shape) - 1)
    return slice(lo[0], hi[0] + 1), slice(lo[1], hi[1] + 1)


def build_masks(geo: ClassifiedGeometry, s: SceneSettings):
    """(masks, floor z, ceiling z, door boxes, window boxes, fine wall raster); boxes are grid windows
    per instance; the raster marks wall points at `face_res` on the same origin as the grid."""
    everything = np.concatenate([geo.structure, *geo.doors, *geo.windows])
    floor_z, ceiling_z = find_levels(geo.structure if len(geo.structure) else everything)
    lo = everything[:, :, :2].reshape(-1, 2).min(axis=0) - s.cell
    hi = everything[:, :, :2].reshape(-1, 2).max(axis=0) + s.cell
    shape = tuple(int(v) for v in np.ceil((hi - lo) / s.cell))
    grid = Grid(x0=float(lo[0]), y0=float(lo[1]), cell=s.cell, shape=shape)

    # Floor: upward faces at floor level (doorsills sit a little higher).
    st = geo.structure
    nz, _ = _normals(st)
    zc = st[:, :, 2].mean(axis=1)
    at_floor = st[(nz > 0.95) & (np.abs(zc - floor_z) <= 0.05)]
    floor = np.zeros(shape, dtype=bool)
    if len(at_floor):
        cells = covered_cells(at_floor[:, :, :2] - lo, s.cell)
        ok = (cells[:, 0] >= 0) & (cells[:, 1] >= 0) & (cells[:, 0] < shape[0]) & (cells[:, 1] < shape[1])
        floor[cells[ok, 0], cells[ok, 1]] = True
    floor |= ndimage.binary_closing(floor, EIGHT, iterations=1)

    low, high = floor_z + s.band_low, floor_z + s.band_high
    band = sample_band(st, low, high, s.sample_spacing)
    blocked = ndimage.binary_dilation(_mark(band, grid), EIGHT, iterations=s.seal_cells)
    k = round(s.cell / s.face_res)
    fine = _mark(band, Grid(x0=grid.x0, y0=grid.y0, cell=s.cell / k, shape=(shape[0] * k, shape[1] * k)))
    top = (ceiling_z if ceiling_z is not None else floor_z + 3.0) - 0.05
    door, window = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    door_boxes = [_box_cells(t, grid, low, high) for t in geo.doors]
    window_boxes = [_box_cells(t, grid, floor_z + 0.05, top) for t in geo.windows]
    for box in door_boxes:
        if box:
            door[box] = True
    for box in window_boxes:
        if box:
            window[box] = True

    free = floor & ~blocked & ~door & ~window
    labels, n = ndimage.label(free, FOUR)
    areas = ndimage.sum_labels(free, labels, index=np.arange(1, n + 1)) * s.cell ** 2
    # Strips narrower than min_space_width_m (slab edges outside walls, gaps behind cabinets) are
    # not spaces: nothing can stand there.
    core = ndimage.binary_erosion(free, EIGHT, iterations=max(1, round(s.min_space_width_m / 2 / s.cell)))
    has_core = np.zeros(n + 1, dtype=bool)
    has_core[np.unique(labels[core])] = True
    keep = [k + 1 for k in np.argsort(-areas) if areas[k] >= s.min_space_m2 and has_core[k + 1]]
    relabel = np.zeros(n + 1, dtype=np.int32)
    relabel[keep] = np.arange(1, len(keep) + 1)
    masks = SceneMasks(grid=grid, floor=floor, blocked=blocked, door=door, window=window, labels=relabel[labels])
    return masks, floor_z, ceiling_z, door_boxes, window_boxes, fine


def _wall_face(fine: np.ndarray, g: Grid, side: str, line: float, lo: float, hi: float,
               s: SceneSettings) -> float | None:
    """Coordinate of the wall surface behind a segment at `line` spanning [lo, hi] along the wall.

    Per 1 cm column, the first wall point behind the line; the median over the columns that have
    one. Rounded towards the line, so an object pushed there never goes into the wall.
    """
    res = s.face_res
    along_x = side in ("north", "south")
    o_along, o_across = (g.x0, g.y0) if along_x else (g.y0, g.x0)
    a0 = int(np.ceil((lo - o_along) / res)) + round(s.cell / res)  # skip a cell at each end: corners
    a1 = int(np.floor((hi - o_along) / res)) - round(s.cell / res)
    c = int(round((line - o_across) / res))
    reach = int(round(s.face_reach / res))
    n_across = fine.shape[1] if along_x else fine.shape[0]
    a0, a1 = max(a0, 0), min(a1, fine.shape[0] if along_x else fine.shape[1])
    if a1 - a0 < 1:
        return None
    outward = 1 if side in ("north", "east") else -1
    if outward > 0:
        c0, c1 = c, min(c + reach, n_across)
    else:
        c0, c1 = max(c - reach, 0), c
    if c1 <= c0:
        return None
    strip = fine[a0:a1, c0:c1] if along_x else fine[c0:c1, a0:a1].T  # (along, across)
    if outward < 0:
        strip = strip[:, ::-1]
    hit = strip.any(axis=1)
    if hit.mean() < s.face_min_share:
        return None
    depth = np.median(strip[hit].argmax(axis=1)) * res
    return round(float(line + outward * depth), 3)


def _wall_axis(masks: SceneMasks, box: tuple[slice, slice]) -> int:
    """0 if the wall holding this opening runs along X, 1 if along Y: walls continue past its ends."""
    nx, ny = masks.grid.shape
    bx, by = box
    reach = 4
    def wall_at(xs, ys):
        return masks.blocked[max(xs.start, 0):min(xs.stop, nx), max(ys.start, 0):min(ys.stop, ny)].sum()
    along_x = wall_at(slice(bx.start - reach, bx.start), by) + wall_at(slice(bx.stop, bx.stop + reach), by)
    along_y = wall_at(bx, slice(by.start - reach, by.start)) + wall_at(bx, slice(by.stop, by.stop + reach))
    return 0 if along_x >= along_y else 1


def _openings(masks: SceneMasks, boxes: list, tris_list: list[np.ndarray], kind: str, prefix: str,
              floor_z: float, s: SceneSettings) -> tuple[list[Opening], np.ndarray]:
    """Openings next to at least one space, and a label map of their boxes (k = k-th opening)."""
    g = masks.grid
    attach = s.window_attach_cells if kind == "window" else s.attach_cells
    out, label_map = [], np.zeros(g.shape, dtype=np.int32)
    for box, tris in zip(boxes, tris_list):
        if box is None:
            continue
        cells = np.zeros(g.shape, dtype=bool)
        cells[box] = True
        ring = ndimage.binary_dilation(cells, EIGHT, iterations=attach)
        touching = sorted({int(v) for v in np.unique(masks.labels[ring]) if v > 0})
        if not touching:
            continue  # not next to any space, e.g. a window onto a void
        extent = [box[0].stop - box[0].start, box[1].stop - box[1].start]
        # A window is thin across its wall. A door's box also holds its swing, so its wall is the
        # one that continues past both ends.
        axis = int(np.argmax(extent)) if kind == "window" else _wall_axis(masks, box)
        width = extent[axis] * g.cell
        cx, cy = cell_center(g, (box[0].start + box[0].stop - 1) / 2, (box[1].start + box[1].stop - 1) / 2)
        spaces = [f"S{t}" for t in touching] if len(touching) > 1 else [f"S{touching[0]}", "outside"]
        op = Opening(id=f"{prefix}{len(out) + 1}", kind=kind, center=(round(float(cx), 2), round(float(cy), 2)),
                     width_m=round(width, 2), along="xy"[axis], spaces=spaces)
        if kind == "window":
            op.sill_m = round(float(tris[:, :, 2].min() - floor_z), 2)
            op.top_m = round(float(tris[:, :, 2].max() - floor_z), 2)
        out.append(op)
        label_map[cells & (label_map == 0)] = len(out)
    return out, label_map


def _wall_segments(masks: SceneMasks, label: int, sid: str, op_maps: list[tuple[np.ndarray, list[Opening]]],
                   s: SceneSettings, fine: np.ndarray | None = None) -> list[WallSegment]:
    """Outline of one space as axis-aligned wall segments. `op_maps` holds (grown label map, openings)."""
    m = masks.labels == label
    g = masks.grid
    nx, ny = g.shape
    padded = np.pad(m, 1)
    segs = []
    # The edge lies between a space cell and the non-space cell on `side`.
    for side, (di, dj) in (("north", (0, 1)), ("east", (1, 0)), ("south", (0, -1)), ("west", (-1, 0))):
        edge = m & ~padded[1 + di:1 + di + nx, 1 + dj:1 + dj + ny]
        along_x = di == 0
        lines = np.argwhere(edge)
        if len(lines) == 0:
            continue
        key = lines[:, 1] if along_x else lines[:, 0]
        pos = lines[:, 0] if along_x else lines[:, 1]
        for k in np.unique(key):
            run = np.sort(pos[key == k])
            for chunk in np.split(run, np.nonzero(np.diff(run) > 1)[0] + 1):
                length = len(chunk) * g.cell
                if length < s.min_wall_m:
                    continue
                if along_x:
                    yline = g.y0 + (k + (1 if dj > 0 else 0)) * g.cell
                    a, b = (g.x0 + chunk[0] * g.cell, yline), (g.x0 + (chunk[-1] + 1) * g.cell, yline)
                    outside = np.array([(i, k + dj) for i in chunk])
                else:
                    xline = g.x0 + (k + (1 if di > 0 else 0)) * g.cell
                    a, b = (xline, g.y0 + chunk[0] * g.cell), (xline, g.y0 + (chunk[-1] + 1) * g.cell)
                    outside = np.array([(k + di, j) for j in chunk])
                outside = outside[(outside[:, 0] >= 0) & (outside[:, 1] >= 0)
                                  & (outside[:, 0] < nx) & (outside[:, 1] < ny)]
                found = set()
                direction = "x" if along_x else "y"
                ax = 0 if along_x else 1
                w0, w1 = sorted((a[ax], b[ax]))
                for grown, ops in op_maps:
                    for v in np.unique(grown[outside[:, 0], outside[:, 1]]):
                        if v == 0:
                            continue
                        op = ops[v - 1]
                        if op.along != direction:  # only openings in a parallel wall
                            continue
                        o0, o1 = op.center[ax] - op.width_m / 2, op.center[ax] + op.width_m / 2
                        if min(w1, o1) - max(w0, o0) >= min(MIN_OPENING_OVERLAP_M, op.width_m / 2):
                            found.add(op.id)
                line = a[1 - ax]
                face = _wall_face(fine, g, side, line, w0, w1, s) if fine is not None else None
                segs.append(WallSegment(id="", side=side, start=(round(a[0], 2), round(a[1], 2)),
                                        end=(round(b[0], 2), round(b[1], 2)), length_m=round(length, 2),
                                        openings=sorted(found), face=face))
    for i, w in enumerate(segs, 1):
        w.id = f"{sid}.W{i}"
    return segs


def read_scene(stage: Usd.Stage, name: str, usd_path: str,
               s: SceneSettings | None = None) -> tuple[SceneSummary, SceneMasks]:
    s = s or SceneSettings()
    geo, warnings = load_classified(stage, s)
    if not geo.doors:
        warnings.append("no door prims found by name; doors read as walls and rooms may not connect")
    masks, floor_z, ceiling_z, door_boxes, window_boxes, fine = build_masks(geo, s)
    doors, door_map = _openings(masks, door_boxes, geo.doors, "door", "D", floor_z, s)
    windows, win_map = _openings(masks, window_boxes, geo.windows, "window", "N", floor_z, s)
    openings = doors + windows
    # Each opening's label spread over nearby cells, so a wall picks up openings just beyond its edge.
    op_maps = [(ndimage.grey_dilation(door_map, size=(2 * s.attach_cells + 1,) * 2), doors),
               (ndimage.grey_dilation(win_map, size=(2 * s.window_attach_cells + 1,) * 2), windows)]
    spaces = []
    for label in range(1, int(masks.labels.max()) + 1):
        sid = f"S{label}"
        cells = np.argwhere(masks.labels == label)
        x, y = cell_center(masks.grid, cells[:, 0], cells[:, 1])
        half = masks.grid.cell / 2
        neighbors = sorted({t for o in doors if sid in o.spaces for t in o.spaces if t != sid},
                           key=lambda t: (t == "outside", t))
        spaces.append(Space(
            id=sid, area_m2=round(len(cells) * masks.grid.cell ** 2, 2),
            bbox_min=(round(float(x.min() - half), 2), round(float(y.min() - half), 2)),
            bbox_max=(round(float(x.max() + half), 2), round(float(y.max() + half), 2)),
            centroid=(round(float(x.mean()), 2), round(float(y.mean()), 2)),
            walls=_wall_segments(masks, label, sid, op_maps, s, fine),
            openings=[o.id for o in openings if sid in o.spaces], neighbors=neighbors))
    summary = SceneSummary(
        name=name, usd=usd_path, floor_z=round(floor_z, 3),
        ceiling_height_m=round(ceiling_z - floor_z, 2) if ceiling_z is not None else None,
        grid=masks.grid, spaces=spaces, openings=openings, warnings=warnings)
    return summary, masks
