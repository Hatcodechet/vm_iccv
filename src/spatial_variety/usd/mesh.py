"""Triangles of the visible meshes of a USD stage, and the grid cells they cover seen from above.

Used by the scene reading (scene/reader.py). Everything is in the normalised frame (metres, Z up)
given by `stage.normalize_matrix`.
"""

import numpy as np
from pxr import Usd, UsdGeom


def render_meshes(stage: Usd.Stage) -> tuple[list[UsdGeom.Mesh], list[str]]:
    """Visible meshes with default or render purpose; falls back to all meshes if none are visible."""
    every, shown = [], []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        every.append(mesh)
        purpose = mesh.ComputePurpose()
        if purpose in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render) and \
                mesh.ComputeVisibility() != UsdGeom.Tokens.invisible:
            shown.append(mesh)
    if shown:
        return shown, []
    return every, (["no visible render meshes; measured all meshes"] if every else [])



def mesh_triangles(mesh: UsdGeom.Mesh, to_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """(points (N, 3), triangle vertex indices (T, 3)) in the normalised frame."""
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if pts is None or len(pts) == 0:
        return None
    pts = np.asarray(pts, dtype=float)
    xf = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=float) @ to_norm
    pts = np.c_[pts, np.ones(len(pts))] @ xf
    pts = pts[:, :3]
    if counts is None or idx is None or len(counts) == 0:
        return pts, np.zeros((0, 3), dtype=int)
    counts = np.asarray(counts, dtype=int)
    idx = np.asarray(idx, dtype=int)
    if counts.sum() != len(idx) or idx.max(initial=0) >= len(pts):
        return pts, np.zeros((0, 3), dtype=int)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.clip(counts - 2, 0, None)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    s = starts[face]
    tris = np.stack([idx[s], idx[s + k + 1], idx[s + k + 2]], axis=1)
    return pts, tris



def covered_cells(tris_xy: np.ndarray, cell: float) -> np.ndarray:
    """Unique grid cells (K, 2) covered by triangles (T, 3, 2) seen from above.

    Overlapping layers (glass over metal, duplicated shells) count once. Small triangles mark the
    cells of their corners and centre; large ones are rasterised at cell centres.
    """
    lo = np.floor(tris_xy.min(axis=1) / cell).astype(np.int64)
    hi = np.floor(tris_xy.max(axis=1) / cell).astype(np.int64)
    span = (hi - lo + 1).prod(axis=1)
    small = span <= 4
    marks = [np.floor(tris_xy[small].reshape(-1, 2) / cell).astype(np.int64),
             np.floor(tris_xy[small].mean(axis=1) / cell).astype(np.int64)]
    for t, l, h in zip(tris_xy[~small], lo[~small], hi[~small]):
        gx, gy = np.meshgrid(np.arange(l[0], h[0] + 1), np.arange(l[1], h[1] + 1), indexing="ij")
        centres = (np.c_[gx.ravel(), gy.ravel()] + 0.5) * cell
        a, b, c = t
        v0, v1, v2 = c - a, b - a, centres - a
        d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
        d20, d21 = v2 @ v0, v2 @ v1
        den = d00 * d11 - d01 * d01
        if den == 0:
            continue
        u = (d11 * d20 - d01 * d21) / den
        v = (d00 * d21 - d01 * d20) / den
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        marks.append(np.c_[gx.ravel(), gy.ravel()][inside])
    return np.unique(np.concatenate(marks), axis=0)
