"""Grid helpers: integral images for fast box tests, directions and yaw."""

import math

import numpy as np

DIR_VEC = {"+X": (1, 0), "-X": (-1, 0), "+Y": (0, 1), "-Y": (0, -1)}
DIR_ANGLE = {"+X": 0, "+Y": 90, "-X": 180, "-Y": 270}
ANGLE_DIR = {v: k for k, v in DIR_ANGLE.items()}
SIDE_INWARD = {"north": "-Y", "south": "+Y", "east": "-X", "west": "+X"}  # wall on that side -> facing in
YAWS = (0, 90, 180, 270)


def integral(mask: np.ndarray) -> np.ndarray:
    """Summed-area table with a zero row and column in front: sum over [i0,i1) x [j0,j1) in O(1)."""
    out = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    out[1:, 1:] = np.cumsum(np.cumsum(mask.astype(np.int64), axis=0), axis=1)
    return out


def box_sum(ii: np.ndarray, i0, j0, i1, j1) -> np.ndarray:
    """Vectorised sums over boxes [i0,i1) x [j0,j1); indices are clipped to the grid."""
    nx, ny = ii.shape[0] - 1, ii.shape[1] - 1
    i0, i1 = np.clip(i0, 0, nx), np.clip(i1, 0, nx)
    j0, j1 = np.clip(j0, 0, ny), np.clip(j1, 0, ny)
    return ii[i1, j1] - ii[i0, j1] - ii[i1, j0] + ii[i0, j0]


def box_area(i0, j0, i1, j1, shape) -> np.ndarray:
    """Number of cells of each box that lie on the grid."""
    nx, ny = shape
    return (np.clip(i1, 0, nx) - np.clip(i0, 0, nx)) * (np.clip(j1, 0, ny) - np.clip(j0, 0, ny))


def rotate(direction: str | None, yaw: int) -> str | None:
    """World direction of a local direction after turning the object by `yaw` degrees."""
    if direction is None:
        return None
    return ANGLE_DIR[(DIR_ANGLE[direction] + yaw) % 360]


def yaw_to_face(local_front: str, world_dir: str) -> int:
    return (DIR_ANGLE[world_dir] - DIR_ANGLE[local_front]) % 360


def rotated_rect(bmin, bmax, yaw: int) -> tuple[float, float, float, float]:
    """Top-down box (x0, y0, x1, y1) of the local box [bmin, bmax] after turning by `yaw`, around the origin."""
    c, s = round(math.cos(math.radians(yaw))), round(math.sin(math.radians(yaw)))
    xs, ys = [], []
    for x in (bmin[0], bmax[0]):
        for y in (bmin[1], bmax[1]):
            xs.append(c * x - s * y)
            ys.append(s * x + c * y)
    return min(xs), min(ys), max(xs), max(ys)


def opposite(direction: str) -> str:
    return {"+X": "-X", "-X": "+X", "+Y": "-Y", "-Y": "+Y"}[direction]
