"""Top-down masks of an empty scene, as the scene reading writes them to structure/masks.npz.

Cell (i, j) of every mask covers x = grid.x0 + i*cell, y = grid.y0 + j*cell (see core.models.Grid).
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from spatial_variety.core.models import Grid

FOUR = ndimage.generate_binary_structure(2, 1)
EIGHT = ndimage.generate_binary_structure(2, 2)


@dataclass
class SceneMasks:
    grid: Grid
    floor: np.ndarray  # bool (nx, ny): floor surface present
    blocked: np.ndarray  # bool: walls and other geometry at body height
    door: np.ndarray  # bool: door boxes, including the swing
    window: np.ndarray  # bool
    labels: np.ndarray  # int: 0 = not free, k = space S<k>
    areas: np.ndarray | None = None  # int: 0 = none, k = DesignedArea with label k; None without rooms

    def save(self, path) -> None:
        extra = {"areas": self.areas} if self.areas is not None else {}
        np.savez_compressed(path, floor=self.floor, blocked=self.blocked, door=self.door, window=self.window,
                            labels=self.labels, grid=np.array([self.grid.x0, self.grid.y0, self.grid.cell]),
                            **extra)

    @classmethod
    def load(cls, path, grid: Grid) -> "SceneMasks":
        d = np.load(path)
        return cls(grid=grid, floor=d["floor"], blocked=d["blocked"], door=d["door"], window=d["window"],
                   labels=d["labels"], areas=d["areas"] if "areas" in d.files else None)


def cell_center(grid: Grid, i, j) -> tuple[np.ndarray, np.ndarray]:
    return grid.x0 + (np.asarray(i) + 0.5) * grid.cell, grid.y0 + (np.asarray(j) + 0.5) * grid.cell
