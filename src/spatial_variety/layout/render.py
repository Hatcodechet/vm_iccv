"""Top-down picture of a layout for a person (and later the agent's reviewer) to check."""

import numpy as np

from spatial_variety.layout.grid import DIR_VEC
from spatial_variety.layout.state import LayoutState
from spatial_variety.scene.summary import PALETTE

MOUNT_COLOUR = {"floor": (90, 60, 30), "wall": (30, 110, 60), "on_surface": (200, 120, 0), "ceiling": (120, 0, 120)}


def layout_map(state: LayoutState, scale: int = 3) -> np.ndarray:
    """North-up RGB: zones tinted, kept-clear floor striped white, walls dark, doors red, objects as boxes
    with their front edge in white."""
    m = state.masks
    img = np.full(m.labels.shape + (3,), 255, dtype=np.uint8)
    img[m.labels > 0] = (235, 235, 235)
    for k, cells in enumerate(state.zone_cells.values()):
        img[cells] = PALETTE[k % len(PALETTE)]
    # Floor kept clear (door approaches, main path): white diagonal stripes.
    ii, jj = np.indices(m.labels.shape)
    img[state.keep_clear & ((ii + jj) % 4 == 0)] = (255, 255, 255)
    img[m.blocked & ~m.door & ~m.window] = (40, 40, 40)
    img[m.window] = (40, 90, 230)
    img[m.door] = (220, 40, 40)
    order = sorted(state.placements.values(), key=lambda p: (p.parent is not None, p.mount == "wall"))
    for p in order:
        cells = state.rect_cells(p.rect_min, p.rect_max)
        img[cells] = MOUNT_COLOUR.get(p.mount if p.parent is None else "on_surface", (0, 0, 0))
        if p.front:
            dx, dy = DIR_VEC[p.front]
            xs, ys = cells
            if dx:
                xs = slice(xs.stop - 1, xs.stop) if dx > 0 else slice(xs.start, xs.start + 1)
            else:
                ys = slice(ys.stop - 1, ys.stop) if dy > 0 else slice(ys.start, ys.start + 1)
            img[xs, ys] = (255, 255, 255)
    img = np.transpose(img, (1, 0, 2))[::-1]
    return np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
