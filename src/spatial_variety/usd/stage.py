"""Open stages and map them into the normalised frame (metres, Z up)."""

from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from spatial_variety.core.models import Normalize


def open_stage(path: str | Path) -> Usd.Stage:
    stage = Usd.Stage.Open(str(path), Usd.Stage.LoadAll)
    if stage is None:
        raise ValueError(f"cannot open {path}")
    return stage


def normalize_info(stage: Usd.Stage) -> Normalize:
    return Normalize(
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
    )


def normalize_matrix(info: Normalize) -> np.ndarray:
    """4x4 row-vector matrix (p' = p @ M) taking authored coordinates to metres with Z up."""
    m = np.eye(4) * info.meters_per_unit
    m[3, 3] = 1.0
    if info.up_axis == "Y":
        # Rotate +90 degrees about X: authored +Y becomes +Z, authored +Z becomes -Y.
        rot = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
        m = m @ rot
    elif info.up_axis != "Z":
        raise ValueError(f"unsupported up axis {info.up_axis}")
    return m
