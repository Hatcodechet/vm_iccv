"""Load the YAML config. Relative paths resolve against the project root."""

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "spatial_variety.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the config from `path`, the SV_CONFIG environment variable, or configs/spatial_variety.yaml."""
    path = Path(path or os.environ.get("SV_CONFIG") or DEFAULT_CONFIG)
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    path = Path(os.path.expanduser(str(path)))
    return path if path.is_absolute() else PROJECT_ROOT / path


def assets_dir(config: dict[str, Any]) -> Path:
    """The downloaded sv_assets folder: SV_ASSETS, else `assets_dir` in the config, else ./sv_assets."""
    return resolve(os.environ.get("SV_ASSETS") or config.get("assets_dir") or "sv_assets")


def output_dir(config: dict[str, Any]) -> Path:
    """Where each run writes its folder."""
    return resolve(config.get("output_dir", "output"))
