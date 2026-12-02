"""Write the synthetic flat, already read, that the layout and export tests load (tests/fixtures/flat/).

Rerun after changing the scene reader or the scene format:
    env -u PYTHONPATH uv run python -m tests.make_fixtures
"""

import tempfile
from pathlib import Path

from spatial_variety.core.config import PROJECT_ROOT
from spatial_variety.scene.reader import SceneSettings, read_scene
from tests.test_scene import flat

OUT = PROJECT_ROOT / "tests" / "fixtures" / "flat"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        summary, masks = read_scene(flat(Path(tmp)), "flat", "flat.usda", SceneSettings())
    (OUT / "scene.json").write_text(summary.model_dump_json(indent=1))
    masks.save(OUT / "masks.npz")
    print(f"{len(summary.spaces)} spaces, {len(summary.openings)} openings -> {OUT}")


if __name__ == "__main__":
    main()
