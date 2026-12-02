"""Append-only JSON-lines log of every model call and tool result in a run."""

import json
import time
from pathlib import Path


class Trace:
    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.t0 = time.time()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def write(self, kind: str, **data) -> None:
        if not self.path:
            return
        rec = {"t": round(time.time() - self.t0, 2), "kind": kind, **data}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
