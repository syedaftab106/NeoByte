"""Small helpers shared by the source refresh pipeline."""

import json
import os
from pathlib import Path


def atomic_write_json(path: str | Path, value: object) -> None:
    """Write JSON beside its destination, then atomically replace the old file."""
    destination = Path(path)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, destination)
