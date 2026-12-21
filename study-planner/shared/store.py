"""Persisted state on disk: tasks.json, schedule.json, memory.json in one data directory.

Each version (API / SDK) gets its own data directory, so runs never touch each other.
"""
import json
import os
import shutil
from pathlib import Path
from typing import Any

from shared.log import log

TASKS = "tasks.json"
SCHEDULE = "schedule.json"
MEMORY = "memory.json"

_DEFAULTS: dict[str, Any] = {TASKS: [], SCHEDULE: [], MEMORY: {}}


class Store:
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.data_dir / name

    def read(self, name: str) -> Any:
        """Return the stored value, or a fresh default if the file does not exist yet."""
        path = self.path(name)
        if not path.exists():
            default = _DEFAULTS[name]
            return default.copy()
        return json.loads(path.read_text(encoding="utf-8"))

    def write(self, name: str, data: Any) -> None:
        """Atomic write: a crash mid-write never leaves a half-written file."""
        path = self.path(name)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, path)
        log(__file__, f"wrote {name}")

    def snapshot(self) -> dict[str, Any]:
        """All state at once - used by the checks to inspect state after each turn."""
        return {name: self.read(name) for name in _DEFAULTS}

    def reset(self) -> None:
        """Start from a clean state: delete everything in the data directory."""
        if self.data_dir.exists():
            shutil.rmtree(self.data_dir)
        self.data_dir.mkdir(parents=True)
        log(__file__, f"reset {self.data_dir.name}/")
