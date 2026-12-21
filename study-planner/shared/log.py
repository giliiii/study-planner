"""Runtime log: every line names the file that did the work, e.g. "[loop.py] call #2"."""
import os
from pathlib import Path


def log(source_file: str, message: str) -> None:
    """Print a message tagged with the file name. Pass __file__ as source_file."""
    if os.environ.get("PLANNER_QUIET") == "1":
        return
    print(f"[{Path(source_file).name}] {message}", flush=True)
