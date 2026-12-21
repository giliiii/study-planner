"""Study Planner domain logic: the 7 tools both versions expose.

Every public tool method takes plain arguments, changes state through Store,
and returns compact text for the model. Bad input raises ToolError; the harness
turns that into a tool_result with is_error=True.
"""
import re
from datetime import date, datetime
from pathlib import Path

from shared import format as fmt
from shared.config import (
    LIST_DEFAULT_LIMIT, RECALL_DEFAULT_LIMIT, STUDY_HOURS_KEY, SYLLABUS_DIR,
)
from shared.store import MEMORY, SCHEDULE, TASKS, Store

DAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
MEMORY_KINDS = ("preference", "decision", "fact")
TASK_STATUSES = ("open", "done", "all")

_SLUG = re.compile(r"^[a-z0-9_-]{1,40}$")
_TIME_RANGE = re.compile(r"(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})")
_SYLLABUS_ITEM = re.compile(
    r"^-\s*(?P<title>.+?)\s*\|\s*due\s+(?P<due>\d{4}-\d{2}-\d{2})\s*\|\s*(?P<hours>\d+(?:\.\d+)?)h\s*$"
)


class ToolError(Exception):
    """Invalid tool input. The message goes back to the model, so keep it short and actionable."""


# ---------- small helpers ----------

def _minutes(hhmm: str) -> int:
    if not isinstance(hhmm, str):
        raise ToolError(f"bad time '{hhmm}', use HH:MM")
    try:
        h, m = hhmm.split(":")
        h, m = int(h), int(m)
    except ValueError:
        raise ToolError(f"bad time '{hhmm}', use HH:MM")
    if not (0 <= h <= 24 and 0 <= m < 60) or h * 60 + m > 24 * 60:
        raise ToolError(f"bad time '{hhmm}', use HH:MM")
    return h * 60 + m


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _check_date(value: str) -> str:
    try:
        date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ToolError(f"bad date '{value}', use YYYY-MM-DD")
    return value


def _check_hours(value, max_hours: float) -> float:
    try:
        hours = float(value)
    except (TypeError, ValueError):
        raise ToolError(f"bad hours '{value}'")
    if not 0 < hours <= max_hours:
        raise ToolError(f"hours must be > 0 and <= {max_hours:g}")
    return hours


def _check_limit(value, max_value: int) -> int:
    try:
        return max(1, min(int(value), max_value))
    except (TypeError, ValueError):
        raise ToolError(f"bad limit '{value}'")


def _check_slug(value: str, what: str) -> str:
    if not isinstance(value, str) or not _SLUG.match(value):
        raise ToolError(f"bad {what} '{value}', use lowercase letters, digits, _ or -")
    return value


def parse_time_ranges(text: str) -> list[tuple[int, int]]:
    """'08:00-12:00, 18:00-22:00' -> [(480, 720), (1080, 1320)]."""
    return [(_minutes(a), _minutes(b)) for a, b in _TIME_RANGE.findall(text or "")]


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 1}


def rank_memories(memory: dict, query: str, limit: int) -> list[tuple[str, dict]]:
    """Memories ordered by word overlap with the query. Shared by recall_memory and the context builder."""
    query_words = _words(query.replace("_", " "))
    scored = []
    for key, item in memory.items():
        item_words = _words(f"{key.replace('_', ' ')} {item['value']} {item['kind']}")
        scored.append((len(query_words & item_words), key, item))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [(key, item) for score, key, item in scored if score > 0][:limit]


# ---------- the planner ----------

class Planner:
    def __init__(self, store: Store, syllabus_dir: str | Path = SYLLABUS_DIR, today: date | None = None):
        self.store = store
        self.syllabus_dir = Path(syllabus_dir)
        self.today = today or date.today()

    # --- external tool: reads a file from disk ---
    def read_syllabus(self, course: str) -> str:
        _check_slug(course, "course")
        path = self.syllabus_dir / f"{course}.md"
        if not path.is_file():
            available = sorted(p.stem for p in self.syllabus_dir.glob("*.md"))
            raise ToolError(f"no syllabus for '{course}'. available: {', '.join(available) or 'none'}")
        raw = path.read_text(encoding="utf-8")
        items = []
        for line in raw.splitlines():
            match = _SYLLABUS_ITEM.match(line.strip())
            if match:
                items.append(f"{match['title']}|due {match['due']}|{float(match['hours']):g}h")
        header = f"{course}: {len(items)} items (file {len(raw)} chars)"
        return header + ("\n" + "\n".join(items) if items else "\nno dated items found")

    # --- tasks ---
    def add_task(self, title: str, course: str, due: str, hours: float) -> str:
        title = (title or "").strip()
        if not title or len(title) > 80:
            raise ToolError("title must be 1-80 chars")
        _check_slug(course, "course")
        _check_date(due)
        hours = _check_hours(hours, 50)

        tasks = self.store.read(TASKS)
        for task in tasks:
            if task["title"].lower() == title.lower() and task["course"] == course:
                return "exists " + fmt.task_line(task)
        next_id = max((int(t["id"][1:]) for t in tasks), default=0) + 1
        task = {"id": f"T{next_id}", "title": title, "course": course,
                "due": due, "hours": hours, "status": "open"}
        tasks.append(task)
        self.store.write(TASKS, tasks)
        return "added " + fmt.task_line(task)

    def list_tasks(self, course: str | None = None, status: str = "open",
                   due_before: str | None = None, limit: int = LIST_DEFAULT_LIMIT) -> str:
        if status not in TASK_STATUSES:
            raise ToolError(f"status must be one of {', '.join(TASK_STATUSES)}")
        if due_before:
            _check_date(due_before)
        limit = _check_limit(limit, 50)

        tasks = self.store.read(TASKS)
        matches = [
            t for t in tasks
            if (course is None or t["course"] == course)
            and (status == "all" or t["status"] == status)
            and (due_before is None or t["due"] < due_before)
        ]
        matches.sort(key=lambda t: (t["due"], t["id"]))
        shown = [fmt.task_line(t) for t in matches[:limit]]
        return fmt.lines(shown, total=len(matches), empty="no matching tasks")

    def complete_task(self, task_id: str) -> str:
        tasks = self.store.read(TASKS)
        for task in tasks:
            if task["id"] == task_id:
                if task["status"] == "done":
                    return "already done " + fmt.task_line(task)
                task["status"] = "done"
                self.store.write(TASKS, tasks)
                return "done " + fmt.task_line(task)
        raise ToolError(f"no task '{task_id}'. use list_tasks to see ids")

    def task_summary(self) -> str:
        """One short line for the per-turn context instead of the full task list."""
        tasks = self.store.read(TASKS)
        open_tasks = [t for t in tasks if t["status"] == "open"]
        week_end = date.fromordinal(self.today.toordinal() + 7).isoformat()
        due_soon = sum(1 for t in open_tasks if t["due"] < week_end)
        sessions = len(self.store.read(SCHEDULE))
        return f"{len(open_tasks)} open tasks, {due_soon} due within 7 days, {sessions} scheduled sessions"

    # --- schedule ---
    def schedule_session(self, task_id: str, day: str, start: str, hours: float,
                         confirm: bool = False) -> str:
        day = (day or "").lower()[:3]
        if day not in DAYS:
            raise ToolError(f"day must be one of {', '.join(DAYS)}")
        hours = _check_hours(hours, 12)
        begin = _minutes(start)
        end = begin + round(hours * 60)
        if end > 24 * 60:
            raise ToolError("session must end by 24:00")

        task = next((t for t in self.store.read(TASKS) if t["id"] == task_id), None)
        if task is None:
            raise ToolError(f"no task '{task_id}'. use list_tasks to see ids")

        # Conflict with a saved preference: report it, change nothing, unless confirmed.
        study_hours = self.store.read(MEMORY).get(STUDY_HOURS_KEY)
        if study_hours and not confirm:
            ranges = parse_time_ranges(study_hours["value"])
            if ranges and not any(a <= begin and end <= b for a, b in ranges):
                return (f"CONFLICT: {_hhmm(begin)}-{_hhmm(end)} is outside saved "
                        f"{STUDY_HOURS_KEY}={study_hours['value']}. Nothing scheduled. "
                        "Ask the user; if they agree, update study_hours with save_memory "
                        "or retry with confirm=true.")

        schedule = self.store.read(SCHEDULE)
        for other in schedule:
            if other["day"] == day and begin < _minutes(other["end"]) and _minutes(other["start"]) < end:
                raise ToolError(f"overlaps {fmt.session_line(other)}")

        next_id = max((int(s["id"][1:]) for s in schedule), default=0) + 1
        session = {"id": f"S{next_id}", "task_id": task_id, "course": task["course"],
                   "day": day, "start": _hhmm(begin), "end": _hhmm(end)}
        schedule.append(session)
        self.store.write(SCHEDULE, schedule)
        return "scheduled " + fmt.session_line(session)

    # --- memory ---
    def save_memory(self, key: str, value: str, kind: str) -> str:
        key = _check_slug((key or "").lower(), "key")
        value = (value or "").strip()
        if not value or len(value) > 200:
            raise ToolError("value must be 1-200 chars")
        if kind not in MEMORY_KINDS:
            raise ToolError(f"kind must be one of {', '.join(MEMORY_KINDS)}")
        if key == STUDY_HOURS_KEY and not parse_time_ranges(value):
            raise ToolError("study_hours value must look like 08:00-12:00 (comma-separate several ranges)")

        memory = self.store.read(MEMORY)
        now = datetime.now().isoformat(timespec="seconds")
        old = memory.get(key)
        if old and old["value"] == value and old["kind"] == kind:
            return "unchanged " + fmt.memory_line(key, old)
        item = {"value": value, "kind": kind, "updated_at": now,
                "superseded": old["superseded"] if old else []}
        if old:
            item["superseded"].append({"value": old["value"], "until": now})
        memory[key] = item
        self.store.write(MEMORY, memory)
        return ("updated " if old else "saved ") + fmt.memory_line(key, item)

    def recall_memory(self, query: str = "", limit: int = RECALL_DEFAULT_LIMIT) -> str:
        memory = self.store.read(MEMORY)
        if not memory:
            return "memory is empty"
        limit = _check_limit(limit, 20)
        ranked = rank_memories(memory, query, limit)
        if ranked:
            return fmt.lines([fmt.memory_line(k, v) for k, v in ranked], total=len(ranked))
        # No word overlap (e.g. a query in another language): fall back to everything, still capped.
        keys = sorted(memory)
        shown = [fmt.memory_line(k, memory[k]) for k in keys[:limit]]
        return "no direct match; all memories:\n" + fmt.lines(shown, total=len(keys))
