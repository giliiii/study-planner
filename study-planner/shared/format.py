"""Compact, one-line-per-item text for tool results (token optimization).

Example task line:  T3|calculus|HW2: Derivatives|due 2027-01-11|3h|open
"""
from shared.config import TOOL_RESULT_MAX_CHARS


def _hours(value: float) -> str:
    return f"{value:g}h"


def task_line(task: dict) -> str:
    return "|".join([
        task["id"], task["course"], task["title"],
        f"due {task['due']}", _hours(task["hours"]), task["status"],
    ])


def session_line(session: dict) -> str:
    return "|".join([
        session["id"], session["day"], f"{session['start']}-{session['end']}",
        session["task_id"], session["course"],
    ])


def memory_line(key: str, item: dict) -> str:
    line = f"{key}[{item['kind']}]={item['value']}"
    if item.get("superseded"):
        line += f" (was: {item['superseded'][-1]['value']})"
    return line


def lines(items: list[str], total: int, empty: str = "none") -> str:
    """Join lines; if the list was cut, say how many were left out."""
    if not items:
        return empty
    text = "\n".join(items)
    if total > len(items):
        text += f"\n...+{total - len(items)} more"
    return text


def truncate(text: str, max_chars: int = TOOL_RESULT_MAX_CHARS) -> str:
    """Last-resort cap so no tool result can flood the context."""
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 20] + f"\n...[cut {len(text) - max_chars + 20} chars]"
