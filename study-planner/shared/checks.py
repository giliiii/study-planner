"""Pass/fail checks from scenario.json, evaluated on saved state and on the tool trace.

Inputs (both harnesses produce the same shapes):
  snapshots: {"t1": Store.snapshot(), ..., "end": Store.snapshot()} - state after each turn
  trace:     [{"turn": "t1", "text": "...", "tools": [{"name", "input", "result", "is_error"}],
               "context_memory_keys": [...], ...}, ...]

A check passes only if all of its conditions pass. Condition kinds:
  count              number of rows in tasks/schedule matching `where` (equal) and `match` (regex);
                     schedule rows also carry their task's `title`, joined through task_id
  memory             one memory key: value regex, kind, superseded count / regex
  memory_any         some memory item (key or value) matches a regex, optionally of a kind
  tool_called        how many times a tool ran in a turn, optionally with matching input and,
                     via `task_where`/`task_match`, only calls whose input task_id is such a task
  tool_errors        how many calls of a tool in a turn returned is_error
  context_has_memory the harness put this memory key into the turn's context
  text_matches       regex on the turn's final answer (used sparingly)
  flag               a boolean field the harness set on the turn record
  any_of             at least one nested condition passes
"""
import re
from typing import Any, Callable

from shared.store import MEMORY, SCHEDULE, TASKS

FILES = {"tasks": TASKS, "schedule": SCHEDULE}
OPS: dict[str, Callable[[int, int], bool]] = {
    "==": lambda a, b: a == b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
}


class CheckDefinitionError(ValueError):
    """scenario.json asks for something the checker does not understand."""


def _search(pattern: str, text: Any) -> bool:
    return re.search(pattern, str(text), re.IGNORECASE) is not None


def _turn(trace: list[dict], turn_id: str) -> dict | None:
    return next((t for t in trace if t.get("turn") == turn_id), None)


def _state(snapshots: dict, at: str) -> dict | None:
    return snapshots.get(at)


# ---------- condition kinds: each returns (passed, short explanation) ----------

def _count(cond, snapshots, trace):
    state = _state(snapshots, cond["at"])
    if state is None:
        return False, f"no state after {cond['at']}"
    rows = state[FILES[cond["file"]]]
    if cond["file"] == "schedule":
        titles = {t["id"]: t["title"] for t in state[TASKS]}
        rows = [{**row, "title": titles.get(row.get("task_id"), "")} for row in rows]
    where, match = cond.get("where", {}), cond.get("match", {})
    n = sum(
        1 for row in rows
        if all(row.get(k) == v for k, v in where.items())
        and all(_search(p, row.get(k, "")) for k, p in match.items())
    )
    ok = OPS[cond["op"]](n, cond["value"])
    return ok, f"{cond['file']}@{cond['at']} {where}{match or ''}: {n} {cond['op']} {cond['value']}"


def _memory(cond, snapshots, trace):
    state = _state(snapshots, cond["at"])
    if state is None:
        return False, f"no state after {cond['at']}"
    item = state[MEMORY].get(cond["key"])
    label = f"memory@{cond['at']} {cond['key']}"
    if item is None:
        return False, f"{label}: missing"
    if "value_match" in cond and not _search(cond["value_match"], item["value"]):
        return False, f"{label}: value '{item['value']}' !~ {cond['value_match']}"
    if "kind_is" in cond and item["kind"] != cond["kind_is"]:
        return False, f"{label}: kind {item['kind']} != {cond['kind_is']}"
    old_values = [old["value"] for old in item.get("superseded", [])]
    if "superseded_count" in cond and len(old_values) != cond["superseded_count"]:
        return False, f"{label}: {len(old_values)} old values != {cond['superseded_count']}"
    if "superseded_match" in cond and not any(_search(cond["superseded_match"], v) for v in old_values):
        return False, f"{label}: no old value ~ {cond['superseded_match']} in {old_values}"
    return True, f"{label}='{item['value']}' ok"


def _memory_any(cond, snapshots, trace):
    state = _state(snapshots, cond["at"])
    if state is None:
        return False, f"no state after {cond['at']}"
    for key, item in state[MEMORY].items():
        if "kind_is" in cond and item["kind"] != cond["kind_is"]:
            continue
        if _search(cond["match"], key) or _search(cond["match"], item["value"]):
            return True, f"memory@{cond['at']} {key}[{item['kind']}]='{item['value']}' ok"
    return False, f"memory@{cond['at']}: no {cond.get('kind_is', 'item')} ~ {cond['match']}"


def _task_ok(task: dict | None, cond: dict) -> bool:
    if task is None:
        return False
    return (all(task.get(k) == v for k, v in cond.get("task_where", {}).items())
            and all(_search(p, task.get(k, "")) for k, p in cond.get("task_match", {}).items()))


def _calls(cond, snapshots, trace) -> list[dict]:
    turn = _turn(trace, cond["turn"]) or {}
    wanted = cond.get("input", {})
    calls = [
        call for call in turn.get("tools", [])
        if call["name"] == cond["tool"]
        and all(call.get("input", {}).get(k) == v for k, v in wanted.items())
    ]
    if "task_where" in cond or "task_match" in cond:
        # Task ids are assigned at run time, so resolve them in the state after that turn.
        tasks = {t["id"]: t for t in (_state(snapshots, cond["turn"]) or {}).get(TASKS, [])}
        calls = [c for c in calls if _task_ok(tasks.get(c.get("input", {}).get("task_id")), cond)]
    return calls


def _call_label(cond) -> str:
    extra = {**cond.get("input", {}), **cond.get("task_where", {}), **cond.get("task_match", {})}
    return f"{cond['tool']}{extra or ''}@{cond['turn']}"


def _bounds(n: int, cond: dict) -> bool:
    return cond.get("min", 0) <= n <= cond.get("max", n)


def _tool_called(cond, snapshots, trace):
    n = len(_calls(cond, snapshots, trace))
    return _bounds(n, cond), f"{_call_label(cond)}: {n} calls"


def _tool_errors(cond, snapshots, trace):
    n = sum(1 for call in _calls(cond, snapshots, trace) if call.get("is_error"))
    return _bounds(n, cond), f"{cond['tool']}@{cond['turn']}: {n} errors"


def _context_has_memory(cond, snapshots, trace):
    keys = (_turn(trace, cond["turn"]) or {}).get("context_memory_keys", [])
    return cond["key"] in keys, f"context@{cond['turn']} memory keys {keys}"


def _text_matches(cond, snapshots, trace):
    text = (_turn(trace, cond["turn"]) or {}).get("text", "")
    return _search(cond["pattern"], text), f"text@{cond['turn']} ~ {cond['pattern']}"


def _flag(cond, snapshots, trace):
    value = (_turn(trace, cond["turn"]) or {}).get(cond["field"])
    return value is True, f"{cond['field']}@{cond['turn']} = {value}"


def _any_of(cond, snapshots, trace):
    results = [evaluate(c, snapshots, trace) for c in cond["conditions"]]
    return any(ok for ok, _ in results), " OR ".join(d for _, d in results)


KINDS = {
    "count": _count, "memory": _memory, "memory_any": _memory_any,
    "tool_called": _tool_called, "tool_errors": _tool_errors,
    "context_has_memory": _context_has_memory, "text_matches": _text_matches,
    "flag": _flag, "any_of": _any_of,
}


def evaluate(cond: dict, snapshots: dict, trace: list[dict]) -> tuple[bool, str]:
    kind = cond.get("kind")
    if kind not in KINDS:
        raise CheckDefinitionError(f"unknown condition kind '{kind}'")
    if kind == "count" and (cond.get("file") not in FILES or cond.get("op") not in OPS):
        raise CheckDefinitionError(f"bad count condition {cond}")
    return KINDS[kind](cond, snapshots, trace)


def run_checks(checks: list[dict], snapshots: dict, trace: list[dict]) -> list[dict]:
    """Evaluate every check. detail lists the failing conditions (or all, when it passed)."""
    results = []
    for check in checks:
        outcomes = [evaluate(c, snapshots, trace) for c in check["all"]]
        passed = all(ok for ok, _ in outcomes)
        shown = [d for ok, d in outcomes if passed or not ok]
        results.append({
            "id": check["id"], "basis": check["basis"], "pass": passed,
            "description": check["description"], "detail": "; ".join(shown),
        })
    return results
