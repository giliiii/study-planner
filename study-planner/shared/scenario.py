"""Load scenario.json and reject one that does not meet the assignment rules."""
import json
from datetime import date
from pathlib import Path

REQUIRED_TAGS = {"tools", "external", "memory_save", "memory_recall", "contradiction"}


class ScenarioError(ValueError):
    pass


def turn_ids(scenario: dict) -> list[str]:
    return [turn["id"] for session in scenario["sessions"] for turn in session["turns"]]


def _condition_turns(cond: dict) -> list[str]:
    found = [cond[k] for k in ("at", "turn") if k in cond]
    for nested in cond.get("conditions", []):
        found += _condition_turns(nested)
    return found


def validate(scenario: dict) -> dict:
    sessions = scenario.get("sessions", [])
    if len(sessions) != 2:
        raise ScenarioError(f"need exactly 2 sessions, got {len(sessions)}")
    if not all(s.get("new_agent_instance") is True for s in sessions):
        raise ScenarioError("every session must run on a new agent instance")

    ids = turn_ids(scenario)
    if not 6 <= len(ids) <= 8:
        raise ScenarioError(f"need 6-8 turns, got {len(ids)}")
    if len(set(ids)) != len(ids) or "end" in ids:
        raise ScenarioError("turn ids must be unique and not 'end'")
    if not all(turn.get("prompt") for s in sessions for turn in s["turns"]):
        raise ScenarioError("every turn needs a prompt")

    tags = {tag for s in sessions for turn in s["turns"] for tag in turn.get("tags", [])}
    if missing := REQUIRED_TAGS - tags:
        raise ScenarioError(f"missing required turn tags: {sorted(missing)}")
    session2_tags = {tag for turn in sessions[1]["turns"] for tag in turn.get("tags", [])}
    if "memory_recall" not in session2_tags:
        raise ScenarioError("memory_recall must happen in session 2")

    checks = scenario.get("checks", [])
    if len(checks) < 5:
        raise ScenarioError(f"need at least 5 checks, got {len(checks)}")

    known = set(ids) | {"end"}
    resume = scenario.get("resume_check")
    if resume:
        known.add(resume["turn_id"])
    for check in checks + (resume["checks"] if resume else []):
        for cond in check["all"]:
            for ref in _condition_turns(cond):
                if ref not in known:
                    raise ScenarioError(f"{check['id']} refers to unknown turn '{ref}'")

    date.fromisoformat(scenario["today"])
    return scenario


def load(path: str | Path) -> dict:
    return validate(json.loads(Path(path).read_text(encoding="utf-8")))
