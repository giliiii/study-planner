"""Runs scenario.json against one agent version and writes results/<version>.json.

Both versions plug in the same way: a factory make_agent(session_id, resume=False) that returns
a NEW agent instance. The agent's run_turn(prompt) returns one turn record:
  {"text", "tools": [{"name", "input", "result", "is_error"}], "context_memory_keys",
   "model_calls", "tokens": {"input", "cache_read", "cache_write", "output"}, "cost_usd", "stop_reason"}
The runner adds timing and state snapshots, then runs the checks. Same scenario, same checks,
same output format for API and SDK.
"""
import json
import platform
import time
from importlib import metadata
from pathlib import Path
from typing import Callable

from shared.checks import run_checks
from shared.config import EFFORT, MODEL
from shared.log import log
from shared.store import Store

TOKEN_FIELDS = ("input", "cache_read", "cache_write", "output")


def _versions() -> dict:
    found = {"python": platform.python_version()}
    for package in ("anthropic", "claude-agent-sdk"):
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def _run_turn(agent, session_id: str, turn_id: str, prompt: str) -> dict:
    log(__file__, f"--- {session_id}/{turn_id}: {prompt[:60]}")
    started = time.perf_counter()
    record = agent.run_turn(prompt)
    record = {"session": session_id, "turn": turn_id, "prompt": prompt, **record,
              "duration_s": round(time.perf_counter() - started, 2)}
    log(__file__, f"{turn_id} done: {record['model_calls']} calls, "
                  f"tools={[t['name'] for t in record['tools']]}, ${record['cost_usd']:.4f}")
    return record


def totals(turns: list[dict]) -> dict:
    tokens = {f: sum(t["tokens"][f] for t in turns) for f in TOKEN_FIELDS}
    all_input = tokens["input"] + tokens["cache_read"] + tokens["cache_write"]
    return {
        "tokens": tokens,
        "cache_pct": round(100 * tokens["cache_read"] / all_input, 1) if all_input else 0.0,
        "model_calls": sum(t["model_calls"] for t in turns),
        "tool_calls": sum(len(t["tools"]) for t in turns),
        "cost_usd": round(sum(t["cost_usd"] for t in turns), 6),
        "duration_s": round(sum(t["duration_s"] for t in turns), 2),
    }


def run_scenario(scenario: dict, version: str, make_agent: Callable, store: Store,
                 out_path: str | Path, loc: dict) -> dict:
    """Clean state, every session on a new agent instance, snapshots after each turn, checks, results file."""
    store.reset()
    snapshots: dict = {}
    turns: list[dict] = []

    for session in scenario["sessions"]:
        log(__file__, f"=== session {session['id']}: new agent instance")
        agent = make_agent(session["id"])
        for turn in session["turns"]:
            turns.append(_run_turn(agent, session["id"], turn["id"], turn["prompt"]))
            snapshots[turn["id"]] = store.snapshot()
        agent.close()
        del agent  # nothing in process memory carries over to the next session
    snapshots["end"] = store.snapshot()

    checks = run_checks(scenario["checks"], snapshots, turns)
    passed = sum(c["pass"] for c in checks)
    log(__file__, f"checks: {passed}/{len(checks)} passed")

    resume = None
    if spec := scenario.get("resume_check"):
        log(__file__, f"=== resume check: continue session {spec['after_session']} from disk")
        agent = make_agent(spec["after_session"], resume=True)
        record = _run_turn(agent, spec["after_session"], spec["turn_id"], spec["prompt"])
        agent.close()
        resume_checks = run_checks(spec["checks"], snapshots, [record])
        resume = {"turn": record, "checks": resume_checks,
                  "passed": f"{sum(c['pass'] for c in resume_checks)}/{len(resume_checks)}"}

    results = {
        "version": version, "model": MODEL, "effort": EFFORT, "versions": _versions(),
        "scenario": scenario["name"], "today": scenario["today"],
        "turns": turns, "totals": totals(turns),
        "checks": checks, "checks_passed": f"{passed}/{len(checks)}",
        "resume_check": resume, "loc": loc,
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log(__file__, f"wrote {out.name}")
    return results
