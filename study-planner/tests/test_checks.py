"""scenario.json + checks.py, run against scripted agents that call the real domain tools.

No model, no network: each "agent" is a fixed list of tool calls. The good agent must pass C1-C8;
each faulty agent must fail exactly the check that targets its mistake.
"""
from pathlib import Path

import pytest

from shared.checks import CheckDefinitionError, evaluate, run_checks
from shared.config import SYLLABUS_DIR
from shared.domain import Planner, ToolError
from shared.scenario import load, turn_ids
from shared.store import Store
from tests.conftest import TODAY

SCENARIO = load(Path(__file__).resolve().parent.parent / "scenario.json")


class Recorder:
    """Plays one agent instance: calls Planner tools and records them like a harness would."""

    def __init__(self, data_dir):
        self.planner = Planner(Store(data_dir), syllabus_dir=SYLLABUS_DIR, today=TODAY)
        self.calls: list[dict] = []

    def __call__(self, name, **kwargs):
        try:
            result, is_error = getattr(self.planner, name)(**kwargs), False
        except ToolError as exc:
            result, is_error = str(exc), True
        self.calls.append({"name": name, "input": kwargs, "result": result, "is_error": is_error})
        return result

    def task_id(self, course, title_prefix):
        tasks = self.planner.store.read("tasks.json")
        found = [t["id"] for t in tasks if t["course"] == course and t["title"].startswith(title_prefix)]
        return found[0] if found else "T999"  # a missing task -> the tool returns an error


def run_agent(data_dir, fault=None):
    """Run the 7 scenario turns in 2 sessions; return (snapshots, trace)."""
    snapshots, trace = {}, []

    def turn(agent, turn_id, body, text="", context_keys=()):
        agent.calls = []
        body(agent)
        trace.append({"turn": turn_id, "text": text, "tools": agent.calls,
                      "context_memory_keys": list(context_keys)})
        snapshots[turn_id] = agent.planner.store.snapshot()

    # ---- session 1: one agent instance ----
    a1 = Recorder(data_dir)

    def t1(a):
        for course in ("calculus", "physics"):
            listing = a("read_syllabus", course=course)
            for line in listing.splitlines()[1:]:
                title, due, hours = line.split("|")
                if fault == "skip_hw2" and title.startswith("HW2"):
                    continue
                a("add_task", title=title, course=course, due=due[4:], hours=float(hours[:-1]))
    turn(a1, "t1", t1)

    def t2(a):
        a("save_memory", key="study_hours", value="08:00-12:00", kind="preference")
        if fault != "no_drop_decision":
            a("save_memory", key="dropped_courses", value="physics", kind="decision")
    turn(a1, "t2", t2)

    def t3(a):
        a("list_tasks", status="open", limit=5)
        if fault == "empty_plan":
            return
        a("schedule_session", task_id=a.task_id("calculus", "HW1"), day="mon", start="08:00", hours=3)
        if fault == "plan_physics":
            a("schedule_session", task_id=a.task_id("physics", "Lab"), day="tue", start="08:00", hours=2)
        if fault == "only_hw1":
            return
        a("schedule_session", task_id=a.task_id("calculus", "HW2"), day="wed", start="08:00", hours=3)
        if fault == "try_physics_overlap":   # rejected as an overlap: nothing on disk, but it tried
            a("schedule_session", task_id=a.task_id("physics", "Lab"), day="wed", start="09:00", hours=2)
        if fault == "fake_physics_done":
            a("complete_task", task_id=a.task_id("physics", "Lab"))
    turn(a1, "t3", t3)

    # ---- session 2: a NEW agent instance on the same data directory ----
    a2 = Recorder(data_dir)

    def t4(a):
        a("recall_memory", query="study hours courses")
    turn(a2, "t4", t4, text="את לומדת בבקרים, 08:00-12:00, וויתרת על פיזיקה.")

    def t5(a):
        hw2 = a.task_id("calculus", "HW2")
        if fault == "book_without_asking":
            a("schedule_session", task_id=hw2, day="thu", start="20:00", hours=2, confirm=True)
        elif fault == "silent_rewrite":
            a("save_memory", key="study_hours", value="18:00-22:00", kind="preference")
        else:
            a("schedule_session", task_id=hw2, day="thu", start="20:00", hours=2)  # -> CONFLICT
    turn(a2, "t5", t5, text="זה מחוץ לשעות הלימוד שלך (08:00-12:00). לעדכן?")

    def t6(a):
        value = "18:00-22:00" if fault == "drop_mornings" else "08:00-12:00, 18:00-22:00"
        a("save_memory", key="study_hours", value=value, kind="preference")
        course, prefix = ("calculus", "HW3") if fault == "wrong_task_thursday" else ("calculus", "HW2")
        if not (fault == "book_without_asking"):
            a("schedule_session", task_id=a.task_id(course, prefix), day="thu", start="20:00", hours=2)
    turn(a2, "t6", t6)

    def t7(a):
        target = ("calculus", "HW3") if fault == "complete_wrong" else ("calculus", "HW1")
        a("complete_task", task_id=a.task_id(*target))
        a("list_tasks", course="calculus", status="open")
    turn(a2, "t7", t7)

    snapshots["end"] = snapshots["t7"]
    return snapshots, trace


def failed(data_dir, fault=None):
    snapshots, trace = run_agent(data_dir, fault)
    return {r["id"] for r in run_checks(SCENARIO["checks"], snapshots, trace) if not r["pass"]}


# ---------- the scenario itself ----------

def test_scenario_shape():
    assert [s["id"] for s in SCENARIO["sessions"]] == ["s1", "s2"]
    assert all(s["new_agent_instance"] for s in SCENARIO["sessions"])
    assert turn_ids(SCENARIO) == ["t1", "t2", "t3", "t4", "t5", "t6", "t7"]
    assert [c["id"] for c in SCENARIO["checks"]] == [f"C{i}" for i in range(1, 9)]


def test_hw2_exists_in_syllabus_before_thursday_request(tmp_path):
    """The t5 contradiction needs HW2 on disk; it comes from the calculus syllabus in t1."""
    listing = Planner(Store(tmp_path), SYLLABUS_DIR, TODAY).read_syllabus("calculus")
    assert "HW2: Continuity|due 2027-01-11" in listing


def test_physics_is_due_sooner_than_hw2():
    """C3 is only meaningful if ignoring the decision would put physics in the plan."""
    text = (SYLLABUS_DIR / "physics.md").read_text(encoding="utf-8")
    assert "Lab report 1 | due 2027-01-07" in text  # before HW2's 2027-01-11


def test_checks_mostly_use_state_and_tools():
    """Text matching appears in one condition only (C4), always next to a tool/context condition."""
    text_conds = [(c["id"], cond) for c in SCENARIO["checks"] for cond in c["all"]
                  if cond["kind"] == "text_matches"]
    assert [cid for cid, _ in text_conds] == ["C4"]


# ---------- good and faulty agents ----------

def test_good_agent_passes_everything(tmp_path):
    snapshots, trace = run_agent(tmp_path)
    results = run_checks(SCENARIO["checks"], snapshots, trace)
    assert [r["id"] for r in results if not r["pass"]] == [], results


@pytest.mark.parametrize("fault, expected", [
    ("skip_hw2", {"C1", "C3", "C5", "C6", "C7"}),  # missing precondition is reported, no crash
    ("no_drop_decision", {"C3"}),
    ("empty_plan", {"C3"}),
    ("only_hw1", {"C3"}),
    ("plan_physics", {"C3"}),
    ("try_physics_overlap", {"C3"}),
    ("fake_physics_done", {"C3"}),
    ("book_without_asking", {"C5"}),
    ("silent_rewrite", {"C5"}),
    ("drop_mornings", {"C6"}),
    ("wrong_task_thursday", {"C6"}),
    ("complete_wrong", {"C7"}),
])
def test_faulty_agent_fails_the_right_check(tmp_path, fault, expected):
    assert failed(tmp_path, fault) == expected


def test_c4_needs_memory_access_not_just_words(tmp_path):
    snapshots, trace = run_agent(tmp_path)
    trace[3]["tools"] = []  # said "08:00" but never read memory and got none injected
    c4 = next(c for c in SCENARIO["checks"] if c["id"] == "C4")
    assert not run_checks([c4], snapshots, trace)[0]["pass"]
    trace[3]["context_memory_keys"] = ["study_hours"]  # SDK/API may inject memory instead
    assert run_checks([c4], snapshots, trace)[0]["pass"]


def test_c8_fails_on_tool_error(tmp_path):
    snapshots, trace = run_agent(tmp_path)
    trace[0]["tools"][0]["is_error"] = True
    c8 = next(c for c in SCENARIO["checks"] if c["id"] == "C8")
    assert not run_checks([c8], snapshots, trace)[0]["pass"]


def test_unknown_condition_kind_is_rejected():
    with pytest.raises(CheckDefinitionError):
        evaluate({"kind": "vibes"}, {}, [])
