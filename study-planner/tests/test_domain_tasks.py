import pytest

from shared.domain import ToolError
from shared.store import TASKS


def test_add_task_is_persisted(planner, store):
    out = planner.add_task("HW1: Limits", "calculus", "2027-01-04", 3)
    assert out == "added T1|calculus|HW1: Limits|due 2027-01-04|3h|open"
    assert store.read(TASKS) == [{
        "id": "T1", "title": "HW1: Limits", "course": "calculus",
        "due": "2027-01-04", "hours": 3.0, "status": "open",
    }]


def test_adding_same_task_twice_does_not_duplicate(planner, store):
    planner.add_task("HW1", "calculus", "2027-01-04", 3)
    out = planner.add_task("hw1", "calculus", "2027-01-04", 3)
    assert out.startswith("exists T1")
    assert len(store.read(TASKS)) == 1


def test_ids_keep_counting(planner, store):
    planner.add_task("A", "calculus", "2027-01-04", 1)
    planner.add_task("B", "calculus", "2027-01-05", 1)
    assert [t["id"] for t in store.read(TASKS)] == ["T1", "T2"]


@pytest.mark.parametrize("args, message", [
    (("", "calculus", "2027-01-04", 3), "title"),
    (("HW", "Calculus!", "2027-01-04", 3), "course"),
    (("HW", "calculus", "04/01/2027", 3), "date"),
    (("HW", "calculus", "2027-01-04", 0), "hours"),
    (("HW", "calculus", "2027-01-04", "lots"), "hours"),
])
def test_bad_input_raises_and_saves_nothing(planner, store, args, message):
    with pytest.raises(ToolError, match=message):
        planner.add_task(*args)
    assert store.read(TASKS) == []


def test_list_filters_and_sorts(planner):
    planner.add_task("Late", "calculus", "2027-02-01", 1)
    planner.add_task("Early", "calculus", "2027-01-04", 1)
    planner.add_task("Lab", "physics", "2027-01-07", 1)
    assert planner.list_tasks(course="calculus").splitlines() == [
        "T2|calculus|Early|due 2027-01-04|1h|open",
        "T1|calculus|Late|due 2027-02-01|1h|open",
    ]
    assert planner.list_tasks(due_before="2027-01-05") == "T2|calculus|Early|due 2027-01-04|1h|open"
    assert planner.list_tasks(course="history") == "no matching tasks"


def test_list_is_capped_with_a_count_of_the_rest(planner):
    for i in range(15):
        planner.add_task(f"Task {i:02d}", "calculus", f"2027-01-{i + 1:02d}", 1)
    lines = planner.list_tasks(limit=10).splitlines()
    assert len(lines) == 11
    assert lines[-1] == "...+5 more"


def test_complete_task_is_persisted(planner, store):
    planner.add_task("HW1", "calculus", "2027-01-04", 3)
    assert planner.complete_task("T1").startswith("done T1")
    assert store.read(TASKS)[0]["status"] == "done"
    assert planner.list_tasks() == "no matching tasks"
    assert planner.list_tasks(status="done").startswith("T1")
    assert planner.complete_task("T1").startswith("already done")


def test_complete_unknown_task(planner):
    with pytest.raises(ToolError, match="no task 'T9'"):
        planner.complete_task("T9")


def test_task_summary_is_one_short_line(planner):
    planner.add_task("Soon", "calculus", "2027-01-04", 1)   # within 7 days of 2026-12-30
    planner.add_task("Later", "calculus", "2027-02-01", 1)
    assert planner.task_summary() == "2 open tasks, 1 due within 7 days, 0 scheduled sessions"
