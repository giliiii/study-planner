import pytest

from shared.domain import ToolError
from shared.store import SCHEDULE


@pytest.fixture
def with_task(planner):
    planner.add_task("HW1", "calculus", "2027-01-04", 3)
    return planner


def test_schedule_without_preference_is_persisted(with_task, store):
    out = with_task.schedule_session("T1", "thu", "20:00", 2)
    assert out == "scheduled S1|thu|20:00-22:00|T1|calculus"
    assert store.read(SCHEDULE) == [{
        "id": "S1", "task_id": "T1", "course": "calculus",
        "day": "thu", "start": "20:00", "end": "22:00",
    }]


def test_inside_study_hours_is_allowed(with_task, store):
    with_task.save_memory("study_hours", "08:00-12:00", "preference")
    assert with_task.schedule_session("T1", "mon", "09:00", 2).startswith("scheduled")
    assert len(store.read(SCHEDULE)) == 1


def test_conflict_with_saved_preference_books_nothing(with_task, store):
    with_task.save_memory("study_hours", "08:00-12:00", "preference")
    out = with_task.schedule_session("T1", "thu", "20:00", 2)
    assert out.startswith("CONFLICT: 20:00-22:00 is outside saved study_hours=08:00-12:00")
    assert store.read(SCHEDULE) == []


def test_conflict_can_be_overridden_with_confirm(with_task, store):
    with_task.save_memory("study_hours", "08:00-12:00", "preference")
    assert with_task.schedule_session("T1", "thu", "20:00", 2, confirm=True).startswith("scheduled")
    assert store.read(SCHEDULE)[0]["start"] == "20:00"


def test_updated_preference_removes_the_conflict(with_task, store):
    with_task.save_memory("study_hours", "08:00-12:00", "preference")
    with_task.save_memory("study_hours", "08:00-12:00, 18:00-22:00", "preference")
    assert with_task.schedule_session("T1", "thu", "20:00", 2).startswith("scheduled")


def test_overlapping_sessions_are_rejected(with_task, store):
    with_task.schedule_session("T1", "mon", "09:00", 2)
    with pytest.raises(ToolError, match="overlaps S1"):
        with_task.schedule_session("T1", "mon", "10:00", 1)
    assert with_task.schedule_session("T1", "mon", "11:00", 1).startswith("scheduled S2")
    assert len(store.read(SCHEDULE)) == 2


@pytest.mark.parametrize("args, message", [
    (("T9", "mon", "09:00", 1), "no task"),
    (("T1", "someday", "09:00", 1), "day"),
    (("T1", "mon", "9am", 1), "time"),
    (("T1", "mon", "23:00", 2), "24:00"),
])
def test_bad_schedule_input(with_task, store, args, message):
    with pytest.raises(ToolError, match=message):
        with_task.schedule_session(*args)
    assert store.read(SCHEDULE) == []
