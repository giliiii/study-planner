import pytest

from shared.domain import ToolError
from shared.store import MEMORY


def test_memory_survives_a_new_planner_instance(planner, new_planner):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    fresh = new_planner()   # like session 2: new object, state only from disk
    assert fresh.recall_memory("study hours") == "study_hours[preference]=08:00-12:00"


def test_contradiction_replaces_value_and_keeps_history(planner, store):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    out = planner.save_memory("study_hours", "08:00-12:00, 18:00-22:00", "preference")
    assert out.startswith("updated study_hours")
    item = store.read(MEMORY)["study_hours"]
    assert item["value"] == "08:00-12:00, 18:00-22:00"
    assert [old["value"] for old in item["superseded"]] == ["08:00-12:00"]
    assert "(was: 08:00-12:00)" in planner.recall_memory("study hours")


def test_saving_the_same_value_changes_nothing(planner, store):
    planner.save_memory("dropped_courses", "physics", "decision")
    before = store.read(MEMORY)
    assert planner.save_memory("dropped_courses", "physics", "decision").startswith("unchanged")
    assert store.read(MEMORY) == before


@pytest.mark.parametrize("key, value, kind, message", [
    ("study_hours", "mornings", "preference", "study_hours"),
    ("Bad Key", "x", "fact", "key"),
    ("note", "", "fact", "value"),
    ("note", "x", "wish", "kind"),
])
def test_bad_memory_input(planner, store, key, value, kind, message):
    with pytest.raises(ToolError, match=message):
        planner.save_memory(key, value, kind)
    assert store.read(MEMORY) == {}


def test_recall_returns_only_relevant_items(planner):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    planner.save_memory("dropped_courses", "physics", "decision")
    planner.save_memory("exam_date", "calculus final 2027-02-22", "fact")
    assert planner.recall_memory("dropped physics") == "dropped_courses[decision]=physics"


def test_recall_without_match_falls_back_to_all(planner):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    out = planner.recall_memory("שעות לימוד")   # Hebrew query, English keys
    assert out.startswith("no direct match")
    assert "study_hours" in out


def test_recall_on_empty_memory(planner):
    assert planner.recall_memory("anything") == "memory is empty"
