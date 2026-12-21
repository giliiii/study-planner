import pytest

from shared.config import SYLLABUS_DIR
from shared.domain import ToolError


def test_reads_only_dated_items(planner):
    out = planner.read_syllabus("calculus")
    lines = out.splitlines()
    assert lines[0].startswith("calculus: 6 items")
    assert "HW1: Limits|due 2027-01-04|3h" in lines
    assert "Final exam|due 2027-02-22|20h" in lines
    assert "office hours" not in out  # prose is dropped


def test_output_is_much_smaller_than_the_file(planner):
    raw = (SYLLABUS_DIR / "calculus.md").read_text(encoding="utf-8")
    assert len(planner.read_syllabus("calculus")) < len(raw) / 2


def test_unknown_course_lists_available(planner):
    with pytest.raises(ToolError, match="available: calculus, physics"):
        planner.read_syllabus("chemistry")


@pytest.mark.parametrize("bad", ["../secrets", "Calculus", "a/b", ""])
def test_rejects_paths_outside_the_syllabus_folder(planner, bad):
    with pytest.raises(ToolError):
        planner.read_syllabus(bad)


def test_reading_changes_no_state(planner, store):
    planner.read_syllabus("calculus")
    assert store.snapshot() == {"tasks.json": [], "schedule.json": [], "memory.json": {}}
