import inspect

from shared import format as fmt
from shared.domain import Planner
from shared.schemas import TOOL_NAMES, TOOL_SCHEMAS


def test_truncate_caps_long_text():
    assert fmt.truncate("short", 100) == "short"
    cut = fmt.truncate("x" * 500, 100)
    assert len(cut) <= 100 and cut.endswith("chars]")


def test_lines_reports_hidden_items():
    assert fmt.lines([], total=0) == "none"
    assert fmt.lines(["a", "b"], total=5) == "a\nb\n...+3 more"


def test_seven_tools_including_the_external_one():
    assert len(TOOL_NAMES) == len(set(TOOL_NAMES)) == 7
    assert "read_syllabus" in TOOL_NAMES


def test_every_schema_matches_a_planner_method():
    for schema in TOOL_SCHEMAS:
        method = getattr(Planner, schema["name"])
        params = set(inspect.signature(method).parameters) - {"self"}
        props = schema["input_schema"]["properties"]
        assert set(props) == params, schema["name"]
        assert set(schema["input_schema"]["required"]) <= set(props)
        assert schema["input_schema"]["additionalProperties"] is False
        assert schema["description"]
