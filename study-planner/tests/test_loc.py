"""shared/loc.py: one counting rule for both versions, each line counted once."""
from pathlib import Path

import pytest

from shared.loc import PARTS, api_loc, code_lines, sdk_loc

ROOT = Path(__file__).resolve().parent.parent


def _write(root: Path, name: str, text: str) -> None:
    (root / "SDK").mkdir(parents=True, exist_ok=True)
    (root / "SDK" / name).write_text(text, encoding="utf-8")


def test_both_versions_use_the_same_line_rule():
    api, sdk = api_loc(ROOT), sdk_loc(ROOT)
    assert set(api) == set(sdk) == {"parts", "glue", "harness_total", "total"}
    harness = ROOT / "API" / "harness"
    assert api["parts"] == {p: code_lines(harness / f"{p}.py") for p in PARTS}
    sdk_files = sorted((ROOT / "SDK").glob("*.py"))
    assert sdk["total"] == sum(code_lines(f) for f in sdk_files)  # docstrings not counted, as in API
    for result in (api, sdk):
        assert result["total"] == result["harness_total"] + sum(result["glue"].values())


def test_tags_on_lines_and_on_blocks_count_each_line_once(tmp_path):
    _write(tmp_path, "a.py", '''"""Module docstring with # replaces: tools inside: not code."""
X = 1  # replaces: tools
Y = 2


# replaces: memory
def f():
    """docstring"""
    a = 1
    b = 2  # replaces: context
    return a + b
''')
    loc = sdk_loc(tmp_path)
    assert loc["parts"]["tools"] == 1 and loc["parts"]["memory"] == 3 and loc["parts"]["context"] == 1
    assert loc["glue"] == {"a": 1} and loc["total"] == 6 == loc["harness_total"] + 1


@pytest.mark.parametrize("tag", ["memory, context", "memroy"])
def test_a_line_names_exactly_one_known_part(tmp_path, tag):
    _write(tmp_path, "a.py", f"X = 1  # replaces: {tag}\n")
    with pytest.raises(ValueError, match="exactly one"):
        sdk_loc(tmp_path)
