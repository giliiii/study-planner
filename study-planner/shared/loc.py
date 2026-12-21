"""Lines of code per harness part, for results/*.json and REPORT.md.

One counting rule for both versions: a code line is a non-blank line that is not a comment and not
part of a docstring. Each code line is counted once, for at most one part.

API: every code line of API/harness/<part>.py belongs to <part>; API/agent.py and API/main.py are glue.
SDK: a code line belongs to <part> if it ends with "# replaces: <part>", or if it is inside a function
     or class whose line just above is the comment "# replaces: <part>". All other code lines in
     SDK/*.py are glue (wiring, the sync/async bridge, record building), per file.
Both return {"parts", "glue", "harness_total", "total"} with total = harness_total + all glue.
"""
import ast
import re
from pathlib import Path

from shared.config import PROJECT_ROOT

PARTS = ["loop", "tools", "history", "memory", "context", "compaction", "caching", "tokens"]
_TAG = re.compile(r"#\s*replaces:\s*(\S.*?)\s*$")
_BLOCK_TAG = re.compile(r"^#\s*replaces:\s*(\S.*?)\s*$")


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    return lines


def _code_line_numbers(source: str, tree: ast.AST) -> list[int]:
    skip = _docstring_lines(tree)
    return [number for number, line in enumerate(source.splitlines(), start=1)
            if line.strip() and not line.strip().startswith("#") and number not in skip]


def code_lines(path: Path) -> int:
    source = path.read_text(encoding="utf-8")
    return len(_code_line_numbers(source, ast.parse(source)))


def _part(tag: str, where: str) -> str:
    if tag not in PARTS:  # also rejects "memory, context": one part per line, never counted twice
        raise ValueError(f"{where}: '# replaces: {tag}' must name exactly one of {PARTS}")
    return tag


def _tags(source: str, tree: ast.AST, name: str, code: set[int]) -> dict[int, str]:
    """line number -> part. Block tags first (outer before inner), then line tags override."""
    lines = source.splitlines()
    tags: dict[int, str] = {}
    blocks = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    for node in sorted(blocks, key=lambda n: n.lineno - n.end_lineno):  # biggest span first
        first = min([node.lineno] + [d.lineno for d in node.decorator_list])
        if first >= 2 and (match := _BLOCK_TAG.match(lines[first - 2].strip())):
            part = _part(match.group(1), f"{name}:{first - 1}")
            tags.update(dict.fromkeys(range(first, node.end_lineno + 1), part))
    for number in sorted(code):  # only code lines carry line tags (not docstrings or comments)
        if match := _TAG.search(lines[number - 1]):
            tags[number] = _part(match.group(1), f"{name}:{number}")
    return tags


def _result(parts: dict, glue: dict) -> dict:
    harness = sum(parts.values())
    return {"parts": parts, "glue": glue, "harness_total": harness, "total": harness + sum(glue.values())}


def api_loc(root: Path = PROJECT_ROOT) -> dict:
    harness = root / "API" / "harness"
    parts = {part: code_lines(harness / f"{part}.py") for part in PARTS}
    glue = {name: code_lines(root / "API" / f"{name}.py") for name in ("agent", "main")}
    return _result(parts, glue)


def sdk_loc(root: Path = PROJECT_ROOT) -> dict:
    parts = dict.fromkeys(PARTS, 0)
    glue: dict[str, int] = {}
    for path in sorted((root / "SDK").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        code = _code_line_numbers(source, tree)
        tags = _tags(source, tree, path.name, set(code))
        for number in code:
            if number in tags:
                parts[tags[number]] += 1
            else:
                glue[path.stem] = glue.get(path.stem, 0) + 1
    return _result(parts, glue)
