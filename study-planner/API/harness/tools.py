"""Tool definitions for the request, dispatch to shared.domain, and errors back to the model as is_error."""
from shared import format as fmt
from shared.domain import Planner, ToolError
from shared.log import log
from shared.schemas import TOOL_SCHEMAS

_BY_NAME = {schema["name"]: schema for schema in TOOL_SCHEMAS}


def definitions() -> list[dict]:
    """The tools list for messages.create: same order every call, so the cached prefix stays identical."""
    return [dict(schema) for schema in TOOL_SCHEMAS]


def _check_input(name: str, args) -> None:
    schema = _BY_NAME[name]["input_schema"]
    if not isinstance(args, dict):
        raise ToolError("input must be a JSON object")
    if missing := [k for k in schema["required"] if k not in args]:
        raise ToolError(f"missing {', '.join(missing)}")
    if unknown := [k for k in args if k not in schema["properties"]]:
        raise ToolError(f"unknown {', '.join(unknown)}; allowed: {', '.join(schema['properties'])}")


def dispatch(planner: Planner, name: str, args) -> tuple[str, bool]:
    """Run one tool. Returns (result text, is_error). Never raises: every failure goes back to the model."""
    try:
        if name not in _BY_NAME:
            raise ToolError(f"unknown tool '{name}'. tools: {', '.join(_BY_NAME)}")
        _check_input(name, args)
        text, is_error = getattr(planner, name)(**args), False
    except ToolError as exc:
        text, is_error = str(exc), True
    except Exception as exc:  # a bug in a tool must not kill the run; the model sees a short error
        text, is_error = f"internal error in {name}: {type(exc).__name__}", True
    text = fmt.truncate(text)
    log(__file__, f"{name} {'ERROR' if is_error else 'ok'} ({len(text)} chars)")
    return text, is_error


def run_all(planner: Planner, tool_uses: list) -> tuple[list[dict], list[dict]]:
    """Run every tool_use block of one response.

    Returns (tool_result blocks for ONE user message, trace records for the checks).
    """
    results, trace = [], []
    for block in tool_uses:
        text, is_error = dispatch(planner, block["name"], block["input"])
        result = {"type": "tool_result", "tool_use_id": block["id"], "content": text}
        if is_error:
            result["is_error"] = True
        results.append(result)
        trace.append({"name": block["name"], "input": block["input"], "result": text, "is_error": is_error})
    return results, trace
