"""The 7 planner tools as an in-process MCP server: @tool + create_sdk_mcp_server over shared.domain.Planner.

Same names, descriptions and JSON schemas as the API version (shared/schemas.py), same business
logic (shared/domain.py). The SDK validates the input against the schema before a handler runs
and turns a raised exception into an error result; a ToolError becomes is_error here.
"""
from typing import Callable

from claude_agent_sdk import create_sdk_mcp_server, tool

from shared import format as fmt
from shared.domain import Planner, ToolError
from shared.log import log
from shared.schemas import TOOL_SCHEMAS
from shared.store import MEMORY, Store

SERVER = "planner"
ALLOWED = [f"mcp__{SERVER}__{schema['name']}" for schema in TOOL_SCHEMAS]  # replaces: tools


def short_name(name: str) -> str:
    """mcp__planner__add_task -> add_task (the name the checks and the API version use)."""
    return name.removeprefix(f"mcp__{SERVER}__")


# replaces: memory
def memory_lines(store: Store) -> list[str]:
    items = store.read(MEMORY)
    return [fmt.memory_line(key, items[key]) for key in sorted(items)]


# replaces: tools
def _make(planner: Planner, schema: dict, on_memory_saved: Callable[[], str]):
    name = schema["name"]

    @tool(name, schema["description"], schema["input_schema"])
    async def handler(args: dict) -> dict:
        try:
            text, is_error = getattr(planner, name)(**args), False
        except ToolError as exc:
            text, is_error = str(exc), True
        except Exception as exc:  # the SDK would report it too; logged here so every tool action has a line
            log(__file__, f"{name} CRASH {type(exc).__name__}")
            raise
        if name == "save_memory" and not is_error:
            # The new memory must be usable in THIS session: CLAUDE.md is only read when a session
            # starts, so the tool result itself carries the updated memory back to the model.
            text += "\n" + on_memory_saved()  # replaces: memory
        text = fmt.truncate(text)
        log(__file__, f"{name} {'ERROR' if is_error else 'ok'} ({len(text)} chars)")
        return {"content": [{"type": "text", "text": text}], "is_error": is_error}

    return handler


# replaces: tools
def build_server(planner: Planner, on_memory_saved: Callable[[], str]):
    """The MCP server config for ClaudeAgentOptions.mcp_servers, plus the handlers (for tests)."""
    tools = [_make(planner, schema, on_memory_saved) for schema in TOOL_SCHEMAS]
    log(__file__, f"MCP server '{SERVER}' with {len(tools)} tools")
    return create_sdk_mcp_server(SERVER, tools=tools), tools
