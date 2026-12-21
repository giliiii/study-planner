"""The agent loop for one user turn: call the model while stop_reason == "tool_use".

Each response is stored exactly as returned (thinking blocks included, never edited), and all
tool_result blocks of one response go back together in ONE user message.
"""
from dataclasses import dataclass, field

import anthropic

from API.harness import caching, context, tools
from API.harness.history import History
from API.harness.tokens import TurnUsage
from shared.domain import Planner
from shared.log import log

MAX_MODEL_CALLS = 25  # safety stop for one turn


@dataclass
class TurnResult:
    text: str = ""
    stop_reason: str = ""
    tools: list[dict] = field(default_factory=list)
    error: str | None = None


def _blocks(response) -> list[dict]:
    """response.content as plain dicts, unchanged, for the history file and the next request."""
    return [block.model_dump(mode="json", exclude_none=True) for block in response.content]


def run(client, planner: Planner, history: History, usage: TurnUsage, user_content: list[dict]) -> TurnResult:
    result = TurnResult()
    history.append("user", user_content)

    while True:
        if usage.model_calls >= MAX_MODEL_CALLS:
            result.error = f"stopped after {MAX_MODEL_CALLS} model calls"
            log(__file__, result.error)
            break

        try:
            response = client.messages.create(**caching.apply(context.request(history.messages)))
        except anthropic.APIError as exc:  # after the SDK's own retries; the run goes on to the next turn
            result.error = f"API error: {type(exc).__name__}: {str(exc)[:200]}"
            log(__file__, result.error)
            break
        usage.add(response.usage)
        content = _blocks(response)
        if content:
            history.append("assistant", content)
        else:  # e.g. a refusal before any output; an empty assistant message would make the next request invalid
            log(__file__, f"empty response (stop={response.stop_reason}), nothing added to history")
        result.stop_reason = response.stop_reason
        tool_uses = [b for b in content if b["type"] == "tool_use"]
        log(__file__, f"call #{usage.model_calls} stop={response.stop_reason} ({len(tool_uses)} tools)")

        if response.stop_reason == "tool_use":
            results, trace = tools.run_all(planner, tool_uses)
            result.tools += trace
            history.append("user", results)  # every result of this response, one message
            continue

        if response.stop_reason == "pause_turn":
            continue  # the model paused a long turn; sending the history again resumes it

        if tool_uses:
            # Cut off (max_tokens) after a tool_use: answer it so the history stays valid.
            history.append("user", [{"type": "tool_result", "tool_use_id": b["id"], "is_error": True,
                                     "content": "not run: the response was cut off"} for b in tool_uses])
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            result.error = f"refusal ({getattr(details, 'category', None)})"
        elif response.stop_reason == "max_tokens":
            result.error = "max_tokens reached"
        result.text = "\n".join(b["text"] for b in content if b["type"] == "text").strip()
        break

    if result.error:
        log(__file__, f"turn ended with error: {result.error}")
    return result
