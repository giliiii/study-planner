"""Summarize the whole conversation once it passes a token threshold.

Checked only between turns, never inside a tool round. "Simple compaction": the model writes
one summary, and the next request starts from that summary plus the new user message, with no
earlier turns and no earlier thinking blocks. Nothing carried over is tied to the old transcript.
The history file keeps every old line and records the compaction as a new line.
"""
import re

import anthropic

from API.harness import caching, context
from API.harness.history import History
from API.harness.tokens import TurnUsage
from shared.log import log

DEFAULT_THRESHOLD = 40_000  # prompt tokens on the last call of the previous turn

SUMMARY_PROMPT = (
    "Summarize the transcript inside <summary></summary> tags. Include relevant information in the "
    "summary such that this conversation will be continued by a new context window without needing to "
    "redo work or be reprovided with relevant constraints or context. Be sure to preserve: (1) any "
    "difficulties or problems that came up, and how they were handled or resolved; (2) any possibilities, "
    "options, or approaches that were raised, tried, or set aside, and why; (3) anything that was asked "
    "for, decided, agreed, ruled out, or established as a preference, constraint, or boundary - stated "
    "exactly; (4) exactly where things stand now - what has been covered, settled, or completed so far; "
    "(5) anything still open, unresolved, promised, or expected to happen next; (6) specific details that "
    "would be hard to reconstruct - names, numbers, dates, exact wording, ids - kept exactly. Be complete "
    "on these even at the cost of length; keep everything else concise. Do not call any tools while "
    "writing this summary; respond with text only."
)
_SUMMARY = re.compile(r"<summary>(.*?)</summary>", re.DOTALL)


def needs_compaction(prompt_tokens: int, threshold: int) -> bool:
    over = prompt_tokens > threshold
    log(__file__, f"{'compacting' if over else 'skipped'} ({prompt_tokens} {'>' if over else '<='} {threshold} tokens)")
    return over


def compact(client, history: History, usage: TurnUsage) -> str:
    """One extra model call that summarizes history.messages; the history then restarts from it.

    The request keeps the same system and tools (cache hit on the prefix) and appends the
    summary instruction as a new user message; tool_choice none means no tool call can come back.
    """
    messages = history.messages + [{"role": "user", "content": [{"type": "text", "text": SUMMARY_PROMPT}]}]
    req = caching.apply(context.request(messages, tool_choice={"type": "none"}))
    try:
        response = client.messages.create(**req)
    except anthropic.APIError as exc:
        log(__file__, f"summary call failed ({type(exc).__name__}); keeping the full conversation")
        return ""
    usage.add(response.usage, label="compaction")
    text = "".join(b.text for b in response.content if b.type == "text")
    match = _SUMMARY.search(text)
    summary = (match.group(1) if match else text).strip()
    if response.stop_reason != "end_turn" or not summary:
        log(__file__, f"no usable summary (stop={response.stop_reason}); keeping the full conversation")
        return ""
    history.compact(summary)
    return summary
