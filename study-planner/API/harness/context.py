"""What goes into each request.

Static (same bytes every call, cacheable): the system prompt and the tool list.
Per turn (only in the NEW user message, never edited later): today's date, the memory digest,
a one-line task summary and, after a compaction, the summary of the earlier conversation.
Full task lists, syllabi and other memories are not sent; the model fetches them with tools.
"""
from datetime import date

from API.harness import tools
from API.harness.memory import Memory
from shared.config import EFFORT, MAX_TOKENS, MODEL
from shared.domain import Planner
from shared.log import log
from shared.prompts import SYSTEM_PROMPT

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def turn_message(prompt: str, today: date, memory: Memory, planner: Planner,
                 summary: str | None = None) -> tuple[list[dict], list[str]]:
    """Content blocks of the user message that opens a turn, and the memory keys it shows."""
    lines, keys = memory.digest(prompt)
    context = [f"today: {today.isoformat()} ({WEEKDAYS[today.weekday()]})",
               "memory: " + ("; ".join(lines) if lines else "none saved"),
               "tasks: " + planner.task_summary()]
    blocks = []
    if summary:
        blocks.append({"type": "text", "text": f"<earlier_conversation_summary>\n{summary}\n</earlier_conversation_summary>"})
    blocks.append({"type": "text", "text": "<context>\n" + "\n".join(context) + "\n</context>"})
    blocks.append({"type": "text", "text": prompt})
    log(__file__, f"turn context: {len(keys)} memory keys, {sum(len(b['text']) for b in blocks)} chars"
                  + (" + summary" if summary else ""))
    return blocks, keys


def request(messages: list[dict], **extra) -> dict:
    """The messages.create arguments. system and tools never change inside a conversation."""
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "output_config": {"effort": EFFORT},
        "system": SYSTEM_PROMPT,
        "tools": tools.definitions(),
        "messages": messages,
        **extra,
    }
