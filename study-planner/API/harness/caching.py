"""Prompt-cache breakpoints (cache_control), added to a copy of the request just before it is sent.

Three breakpoints (the API allows 4):
  1. last tool      -> caches the tool list (identical in every session)
  2. system prompt  -> caches tools + system (also reused by session 2 and the resume check)
  3. last cacheable block of the last message -> caches the whole conversation so far; the next
     call in the same turn (after tool results) and the next turn read it back. Thinking blocks and
     empty text blocks cannot carry cache_control, so the marker goes on the last block that can.
The stored history is never touched, so the markers move without editing earlier turns.
"""
import copy

from shared.log import log

EPHEMERAL = {"type": "ephemeral"}
NOT_CACHEABLE = ("thinking", "redacted_thinking")
MAX_BREAKPOINTS = 4
MIN_CACHEABLE_TOKENS = 512  # Claude Opus 5.5: shorter prefixes are silently not cached


def apply(request: dict) -> dict:
    req = dict(request)
    req["tools"] = [dict(t) for t in request["tools"]]
    req["tools"][-1]["cache_control"] = EPHEMERAL
    req["system"] = [{"type": "text", "text": request["system"], "cache_control": EPHEMERAL}]

    messages = list(request["messages"])
    if messages:
        last = copy.deepcopy(messages[-1])
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"]}]
        cacheable = [b for b in last["content"] if b.get("type") not in NOT_CACHEABLE
                     and not (b.get("type") == "text" and not b.get("text"))]
        if cacheable:
            cacheable[-1]["cache_control"] = EPHEMERAL
        messages[-1] = last
    req["messages"] = messages

    n = count_breakpoints(req)
    assert n <= MAX_BREAKPOINTS, f"{n} cache breakpoints, API allows {MAX_BREAKPOINTS}"
    log(__file__, f"{n} breakpoints (tools, system, message {len(messages) - 1})")
    return req


def count_breakpoints(req: dict) -> int:
    blocks = list(req["tools"]) + list(req["system"])
    for message in req["messages"]:
        if isinstance(message["content"], list):
            blocks += message["content"]
    return sum(1 for block in blocks if isinstance(block, dict) and "cache_control" in block)
