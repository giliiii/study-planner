"""A stand-in for anthropic.Anthropic(): no key, no network.

It returns real anthropic.types.Message objects (so model_dump, usage and stop_reason behave
like the real SDK) and keeps a deep copy of every request for the tests to inspect.
"""
import copy
from typing import Callable

from anthropic.types import Message

MODEL = "claude-opus-5-5"


def message(*blocks: dict, stop: str = "end_turn", usage: dict | None = None, stop_details=None) -> Message:
    usage = {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0, **(usage or {})}
    return Message.model_validate({
        "id": "msg_fake", "type": "message", "role": "assistant", "model": MODEL,
        "content": list(blocks), "stop_reason": stop, "stop_sequence": None,
        "stop_details": stop_details, "usage": usage,
    })


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def thinking(signature: str = "sig-1") -> dict:
    return {"type": "thinking", "thinking": "", "signature": signature}


_ids = iter(range(1, 1_000_000))


def tool_use(name: str, **args) -> dict:
    return {"type": "tool_use", "id": f"toolu_{next(_ids)}", "name": name, "input": args}


class FakeClient:
    """script: a list of Message objects returned in order, or a function(request) -> Message."""

    def __init__(self, script: list | Callable):
        self.script = script
        self.requests: list[dict] = []
        self.messages = self  # client.messages.create(...)

    def create(self, **kwargs) -> Message:
        self.requests.append(copy.deepcopy(kwargs))
        if callable(self.script):
            return self.script(kwargs)
        if not self.script:
            raise AssertionError("FakeClient script ran out of responses")
        return self.script.pop(0)


# ---------- helpers to read a request the way the model would ----------

def plain(blocks) -> list[dict]:
    """Content blocks without cache_control, for comparing requests."""
    if isinstance(blocks, str):
        return [{"type": "text", "text": blocks}]
    return [{k: v for k, v in b.items() if k != "cache_control"} for b in blocks]


def last_prompt(request: dict) -> tuple[str, int]:
    """(the user's own words in the latest turn, how many model responses came since)."""
    messages = request["messages"]
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if msg["role"] != "user":
            continue
        texts = [b["text"] for b in plain(msg["content"]) if b["type"] == "text"
                 and not b["text"].startswith(("<context>", "<earlier_conversation_summary>"))]
        if texts:
            steps = sum(1 for m in messages[index + 1:] if m["role"] == "assistant")
            return texts[-1], steps
    return "", 0


def all_text(request: dict) -> str:
    return "\n".join(b.get("text", "") for m in request["messages"] for b in plain(m["content"]))
