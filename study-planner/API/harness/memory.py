"""Long-term memory: where it lives (memory.json through shared.store) and what part of it a turn sees.

The model writes memory with the save_memory tool and searches it with recall_memory (both in
shared.domain). This file decides what is shown without a tool call: lasting rules (preferences
and decisions) are short and apply to every turn, so they are always shown; facts only when the
user message mentions them. Everything else stays on disk until the model asks.
"""
from shared import format as fmt
from shared.domain import rank_memories
from shared.log import log
from shared.store import MEMORY, Store

ALWAYS_SHOWN_KINDS = ("preference", "decision")
DIGEST_MAX_ITEMS = 6
DIGEST_MAX_CHARS = 600


class Memory:
    def __init__(self, store: Store):
        self.store = store
        items = self.store.read(MEMORY)
        log(__file__, f"loaded {len(items)} memory items from {MEMORY}")

    def digest(self, query: str) -> tuple[list[str], list[str]]:
        """(lines to show, their keys) for a turn whose user message is `query`. Read fresh from disk."""
        items = self.store.read(MEMORY)
        rules = sorted(k for k, v in items.items() if v["kind"] in ALWAYS_SHOWN_KINDS)
        facts = [k for k, v in rank_memories(items, query, DIGEST_MAX_ITEMS) if v["kind"] not in ALWAYS_SHOWN_KINDS]

        lines, keys, size = [], [], 0
        for key in rules + facts:
            line = fmt.memory_line(key, items[key])
            if len(keys) >= DIGEST_MAX_ITEMS or size + len(line) > DIGEST_MAX_CHARS:
                break
            lines.append(line)
            keys.append(key)
            size += len(line)
        log(__file__, f"digest: {len(keys)}/{len(items)} items, {size} chars")
        return lines, keys
