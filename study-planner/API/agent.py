"""One agent instance on the raw Messages API: wires the harness parts together, no logic of its own."""
from datetime import date
from pathlib import Path

from API.harness import compaction, context, loop
from API.harness.history import History
from API.harness.memory import Memory
from API.harness.tokens import TurnUsage
from shared.config import SYLLABUS_DIR
from shared.domain import Planner
from shared.log import log
from shared.store import Store


class ApiAgent:
    def __init__(self, client, data_dir: str | Path, session_id: str, today: date,
                 resume: bool = False, compact_threshold: int = compaction.DEFAULT_THRESHOLD):
        self.client = client
        self.today = today
        self.compact_threshold = compact_threshold
        store = Store(data_dir)
        self.planner = Planner(store, syllabus_dir=SYLLABUS_DIR, today=today)
        self.memory = Memory(store)
        self.history = History(Path(data_dir) / "history", session_id)
        self.resumed = resume and self.history.load() > 0
        self.last_prompt_tokens = 0
        log(__file__, f"new agent instance, session {session_id}" + (" (resumed)" if self.resumed else ""))

    def run_turn(self, prompt: str) -> dict:
        usage = TurnUsage()
        if self.history.messages and compaction.needs_compaction(self.last_prompt_tokens, self.compact_threshold):
            compaction.compact(self.client, self.history, usage)

        content, memory_keys = context.turn_message(
            prompt, self.today, self.memory, self.planner, summary=self.history.take_summary())
        result = loop.run(self.client, self.planner, self.history, usage, content)
        self.last_prompt_tokens = usage.prompt_tokens
        usage.summary()

        record = {
            "text": result.text, "tools": result.tools, "context_memory_keys": memory_keys,
            "model_calls": usage.model_calls, "tokens": usage.tokens(),
            "cost_usd": usage.cost_usd(), "cache_pct": usage.cache_pct(),
            "calls": usage.calls, "stop_reason": result.stop_reason, "error": result.error,
        }
        if self.resumed:
            record["resumed_same_session"] = self.history.only_grew()
        return record

    def close(self) -> None:
        log(__file__, f"agent instance for {self.history.session_id} closed")
