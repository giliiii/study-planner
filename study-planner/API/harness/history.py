"""The conversation on disk: one append-only JSONL file per session.

Line kinds:
  {"kind": "message", "message": {"role": ..., "content": [...]}}
  {"kind": "compaction", "summary": "...", "replaced_messages": N}
Lines are only ever added. Loading replays them: a compaction line restarts the working
conversation from its summary, so the file keeps the full record while the model sees less.
"""
import json
from pathlib import Path

from shared.log import log


class History:
    def __init__(self, directory: str | Path, session_id: str):
        self.path = Path(directory) / f"{session_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.messages: list[dict] = []   # what the next request sends
        self.summary: str | None = None  # set after a compaction until the next user message
        self._baseline = b""

    # --- writing ---
    def _write(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def append(self, role: str, content: list[dict]) -> None:
        message = {"role": role, "content": content}
        self.messages.append(message)
        self._write({"kind": "message", "message": message})
        log(__file__, f"+{role} message ({self.session_id}, {len(self.messages)} in context)")

    def compact(self, summary: str) -> None:
        replaced = len(self.messages)
        self._write({"kind": "compaction", "summary": summary, "replaced_messages": replaced})
        self.messages = []
        self.summary = summary
        log(__file__, f"compaction recorded: {replaced} messages -> summary ({len(summary)} chars)")

    def take_summary(self) -> str | None:
        """The pending summary goes into the next user message once."""
        summary, self.summary = self.summary, None
        return summary

    # --- reading ---
    def load(self) -> int:
        """Resume: rebuild the working conversation from the file. Returns the number of lines read."""
        if not self.path.exists():
            log(__file__, f"no history for {self.session_id}, starting empty")
            return 0
        self._baseline = self.path.read_bytes()
        lines = [json.loads(line) for line in self._baseline.decode("utf-8").splitlines() if line.strip()]
        for record in lines:
            if record["kind"] == "compaction":
                self.messages, self.summary = [], record["summary"]
            else:
                self.messages.append(record["message"])
                self.summary = None
        log(__file__, f"resumed {self.session_id}: {len(lines)} lines, {len(self.messages)} messages in context")
        return len(lines)

    def only_grew(self) -> bool:
        """After a resume: the old lines are still there byte for byte and new ones were added."""
        current = self.path.read_bytes() if self.path.exists() else b""
        return bool(self._baseline) and len(current) > len(self._baseline) and current.startswith(self._baseline)
