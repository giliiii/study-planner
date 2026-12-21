"""One agent instance on the Claude Agent SDK.

The SDK (Claude Code) runs the loop, executes the tools, keeps the transcript, compacts and caches.
This file configures it, writes the memory file it loads, and turns its messages into the same
turn record the API version produces (shared/runner.py).

Timing: start() launches the CLI and the MCP handshake before the first turn, so a turn's
duration_s covers the turn only, as in the API version; the start-up time is cli_startup_s.

Usage: every ResultMessage is stored raw (sdk_result). Whether total_cost_usd / model_usage are
running totals or per-turn values is not assumed: each turn tests both readings against
ResultMessage.usage (documented as this turn's main-loop usage) and says which one it used in
usage_basis. "unverified" means neither reading could be confirmed for that turn.
"""
import asyncio
import dataclasses
import json
import os
import time
import uuid
from datetime import date
from pathlib import Path

from claude_agent_sdk import (AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher,
                              ResultMessage, ServerToolUseBlock, SystemMessage, TextBlock, ToolResultBlock,
                              ToolUseBlock, UserMessage)

from SDK.tools import ALLOWED, SERVER, build_server, memory_lines, short_name
from shared.config import EFFORT, MODEL, SYLLABUS_DIR
from shared.domain import Planner
from shared.log import log
from shared.prompts import SYSTEM_PROMPT
from shared.store import MEMORY, Store

CREDENTIAL_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAX_TURNS = 25  # same cap as API/harness/loop.py MAX_MODEL_CALLS
INTERNAL_TOOLS = {"DeferredToolPlaceholder"}  # Claude Code's own placeholder ("never call this tool"), no action
CLAUDE_MD_PLACES = ("CLAUDE.md", ".claude/CLAUDE.md")  # documented project locations, tried in this order
CLI_ENV = {"CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1"}  # documented: the advisor is a server tool the hook can't stop
TURN_TIMEOUT_S = 600  # no ResultMessage by then: the turn fails and the CLI is stopped
STOP_TIMEOUT_S = 30
TOKEN_KEYS = {"input": "inputTokens", "cache_read": "cacheReadInputTokens",
              "cache_write": "cacheCreationInputTokens", "output": "outputTokens"}
USAGE_KEYS = {"input": "input_tokens", "cache_read": "cache_read_input_tokens",
              "cache_write": "cache_creation_input_tokens", "output": "output_tokens"}

# The shared prompt describes the API's per-message <context> block. Here the same facts come from
# CLAUDE.md, so only that sentence differs; everything else is byte-identical to the API version.
_API_SENTENCE = ("Each user message starts with a <context> block: today's date, the saved preferences "
                 "and decisions, and a task summary.")
_SDK_SENTENCE = ("Your project memory (CLAUDE.md) gives the planning date, the saved preferences, decisions "
                 "and facts, and a task summary as of the session start; save_memory answers with the "
                 "updated memory.")
assert _API_SENTENCE in SYSTEM_PROMPT, "shared/prompts.py changed: update the SDK sentence"
SDK_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(_API_SENTENCE, _SDK_SENTENCE)  # replaces: context


def credential_problem(environ=os.environ) -> str | None:
    """The SDK run must bill the Claude Code login, never an API credential in the environment."""
    found = [name for name in CREDENTIAL_VARS if environ.get(name)]
    if not found:
        return None
    return (f"{' and '.join(found)} is set in this terminal, so the SDK run would be billed to that "
            "API credential instead of your Claude Code login. Nothing was run.\n"
            "To continue without API credentials, in PowerShell:\n"
            + "".join(f"  Remove-Item Env:{name}\n" for name in found)
            + "If it comes back in a new terminal, it was saved with setx: check with\n"
            + "".join(f"  [Environment]::GetEnvironmentVariable('{name}', 'User')\n" for name in found)
            + "Then make sure Claude Code is logged in (run `claude`, then /login if asked) and run again.")


# replaces: loop
def _result_text(content) -> str:
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content or ""


# replaces: tokens
def _tokens(model_usage: dict, minus: dict | None = None) -> dict:
    minus = minus or {}
    return {k: (model_usage.get(v) or 0) - (minus.get(v) or 0) for k, v in TOKEN_KEYS.items()}


# replaces: tokens
def _main_model(model_usage: dict) -> str | None:
    return next((m for m, u in model_usage.items() if m == MODEL or u.get("canonicalModel") == MODEL), None)


class SdkAgent:
    def __init__(self, data_dir: str | Path, session_id: str, today: date, resume: bool = False,
                 transport_factory=None, turn_timeout_s: float = TURN_TIMEOUT_S):
        self.data_dir = Path(data_dir)
        self.session_name = session_id
        self.today = today
        self.turn_timeout_s = turn_timeout_s
        self.store = Store(self.data_dir)
        self.planner = Planner(self.store, syllabus_dir=SYLLABUS_DIR, today=today)
        self._sessions_file = self.data_dir / "sessions.json"

        saved = self._load_sessions().get(session_id) if resume else None
        self.resumed = saved is not None
        self.sdk_session_id = saved["sdk_session_id"] if saved else str(uuid.uuid4())  # replaces: history
        self._previous_raw = saved["last_result"] if saved else None  # replaces: tokens
        self._turn_compactions = 0
        self.init_exposed_tools: list[str] = []
        self.claude_md_place = CLAUDE_MD_PLACES[0]
        self.claude_md_loaded = False  # True only after get_context_usage() listed the file
        self.memory_keys = self._write_claude_md()

        server, _ = build_server(self.planner, self._memory_saved)
        self.options = ClaudeAgentOptions(
            model=MODEL, effort=EFFORT,  # same model and effort as the API version
            system_prompt=SDK_SYSTEM_PROMPT,  # replaces: context
            mcp_servers={SERVER: server},  # replaces: tools
            tools=[], allowed_tools=ALLOWED, strict_mcp_config=True,  # replaces: tools
            permission_mode="dontAsk",  # replaces: tools
            hooks={"PreToolUse": [HookMatcher(hooks=[self._only_planner_tools])],  # replaces: tools
                   "PreCompact": [HookMatcher(hooks=[self._on_compact])]},  # replaces: compaction
            cwd=str(self.data_dir), setting_sources=["project"],  # replaces: memory
            max_turns=MAX_TURNS,  # replaces: loop
            env=dict(CLI_ENV),  # replaces: tools
            **({"resume": self.sdk_session_id} if self.resumed else {"session_id": self.sdk_session_id}),  # replaces: history
        )
        self._factory = transport_factory
        self._runner = asyncio.Runner()
        self._inbox: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._session_exists = self.resumed  # the CLI has a transcript for sdk_session_id
        self._startup: tuple[float, str | None] | None = None  # (seconds, error) from start()
        log(__file__, f"new agent instance, session {session_id} = SDK session {self.sdk_session_id}"
                      + (" (resume)" if self.resumed else ""))

    # ---------------- history: scenario session name -> SDK session id, kept next to the data
    # replaces: history
    def _load_sessions(self) -> dict:
        if not self._sessions_file.exists():
            return {}
        return json.loads(self._sessions_file.read_text(encoding="utf-8"))

    # replaces: history
    def _save_session(self, last_result: dict | None) -> None:
        sessions = self._load_sessions()
        entry = sessions.get(self.session_name, {})
        entry.update({"sdk_session_id": self.sdk_session_id,
                      "last_result": last_result if last_result is not None else entry.get("last_result")})
        sessions[self.session_name] = entry
        self._sessions_file.write_text(json.dumps(sessions, indent=2), encoding="utf-8")

    # ---------------- memory: CLAUDE.md, loaded by the CLI through setting_sources=["project"]
    # replaces: memory
    def _write_claude_md(self) -> list[str]:
        lines = memory_lines(self.store)
        text = "\n".join([
            "# Study Planner memory",
            f"Planning date (use it as today, not any other date): {self.today.isoformat()} "  # replaces: context
            f"({WEEKDAYS[self.today.weekday()]})",  # replaces: context
            "", "## Saved memory (memory.json)", *(f"- {line}" for line in lines or ["none saved"]),
            "", "## Tasks at session start", self.planner.task_summary(), ""])  # replaces: context
        for place in CLAUDE_MD_PLACES:  # exactly one copy, so it can never be loaded twice
            path = self.data_dir / place
            if place == self.claude_md_place:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            elif path.exists():
                path.unlink()
        log(__file__, f"CLAUDE.md written: {len(lines)} memory items")
        return sorted(self.store.read(MEMORY))

    # replaces: memory
    def _memory_saved(self) -> str:
        self._write_claude_md()
        return "memory now: " + "; ".join(memory_lines(self.store))

    # ---------------- hooks (called by the CLI through the SDK control protocol)
    # replaces: tools
    async def _only_planner_tools(self, hook_input, tool_use_id, context) -> dict:
        if hook_input.get("tool_name") in ALLOWED:
            return {}
        log(__file__, f"blocked tool {hook_input.get('tool_name')}")
        return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                       "permissionDecisionReason": "Only the Study Planner tools are available."}}

    # replaces: compaction
    async def _on_compact(self, hook_input, tool_use_id, context) -> dict:
        self._turn_compactions += 1
        log(__file__, f"SDK compaction ({hook_input.get('trigger')})")
        return {}

    # replaces: tools
    def _check_exposed_tools(self, names: list[str]) -> None:
        """Information only: the init list does not show server tools; calls are checked in _turn."""
        extra = sorted(set(names) - set(ALLOWED))
        if extra:
            log(__file__, f"note: the CLI's init lists tools beyond the planner's: {extra}")
        self.init_exposed_tools = extra

    # replaces: memory
    async def _verify_claude_md(self, client: ClaudeSDKClient) -> None:
        """Did the CLI really load our CLAUDE.md? Asked from the CLI (memoryFiles), never assumed."""
        expected = (self.data_dir / self.claude_md_place).resolve()
        try:
            usage = await client.get_context_usage()
            loaded = [Path(f.get("path", "")) for f in usage.get("memoryFiles") or []]
            self.claude_md_loaded = any(p.resolve() == expected for p in loaded if str(p))
            log(__file__, f"CLAUDE.md ({self.claude_md_place}) loaded by the CLI: {self.claude_md_loaded}; "
                          f"memory files: {[str(p) for p in loaded]}")
        except Exception as exc:  # noqa: BLE001 - unverified counts as not loaded
            self.claude_md_loaded = False
            log(__file__, f"could not verify CLAUDE.md: {type(exc).__name__}: {str(exc)[:120]}")

    # ---------------- the CLI session: one ClaudeSDKClient per CLI process, driven from sync code
    def start(self) -> None:
        """Start the CLI and the MCP handshake now, outside any turn. Never raises."""
        started = time.perf_counter()
        try:
            self._runner.run(self._open())
            if not self.claude_md_loaded:  # before any turn: try the other documented place once
                self._runner.run(self._stop_for_restart())
                self.claude_md_place = CLAUDE_MD_PLACES[1]
                self._write_claude_md()
                log(__file__, f"restarting the CLI with {self.claude_md_place}")
                self._runner.run(self._open())
            if not self.claude_md_loaded:
                log(__file__, "ERROR: the CLI did not load CLAUDE.md; memory reaches the agent only through tools")
            error = None
        except Exception as exc:  # noqa: BLE001 - reported by the first turn
            error = f"SDK error: CLI start failed: {type(exc).__name__}: {str(exc)[:200]}"
            log(__file__, error)
        self._startup = (round(time.perf_counter() - started, 2), error)
        log(__file__, f"CLI + MCP started in {self._startup[0]}s")

    async def _open(self) -> None:
        options = self.options
        if self._session_exists and not options.resume:  # a restart continues the same conversation
            options = dataclasses.replace(options, resume=self.sdk_session_id, session_id=None)  # replaces: history
        transport = self._factory(options) if self._factory else None
        self._inbox = asyncio.Queue()
        ready = asyncio.get_running_loop().create_future()
        self._task = asyncio.get_running_loop().create_task(self._session(options, transport, ready))
        done, _ = await asyncio.wait({ready, self._task}, timeout=self.turn_timeout_s,
                                     return_when=asyncio.FIRST_COMPLETED)
        if ready in done:
            return ready.result()
        await self._stop()
        if self._task.done() and not self._task.cancelled() and self._task.exception():
            raise self._task.exception()
        raise TimeoutError(f"CLI did not start within {self.turn_timeout_s}s")

    async def _session(self, options, transport, ready: asyncio.Future) -> None:
        try:
            async with ClaudeSDKClient(options, transport=transport) as client:
                await self._verify_claude_md(client)
                ready.set_result(None)
                while (item := await self._inbox.get()) is not None:
                    prompt, state, reply = item
                    try:
                        await self._turn(client, prompt, state)
                    except Exception as exc:  # noqa: BLE001 - the turn reports it; this CLI is not reused
                        reply.set_exception(exc)
                        return
                    reply.set_result(None)
                    if state["result"] is None:  # the CLI stopped answering mid-turn: not reused
                        return
        except Exception as exc:  # noqa: BLE001
            if not ready.done():
                ready.set_exception(exc)
            else:
                log(__file__, f"CLI session closed with {type(exc).__name__}")

    async def _stop_for_restart(self) -> None:
        await self._inbox.put(None)
        done, _ = await asyncio.wait({self._task}, timeout=STOP_TIMEOUT_S)
        if not done:
            await self._stop()
        if not self.resumed:  # nothing was sent yet: a fresh id, so the CLI never sees a reused --session-id
            self.sdk_session_id = str(uuid.uuid4())
            self.options = dataclasses.replace(self.options, session_id=self.sdk_session_id)

    async def _stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.wait({self._task}, timeout=STOP_TIMEOUT_S)

    async def _ask(self, prompt: str, state: dict) -> None:
        if self._task is None or self._task.done():  # first turn without start(), or the CLI died before
            started = time.perf_counter()
            log(__file__, "starting the CLI inside this turn" + (" (restart)" if self._task else ""))
            await self._open()
            state["cli_startup_s"] = round(time.perf_counter() - started, 2)
            state["cli_startup_in_duration"] = True
        reply = asyncio.get_running_loop().create_future()
        await self._inbox.put((prompt, state, reply))
        done, _ = await asyncio.wait({reply, self._task}, timeout=self.turn_timeout_s,
                                     return_when=asyncio.FIRST_COMPLETED)
        if reply in done:
            if reply.exception() is not None or state["result"] is None:
                # this CLI session is closing; let it finish so the next turn starts a new one
                ended, _ = await asyncio.wait({self._task}, timeout=STOP_TIMEOUT_S)
                if not ended:
                    await self._stop()
            return reply.result()
        await self._stop()
        if not done:
            raise TimeoutError(f"no ResultMessage within {self.turn_timeout_s}s; the CLI was stopped")  # replaces: loop
        raise RuntimeError("the CLI session ended during the turn")  # replaces: loop

    # replaces: loop
    async def _turn(self, client: ClaudeSDKClient, prompt: str, state: dict) -> None:
        await client.query(prompt)
        pending = {}
        async for message in client.receive_response():
            if isinstance(message, SystemMessage) and message.subtype == "init":
                self._session_exists = True
                self._check_exposed_tools(message.data.get("tools") or [])
            elif isinstance(message, AssistantMessage) and message.parent_tool_use_id is None:
                if message.message_id:
                    state["call_ids"].add(message.message_id)
                for block in message.content:
                    if isinstance(block, TextBlock):
                        state["texts"].append(block.text)
                    elif isinstance(block, ToolUseBlock):
                        pending[block.id] = block
                        state["invoked"].append(block.name)
                    elif isinstance(block, ServerToolUseBlock):
                        state["invoked"].append(f"server:{block.name}")
            elif isinstance(message, AssistantMessage):  # a sub-agent: its tool calls count as well
                state["invoked"] += [b.name for b in message.content if isinstance(b, ToolUseBlock)]
                state["invoked"] += [f"server:{b.name}" for b in message.content if isinstance(b, ServerToolUseBlock)]
            elif isinstance(message, UserMessage) and isinstance(message.content, list):
                for block in message.content:
                    if isinstance(block, ToolResultBlock) and block.tool_use_id in pending:
                        use = pending.pop(block.tool_use_id)
                        state["tools"].append({"name": short_name(use.name), "input": use.input,
                                               "result": _result_text(block.content),
                                               "is_error": bool(block.is_error)})
            elif isinstance(message, ResultMessage):
                self._session_exists = True
                state["result"] = message
        if state["result"] is None:
            state["error"] = "SDK error: the CLI ended the turn without a ResultMessage"

    # ---------------- usage: raw values kept; the per-turn reading is tested, not assumed
    # replaces: tokens
    def _account(self, result: ResultMessage) -> dict:
        raw = {"total_cost_usd": result.total_cost_usd, "model_usage": result.model_usage or {},
               "usage": result.usage, "num_turns": result.num_turns, "duration_ms": result.duration_ms,
               "duration_api_ms": result.duration_api_ms, "session_id": result.session_id,
               "subtype": result.subtype, "is_error": result.is_error, "stop_reason": result.stop_reason}
        models, previous = raw["model_usage"], self._previous_raw
        measured = {k: (result.usage or {}).get(v) or 0 for k, v in USAGE_KEYS.items()}
        main = _main_model(models)
        readings = {"per_turn": ({m: _tokens(u) for m, u in models.items()}, raw["total_cost_usd"] or 0.0)}
        if previous is not None:
            before = previous["model_usage"]
            readings["running_total"] = (
                {m: _tokens(u, before.get(m)) for m, u in models.items()},
                (raw["total_cost_usd"] or 0.0) - (previous["total_cost_usd"] or 0.0))
        if previous is None:
            basis = "single_result"  # first result of a new CLI session: both readings are the same
        else:
            fits = [name for name, (by_model, _) in readings.items()
                    if main and result.usage and by_model[main] == measured]
            basis = f"{fits[0]}_verified" if len(fits) == 1 else "unverified"
        chosen = "per_turn" if basis in ("single_result", "per_turn_verified") else "running_total"
        by_model, cost = readings[chosen]
        if basis == "unverified":
            log(__file__, "WARNING: per-turn usage could not be verified against ResultMessage.usage; "
                          "values follow the documented running-total reading; raw values kept")
        self._previous_raw = {"total_cost_usd": raw["total_cost_usd"], "model_usage": models}
        tokens = {k: sum(m[k] for m in by_model.values()) for k in TOKEN_KEYS}
        return {"raw": raw, "basis": basis, "reading": chosen, "tokens": tokens, "cost": round(cost, 6),
                "by_model": by_model, "main_loop_tokens": measured if result.usage else None}

    # ---------------- one turn -> the shared turn record
    def run_turn(self, prompt: str) -> dict:
        state = {"texts": [], "tools": [], "call_ids": set(), "result": None, "error": None, "invoked": [],
                 "cli_startup_s": 0.0, "cli_startup_in_duration": False}
        start_error = None
        if self._startup is not None:  # start() ran before this, the first turn
            state["cli_startup_s"], start_error = self._startup
            self._startup = None
        self._turn_compactions = 0
        try:  # _ask starts the CLI again if start() failed or the last turn killed it
            self._runner.run(self._ask(prompt, state))
        except Exception as exc:  # noqa: BLE001 - a failed turn, not a failed run
            state["error"] = state["error"] or f"SDK error: {type(exc).__name__}: {str(exc)[:200]}"
        if start_error and state["error"]:
            state["error"] = f"{start_error}; retry in this turn: {state['error']}"
        violations = sorted({n for n in state["invoked"] if n not in ALLOWED and n not in INTERNAL_TOOLS})  # replaces: tools
        internal = sorted({n for n in state["invoked"] if n in INTERNAL_TOOLS})
        problems = [f"model invoked a tool outside the 7 planner tools: {violations}"] if violations else []
        if not self.claude_md_loaded:
            problems.append("CLAUDE.md was not loaded by the CLI (checked with get_context_usage)")
        if violations:
            state["error"] = state["error"] or f"harness: {problems[0]}"
        result: ResultMessage | None = state["result"]
        if result is not None and result.is_error:
            state["error"] = f"{result.subtype}: {'; '.join(result.errors or []) or result.result}"
        if state["error"]:
            log(__file__, state["error"])
        usage = self._account(result) if result is not None else None
        self._save_session(usage["raw"] if usage else None)

        tokens = usage["tokens"] if usage else dict.fromkeys(TOKEN_KEYS, 0)
        all_input = tokens["input"] + tokens["cache_read"] + tokens["cache_write"]
        main_loop_calls = len(state["call_ids"])
        texts = "\n".join(state["texts"])
        record = {
            # same meaning as in api.json
            "text": result.result if result is not None and result.result else texts,
            "tools": state["tools"],
            "context_memory_keys": self.memory_keys if self.claude_md_loaded else [],  # only what reached the agent
            "model_calls": main_loop_calls + self._turn_compactions,  # agent calls + compaction calls, as in API
            "tokens": tokens, "cost_usd": usage["cost"] if usage else 0.0,
            "cache_pct": round(100 * tokens["cache_read"] / all_input, 1) if all_input else 0.0,
            "stop_reason": result.stop_reason if result is not None else None, "error": state["error"],
            # SDK only
            "main_loop_calls": main_loop_calls, "compaction_calls": self._turn_compactions,
            "usage_basis": usage["basis"] if usage else "no_result",
            "usage_reading": usage["reading"] if usage else None,
            "usage_by_model": usage["by_model"] if usage else {},
            "main_loop_tokens": usage["main_loop_tokens"] if usage else None,
            "cost_source": "Claude Code total_cost_usd",
            "sdk_result": usage["raw"] if usage else None,
            "cli_startup_s": state["cli_startup_s"], "cli_startup_in_duration": state["cli_startup_in_duration"],
            "context_memory_source": "CLAUDE.md at session start",
            "claude_md_loaded": self.claude_md_loaded, "claude_md_place": self.claude_md_place,
            "invoked_tools": state["invoked"], "tool_violations": violations, "internal_tool_calls": internal,
            "init_exposed_tools": self.init_exposed_tools,
            "harness_ok": not problems, "harness_problems": problems,
        }
        if self.resumed:
            record["resumed_same_session"] = result is not None and result.session_id == self.sdk_session_id
        log(__file__, f"turn: {record['model_calls']} model calls, {tokens}, ${record['cost_usd']:.4f} "
                      f"({record['usage_basis']})")
        return record

    def close(self) -> None:
        try:
            if self._task is not None and not self._task.done():
                self._runner.run(self._finish())
        finally:
            self._runner.close()
        log(__file__, f"agent instance for {self.session_name} closed")

    async def _finish(self) -> None:
        await self._inbox.put(None)
        done, _ = await asyncio.wait({self._task}, timeout=STOP_TIMEOUT_S)
        if not done:
            await self._stop()
