"""A fake Claude Code CLI behind the SDK's Transport interface. No process, no network, no model.

It speaks the same stream-json control protocol as the real CLI, so the REAL ClaudeSDKClient,
the REAL in-process MCP bridge and our REAL tools run. Only the CLI and the model are fake:
  - answers `initialize` and records the hook callback ids the SDK registered;
  - does the MCP handshake and tools/list against our server, then calls tools with tools/call;
  - asks the PreToolUse hook before every tool call, and refuses non-planner tools as the
    real CLI does when it was started with --tools= (no built-in tools);
  - loads <cwd>/CLAUDE.md only when setting_sources contains "project";
  - keeps each session's transcript and running totals in a FakeHome, like ~/.claude, so a new
    process started with resume=<id> continues it;
  - reports usage as running totals in total_cost_usd / modelUsage (totals="running", what the docs
    describe) or as this turn's values only (totals="per_turn"); `usage` is always this turn's main loop;
  - can fail once, on the first turn whose prompt contains a fragment, right after its first tool
    step: end_on (output ends, no ResultMessage), crash_on (the read raises, like a dead process),
    hang_on (nothing more is sent).
The scripted model is a function model(prompt, step, transcript, claude_md) -> str | [tool_use].
"""
import asyncio
import json
import uuid
from pathlib import Path

from claude_agent_sdk import Transport

from shared.config import MODEL

AUX_MODEL = "claude-haiku-5-5"  # Claude Code's own helper calls also show up in modelUsage
PRICE = {"input": 4, "cache_read": 0.2, "cache_write": 5, "output": 20}  # $ per MTok, Opus 5.5
WIRE = {"input": "inputTokens", "cache_read": "cacheReadInputTokens",
        "cache_write": "cacheCreationInputTokens", "output": "outputTokens"}


class FakeHome:
    """What Claude Code keeps on disk between processes: transcript and totals per session id."""

    def __init__(self):
        self.sessions: dict[str, dict] = {}
        self.transports: list["FakeCLI"] = []
        self.failed: set[str] = set()  # failure modes already used (each fails once)


def _cost(usage: dict) -> float:
    return sum(usage[k] * PRICE[k] for k in PRICE) / 1_000_000


class FakeCLI(Transport):
    def __init__(self, options, model, home: FakeHome, extra_tools=(), compact_on=(), fail_connect=None,
                 totals="running", end_on=None, crash_on=None, hang_on=None, usage_off=False,
                 md_places=("CLAUDE.md", ".claude/CLAUDE.md"), server_tools=()):
        self.options = options
        self.model = model
        self.home = home
        self.extra_tools = list(extra_tools)
        self.compact_on = compact_on
        self.fail_connect = fail_connect
        self.totals = totals
        self.failures = {"end": end_on, "crash": crash_on, "hang": hang_on}
        self.usage_off = usage_off
        self.md_places = md_places  # where this fake CLI finds project memory (the real one: both)
        self.server_tools = list(server_tools)  # e.g. ["advisor"]: used once on the first step, like the API would
        self.env = dict(options.env)
        self.session_id = options.resume or options.session_id
        self.hook_ids: dict[str, list[str]] = {}
        self.listed_tools: list[dict] = []
        self.hook_calls: list[tuple[str, str]] = []
        self._out: asyncio.Queue = asyncio.Queue()
        self._pending: dict[str, asyncio.Future] = {}
        self._next = 0
        self._started = False
        home.transports.append(self)

    # ---- Transport interface
    async def connect(self) -> None:
        if self.fail_connect:
            raise self.fail_connect

    def is_ready(self) -> bool:
        return True

    async def end_input(self) -> None:
        pass

    async def close(self) -> None:
        await self._out.put(None)

    async def read_messages(self):
        while (message := await self._out.get()) is not None:
            if isinstance(message, BaseException):
                raise message
            yield message

    async def write(self, data: str) -> None:
        message = json.loads(data)
        if message["type"] == "control_request":
            request = message["request"]
            answer = {}
            if request["subtype"] == "initialize":
                self.hook_ids = {event: [i for m in matchers for i in m["hookCallbackIds"]]
                                 for event, matchers in (request.get("hooks") or {}).items()}
            elif request["subtype"] == "get_context_usage":
                answer = {"memoryFiles": [{"path": str(p), "type": "Project", "tokens": 100}
                                          for p in self._memory_files()]}
            await self._emit({"type": "control_response", "response": {
                "subtype": "success", "request_id": message["request_id"], "response": answer}})
        elif message["type"] == "control_response":
            response = message["response"]
            self._pending.pop(response["request_id"]).set_result(response)
        elif message["type"] == "user":
            asyncio.get_running_loop().create_task(self._play(message["message"]["content"]))

    def _memory_files(self) -> list[Path]:
        if "project" not in (self.options.setting_sources or []):
            return []
        return [Path(self.options.cwd) / place for place in self.md_places if (Path(self.options.cwd) / place).exists()]

    # ---- protocol helpers
    async def _emit(self, message: dict) -> None:
        await self._out.put(message)

    async def _request(self, request: dict) -> dict:
        self._next += 1
        request_id = f"cli_{self._next}"
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        await self._emit({"type": "control_request", "request_id": request_id, "request": request})
        response = await future
        assert response["subtype"] == "success", response
        return response["response"]

    async def _mcp(self, method: str, params: dict | None = None, notify: bool = False) -> dict:
        message = {"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})}
        if not notify:
            self._next += 1
            message["id"] = self._next
        response = await self._request({"subtype": "mcp_message", "server_name": "planner", "message": message})
        return response["mcp_response"]

    async def _start(self) -> None:
        await self._mcp("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                       "clientInfo": {"name": "fake-cli", "version": "0"}})
        await self._mcp("notifications/initialized", notify=True)
        self.listed_tools = (await self._mcp("tools/list", {}))["result"]["tools"]
        names = [f"mcp__planner__{t['name']}" for t in self.listed_tools] + self.extra_tools
        await self._emit({"type": "system", "subtype": "init", "session_id": self.session_id,
                          "tools": names, "model": self.options.model, "cwd": self.options.cwd})

    async def _hook(self, event: str, hook_input: dict, tool_use_id=None) -> list[dict]:
        outputs = []
        for callback_id in self.hook_ids.get(event, []):
            self.hook_calls.append((event, hook_input.get("tool_name", "")))
            outputs.append(await self._request({"subtype": "hook_callback", "callback_id": callback_id,
                                                "input": hook_input, "tool_use_id": tool_use_id}))
        return outputs

    async def _run_tool(self, block: dict) -> tuple[str, bool]:
        name, args = block["name"], block["input"]
        outputs = await self._hook("PreToolUse", {
            "hook_event_name": "PreToolUse", "tool_name": name, "tool_input": args, "tool_use_id": block["id"],
            "session_id": self.session_id, "transcript_path": "", "cwd": self.options.cwd}, block["id"])
        for output in outputs:
            specific = output.get("hookSpecificOutput") or {}
            if specific.get("permissionDecision") == "deny":
                return f"Hook denied {name}: {specific.get('permissionDecisionReason')}", True
        if not name.startswith("mcp__planner__"):
            return f"Error: No such tool available: {name}", True
        response = await self._mcp("tools/call", {"name": name.removeprefix("mcp__planner__"), "arguments": args})
        result = response["result"]
        return "\n".join(c.get("text", "") for c in result["content"]), bool(result.get("isError"))

    # ---- one user turn
    async def _play(self, prompt: str) -> None:
        if not self._started:
            self._started = True
            await self._start()
        state = self.home.sessions.setdefault(self.session_id, {
            "transcript": [], "totals": {m: dict.fromkeys(PRICE, 0) for m in (MODEL, AUX_MODEL)}})
        claude_md = "\n".join(p.read_text(encoding="utf-8") for p in self._memory_files())
        state["transcript"].append(f"user: {prompt}")
        turn_usage = dict.fromkeys(PRICE, 0)
        this_turn = {m: dict.fromkeys(PRICE, 0) for m in (MODEL, AUX_MODEL)}
        step = 0
        while True:
            reply = self.model(prompt, step, "\n".join(state["transcript"]), claude_md)
            usage = {"input": 300, "cache_read": 2000 * step, "cache_write": 500, "output": 40}
            for key in PRICE:
                state["totals"][MODEL][key] += usage[key]
                this_turn[MODEL][key] += usage[key]
                turn_usage[key] += usage[key]
            message_id = f"msg_{uuid.uuid4().hex[:12]}"
            wire_usage = {"input_tokens": usage["input"], "output_tokens": usage["output"],
                          "cache_read_input_tokens": usage["cache_read"],
                          "cache_creation_input_tokens": usage["cache_write"]}
            if step == 0 and self.server_tools and self.env.get("CLAUDE_CODE_DISABLE_ADVISOR_TOOL") != "1":
                for name in self.server_tools:  # runs at the API: no hook, no tool_result from the client
                    await self._assistant(message_id, [{"type": "server_tool_use", "id": f"srvtoolu_{name}",
                                                        "name": name, "input": {}}], wire_usage, "tool_use")
            if isinstance(reply, str):
                await self._assistant(message_id, [{"type": "text", "text": reply}], wire_usage, "end_turn")
                state["transcript"].append(f"assistant: {reply}")
                break
            blocks = [{**b, "name": b["name"] if "__" in b["name"] or b["name"][0].isupper()
                       else f"mcp__planner__{b['name']}"} for b in reply]
            # the real CLI sends one assistant message per content block, all with the same id
            for block in blocks:
                await self._assistant(message_id, [block], wire_usage, "tool_use")
            results = []
            for block in blocks:
                text, is_error = await self._run_tool(block)
                results.append({"type": "tool_result", "tool_use_id": block["id"],
                                "content": [{"type": "text", "text": text}], "is_error": is_error})
                state["transcript"].append(f"tool {block['name']}: {text}")
            await self._emit({"type": "user", "message": {"role": "user", "content": results},
                              "parent_tool_use_id": None, "session_id": self.session_id})
            step += 1
            for mode, fragment in self.failures.items():
                if fragment and fragment in prompt and mode not in self.home.failed:
                    self.home.failed.add(mode)
                    if mode == "end":
                        await self._out.put(None)
                    elif mode == "crash":
                        from claude_agent_sdk import ProcessError
                        await self._out.put(ProcessError("Command failed", exit_code=1, stderr="crashed"))
                    return  # hang: nothing more is ever sent for this turn
        for counts in (state["totals"][AUX_MODEL], this_turn[AUX_MODEL]):  # e.g. a title call by a helper model
            counts["input"] += 50
            counts["output"] += 5
        if any(fragment in prompt for fragment in self.compact_on):
            await self._hook("PreCompact", {"hook_event_name": "PreCompact", "trigger": "auto",
                                            "custom_instructions": None, "session_id": self.session_id,
                                            "transcript_path": "", "cwd": self.options.cwd})
        model_usage = {m: {**{WIRE[k]: t[k] for k in PRICE}, "costUSD": _cost(t), "webSearchRequests": 0,
                           "contextWindow": 1_000_000, "maxOutputTokens": 128_000}
                       for m, t in (state["totals"] if self.totals == "running" else this_turn).items()}
        await self._emit({
            "type": "result", "subtype": "success", "duration_ms": 10, "duration_api_ms": 8,
            "is_error": False, "num_turns": step + 1, "session_id": self.session_id,
            "result": state["transcript"][-1].removeprefix("assistant: "), "stop_reason": "end_turn",
            "total_cost_usd": sum(u["costUSD"] for u in model_usage.values()),
            "usage": {"input_tokens": turn_usage["input"] + (7 if self.usage_off else 0),
                      "output_tokens": turn_usage["output"],
                      "cache_read_input_tokens": turn_usage["cache_read"],
                      "cache_creation_input_tokens": turn_usage["cache_write"]},
            "modelUsage": model_usage})

    async def _assistant(self, message_id: str, content: list, usage: dict, stop: str) -> None:
        await self._emit({"type": "assistant", "parent_tool_use_id": None, "session_id": self.session_id,
                          "message": {"id": message_id, "model": self.options.model, "role": "assistant",
                                      "content": content, "usage": usage, "stop_reason": stop}})
