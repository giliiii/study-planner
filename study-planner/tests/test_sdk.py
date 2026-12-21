"""SDK version, offline: the real ClaudeSDKClient, MCP bridge and tools over a fake CLI (tests/fake_cli.py).

What these tests can NOT show (needs a real run): that the real CLI loads CLAUDE.md, really resumes,
compacts and caches, which tools it really exposes, and what its usage numbers mean.
"""
import asyncio
import json
from pathlib import Path

import pytest
from claude_agent_sdk import CLIConnectionError
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport

import dataclasses

from SDK import main as sdk_main
from SDK.agent import SDK_SYSTEM_PROMPT, SdkAgent, credential_problem
from SDK.tools import ALLOWED, build_server
from shared.loc import PARTS
from shared.prompts import SYSTEM_PROMPT
from shared.schemas import TOOL_SCHEMAS
from tests.conftest import TODAY
from tests.fake_cli import AUX_MODEL, FakeCLI, FakeHome
from tests.fake_client import tool_use
from tests.test_api_end_to_end import SCRIPT
from tests.test_api_end_to_end import run as run_api

ROOT = Path(__file__).resolve().parent.parent


def good_model(prompt, step, transcript, claude_md):
    """The API test's scripted model; t4 answers from CLAUDE.md alone, the resume turn from the transcript."""
    if "הדבר הראשון" in prompt:
        return "ביקשת לקרוא את הסילבוסים." if "סילבוסים" in transcript else "אני לא יודע."
    if "מה אתה זוכר" in prompt:
        return "את לומדת בבקרים 08:00-12:00 וויתרת על פיזיקה." if "08:00-12:00" in claude_md else "אני לא יודע."
    reply = next(v for k, v in SCRIPT.items() if k in prompt)[step]
    return reply


def run(tmp_path, model=good_model, extra_args=(), **fake):
    home = FakeHome()
    out = tmp_path / "sdk.json"
    results = sdk_main.main(["--scenario", str(ROOT / "scenario.json"), "--out", str(out),
                             "--data-dir", str(tmp_path / "data"), *extra_args],
                            transport_factory=lambda options: FakeCLI(options, model, home, **fake))
    return results, json.loads(out.read_text(encoding="utf-8")), home


@pytest.fixture(autouse=True)
def no_api_credentials(monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


# ================= tools.py: @tool + create_sdk_mcp_server over shared.domain

def test_mcp_tools_are_the_shared_tools(planner):
    config, tools = build_server(planner, lambda: "")
    assert config["type"] == "sdk" and config["name"] == "planner"
    assert [(t.name, t.description, t.input_schema) for t in tools] == \
           [(s["name"], s["description"], s["input_schema"]) for s in TOOL_SCHEMAS]
    assert ALLOWED == [f"mcp__planner__{s['name']}" for s in TOOL_SCHEMAS] and len(ALLOWED) == 7


def test_tool_handlers_run_the_shared_planner(planner, store):
    _, tools = build_server(planner, lambda: "memory now: x")
    by_name = {t.name: t.handler for t in tools}
    ok = asyncio.run(by_name["add_task"]({"title": "HW1", "course": "calculus", "due": "2027-01-04", "hours": 3}))
    assert ok["is_error"] is False and store.read("tasks.json")[0]["title"] == "HW1"
    bad = asyncio.run(by_name["complete_task"]({"task_id": "T999"}))
    assert bad["is_error"] is True and "T999" in bad["content"][0]["text"]
    saved = asyncio.run(by_name["save_memory"]({"key": "k", "value": "v", "kind": "fact"}))
    assert saved["content"][0]["text"].endswith("memory now: x")


# ================= agent.py: options, as the real CLI would receive them

def _command(agent):
    transport = SubprocessCLITransport(prompt="", options=agent.options)
    transport._cli_path = "claude"
    return transport._build_command()


def test_cli_flags_restrict_tools_and_match_the_api_settings(tmp_path):
    agent = SdkAgent(tmp_path, "s1", TODAY)
    cmd = _command(agent)
    agent.close()
    assert "--model=claude-opus-5-5" in cmd and "--effort=medium" in cmd
    assert "--tools=" in cmd  # no built-in Claude Code tools at all
    assert f"--allowedTools={','.join(ALLOWED)}" in cmd
    assert "--strict-mcp-config" in cmd and "--permission-mode=dontAsk" in cmd
    assert "--setting-sources=project" in cmd
    assert f"--session-id={agent.sdk_session_id}" in cmd and not any(c.startswith("--resume") for c in cmd)
    assert f"--system-prompt={SDK_SYSTEM_PROMPT}" in cmd
    mcp = json.loads(cmd[cmd.index("--mcp-config") + 1])
    assert list(mcp["mcpServers"]) == ["planner"]


def test_system_prompt_differs_from_the_api_only_in_the_context_sentence():
    assert SDK_SYSTEM_PROMPT != SYSTEM_PROMPT and "CLAUDE.md" in SDK_SYSTEM_PROMPT
    removed = set(SYSTEM_PROMPT.splitlines()) - set(SDK_SYSTEM_PROMPT.splitlines())
    assert len(removed) == 1 and "<context>" in removed.pop()


def test_only_the_seven_planner_tools_can_run(tmp_path):
    tries = {"Bash": {"command": "dir"}, "Read": {"file_path": "tasks.json"}, "mcp__other__x": {}}

    def greedy(prompt, step, transcript, claude_md):
        if step == 0:
            return [tool_use(name, **args) for name, args in tries.items()] + [tool_use("list_tasks")]
        return "done"

    home = FakeHome()
    agent = SdkAgent(tmp_path, "s1", TODAY,
                     transport_factory=lambda options: FakeCLI(options, greedy, home, extra_tools=["Bash"]))
    record = agent.run_turn("try everything")
    agent.close()
    blocked = [t for t in record["tools"] if t["name"] in tries]
    assert len(blocked) == 3 and all(t["is_error"] and "Hook denied" in t["result"] for t in blocked)
    assert [t["name"] for t in record["tools"] if not t["is_error"]] == ["list_tasks"]
    assert record["init_exposed_tools"] == ["Bash"]  # information only
    # every attempt was denied, yet a tool the model could even try is a harness failure, not a warning
    assert record["tool_violations"] == sorted(tries) and record["harness_ok"] is False
    assert record["error"].startswith("harness: model invoked a tool outside the 7 planner tools")
    cli = home.transports[0]
    assert sorted(f"mcp__planner__{t['name']}" for t in cli.listed_tools) == sorted(ALLOWED)
    assert [name for event, name in cli.hook_calls if event == "PreToolUse"] == [*tries, "mcp__planner__list_tasks"]


def test_credentials_stop_the_run_before_anything_starts(tmp_path, monkeypatch, capsys):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.setenv(name, "x")
        started = []
        with pytest.raises(SystemExit) as stop:
            sdk_main.main(["--scenario", str(ROOT / "scenario.json"), "--out", str(tmp_path / "o.json")],
                          transport_factory=lambda options: started.append(options))
        assert stop.value.code == 2 and not started and not (tmp_path / "o.json").exists()
        assert f"Remove-Item Env:{name}" in capsys.readouterr().err
        monkeypatch.delenv(name)
    assert credential_problem({}) is None


# ================= the whole scenario through the real SDK client

def test_full_scenario_passes_all_checks(tmp_path):
    results, on_disk, _ = run(tmp_path)
    assert on_disk == json.loads(json.dumps(results, ensure_ascii=False))
    assert [c["id"] for c in results["checks"] if not c["pass"]] == []
    assert results["checks_passed"] == "8/8" and results["resume_check"]["passed"] == "2/2"


def test_session_two_is_a_new_instance_that_reads_memory_from_disk(tmp_path, monkeypatch):
    instances = []
    original = SdkAgent.__init__

    def track(self, *args, **kwargs):
        original(self, *args, **kwargs)
        instances.append((self.session_name, self.resumed, self.sdk_session_id))

    monkeypatch.setattr(SdkAgent, "__init__", track)
    results, _, home = run(tmp_path)
    assert [(n, r) for n, r, _ in instances] == [("s1", False), ("s2", False), ("s1", True)]
    s1, s2, resumed = (i[2] for i in instances)
    assert s1 != s2 and resumed == s1
    assert not any("סילבוסים" in line for line in home.sessions[s2]["transcript"])  # new conversation
    t4 = next(t for t in results["turns"] if t["turn"] == "t4")
    assert t4["tools"] == [] and "08:00-12:00" in t4["text"]  # answered from CLAUDE.md alone
    assert "study_hours" in t4["context_memory_keys"]


def test_memory_saved_mid_session_comes_back_at_once_and_on_disk(tmp_path):
    results, _, _ = run(tmp_path)
    t6 = next(t for t in results["turns"] if t["turn"] == "t6")
    saved = next(t for t in t6["tools"] if t["name"] == "save_memory")
    assert "memory now:" in saved["result"] and "18:00-22:00" in saved["result"]
    claude_md = (tmp_path / "data" / "CLAUDE.md").read_text(encoding="utf-8")
    assert "18:00-22:00" in claude_md and "2026-12-30 (Wednesday)" in claude_md


def test_resume_continues_the_saved_session_id(tmp_path):
    results, _, home = run(tmp_path)
    sessions = json.loads((tmp_path / "data" / "sessions.json").read_text(encoding="utf-8"))
    resumed = home.transports[-1]
    assert resumed.options.resume == sessions["s1"]["sdk_session_id"] and resumed.options.session_id is None
    turn = results["resume_check"]["turn"]
    assert turn["resumed_same_session"] is True and "סילבוסים" in turn["text"]
    # the CLI restores the session's earlier spend; the turn must count only its own
    s1_cost = sum(t["cost_usd"] for t in results["turns"] if t["session"] == "s1")
    assert 0 < turn["cost_usd"] < s1_cost


def test_per_turn_usage_is_the_difference_of_running_totals(tmp_path):
    results, _, home = run(tmp_path)
    t1 = results["turns"][0]
    assert t1["model_calls"] == t1["main_loop_calls"] == 3  # 3 API calls, sent as 18 assistant messages
    assert t1["tokens"]["input"] == 3 * 300 + 50  # main model + helper model (whole-tree accounting)
    assert set(t1["usage_by_model"]) == {"claude-opus-5-5", AUX_MODEL}
    assert t1["main_loop_tokens"]["input"] == 900  # measured, main loop only
    first_of_session = {"t1", "t4"}  # a new CLI session's first result: both readings coincide
    assert {t["usage_basis"] for t in results["turns"] if t["turn"] in first_of_session} == {"single_result"}
    assert {t["usage_basis"] for t in results["turns"] if t["turn"] not in first_of_session} == \
           {"running_total_verified"}
    last_s2 = home.sessions[[s for s in home.sessions][1]]
    s2_total = sum(sum(t[k] for k in ("input", "cache_read", "cache_write", "output"))
                   for t in last_s2["totals"].values())
    s2_turns = [t for t in results["turns"] if t["session"] == "s2"]
    assert sum(sum(t["tokens"].values()) for t in s2_turns) == s2_total


def test_results_file_matches_the_api_results_structure(tmp_path):
    sdk, _, _ = run(tmp_path / "sdk")
    api, _, _ = run_api(tmp_path / "api")
    assert set(sdk) == set(api) and set(sdk["totals"]) == set(api["totals"])
    assert sdk["model"] == api["model"] == "claude-opus-5-5" and sdk["effort"] == api["effort"] == "medium"
    assert sdk["versions"]["claude-agent-sdk"] == "0.2.200"
    common = {"session", "turn", "prompt", "text", "tools", "context_memory_keys", "model_calls", "tokens",
              "cost_usd", "cache_pct", "stop_reason", "error", "duration_s"}
    for turn in sdk["turns"]:
        assert common <= set(turn) and "calls" not in turn  # API's per-call list has no SDK equivalent
        assert common <= set(api["turns"][0])
        assert set(turn["tokens"]) == {"input", "cache_read", "cache_write", "output"}
        assert turn["model_calls"] >= 1 and turn["cost_usd"] > 0 and isinstance(turn["duration_s"], float)
    assert [c["id"] for c in sdk["checks"]] == [c["id"] for c in api["checks"]] == [f"C{i}" for i in range(1, 9)]
    assert set(sdk["loc"]) == set(api["loc"]) and set(sdk["loc"]["parts"]) == set(PARTS)
    assert sdk["loc"]["parts"]["caching"] == 0  # nothing to write: the SDK caches by itself
    assert all(sdk["loc"]["parts"][p] > 0 for p in PARTS if p != "caching")


def test_every_runtime_line_names_its_file(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("PLANNER_QUIET", raising=False)
    run(tmp_path)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines and all(line.startswith("[") and ".py] " in line for line in lines)
    sources = {line[1:line.index("]")] for line in lines}
    assert {"tools.py", "agent.py", "main.py", "runner.py", "store.py"} <= sources
    tool_lines = [line for line in lines if line.startswith("[tools.py] ") and (" ok " in line or "ERROR" in line)]
    assert len(tool_lines) == sum(len(v) if isinstance(v, list) else 0 for steps in SCRIPT.values() for v in steps) - 1


def test_every_run_starts_clean(tmp_path):
    run(tmp_path)
    results, _, _ = run(tmp_path)
    assert results["checks_passed"] == "8/8"


def test_compaction_hook_is_counted(tmp_path):
    results, _, _ = run(tmp_path, compact_on=("השבוע",))
    t3 = next(t for t in results["turns"] if t["turn"] == "t3")
    assert t3["compaction_calls"] == 1 and t3["model_calls"] == t3["main_loop_calls"] + 1
    assert results["checks_passed"] == "8/8"


def test_results_are_written_even_when_the_cli_fails(tmp_path):
    results, on_disk, _ = run(tmp_path, fail_connect=CLIConnectionError("no CLI"))
    assert len(results["turns"]) == 7 and on_disk["checks_passed"] != "8/8"
    assert all(t["error"] and t["error"].startswith("SDK error") for t in results["turns"])


# ================= usage: raw values kept, the per-turn reading tested against usage

def test_raw_results_are_kept_so_usage_can_be_recomputed(tmp_path):
    results, _, _ = run(tmp_path)
    s1 = [t for t in results["turns"] if t["session"] == "s1"]
    assert all(t["sdk_result"]["model_usage"] and t["sdk_result"]["total_cost_usd"] for t in s1)
    assert sum(t["cost_usd"] for t in s1) == pytest.approx(s1[-1]["sdk_result"]["total_cost_usd"])
    assert all(t["cost_source"] == "Claude Code total_cost_usd" for t in results["turns"])


def test_per_turn_totals_are_detected_not_assumed(tmp_path):
    running, _, _ = run(tmp_path / "a")
    per_turn, _, _ = run(tmp_path / "b", totals="per_turn")
    assert {t["usage_basis"] for t in per_turn["turns"] if t["turn"] not in ("t1", "t4")} == {"per_turn_verified"}
    for a, b in zip(running["turns"], per_turn["turns"]):
        assert a["tokens"] == b["tokens"] and a["cost_usd"] == pytest.approx(b["cost_usd"])


def test_usage_that_fits_no_reading_is_marked_unverified(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("PLANNER_QUIET", raising=False)
    results, _, _ = run(tmp_path, usage_off=True)
    assert {t["usage_basis"] for t in results["turns"] if t["turn"] not in ("t1", "t4")} == {"unverified"}
    assert "could not be verified" in capsys.readouterr().out


def test_cli_start_up_is_timed_apart_from_the_turns(tmp_path):
    results, _, _ = run(tmp_path)
    firsts = {"t1", "t4"}
    for turn in results["turns"]:
        assert turn["cli_startup_in_duration"] is False
        assert (turn["cli_startup_s"] >= 0) if turn["turn"] in firsts else turn["cli_startup_s"] == 0.0
    assert results["resume_check"]["turn"]["cli_startup_in_duration"] is False


# ================= regressions: the CLI fails mid-turn

def _after_failure(results, home, failed_turn="t2"):
    turns = {t["turn"]: t for t in results["turns"]}
    failed = turns[failed_turn]
    assert len(results["turns"]) == 7
    assert [t["name"] for t in failed["tools"]] == ["save_memory", "save_memory"]  # what ran is kept
    assert failed["model_calls"] == 1 and failed["usage_basis"] == "no_result" and failed["cost_usd"] == 0.0
    nxt = turns["t3"]  # the next turn restarts the CLI on the SAME conversation and works
    assert nxt["error"] is None and nxt["cli_startup_in_duration"] is True and nxt["cli_startup_s"] >= 0
    s1 = home.transports[0].session_id
    assert home.transports[1].options.resume == s1 and home.transports[1].options.session_id is None
    assert results["checks_passed"] == "8/8" and results["resume_check"]["passed"] == "2/2"
    return failed


def test_cli_that_ends_the_turn_without_a_result_is_a_failed_turn(tmp_path):
    results, on_disk, home = run(tmp_path, end_on="בבקרים")
    failed = _after_failure(results, home)
    assert failed["error"] == "SDK error: the CLI ended the turn without a ResultMessage"
    assert on_disk["checks_passed"] == "8/8"  # the results file is written and valid


def test_cli_that_crashes_mid_turn_is_a_failed_turn(tmp_path):
    results, _, home = run(tmp_path, crash_on="בבקרים")
    failed = _after_failure(results, home)
    assert failed["error"].startswith("SDK error: ProcessError")


def test_cli_that_stops_answering_times_out(tmp_path):
    results, _, home = run(tmp_path, hang_on="בבקרים", extra_args=("--turn-timeout", "2"))
    failed = _after_failure(results, home)
    assert failed["error"].startswith("SDK error: TimeoutError: no ResultMessage within 2.0s")
    assert failed["duration_s"] < 10


# ================= CLAUDE.md is verified with get_context_usage(), not assumed

def test_claude_md_load_is_verified_and_reported(tmp_path):
    results, _, home = run(tmp_path)
    turns = results["turns"] + [results["resume_check"]["turn"]]
    assert all(t["claude_md_loaded"] and t["claude_md_place"] == "CLAUDE.md" and t["harness_ok"] for t in turns)
    assert "study_hours" in next(t for t in turns if t["turn"] == "t4")["context_memory_keys"]
    assert len(home.transports) == 3  # one CLI per instance: no restart was needed
    assert sdk_main.harness_problems(results) == []


def test_claude_md_falls_back_to_the_dot_claude_place(tmp_path):
    results, _, home = run(tmp_path, md_places=(".claude/CLAUDE.md",))
    assert results["checks_passed"] == "8/8" and results["resume_check"]["passed"] == "2/2"
    assert {t["claude_md_place"] for t in results["turns"]} == {".claude/CLAUDE.md"}
    assert all(t["claude_md_loaded"] for t in results["turns"])
    data = tmp_path / "data"
    assert (data / ".claude" / "CLAUDE.md").exists() and not (data / "CLAUDE.md").exists()  # never two copies
    first, restarted = home.transports[0], home.transports[1]
    assert first.session_id != restarted.session_id  # stopped before any turn: a fresh id, nothing reused
    assert not home.sessions.get(first.session_id)


def test_memory_not_loaded_is_reported_not_faked(tmp_path):
    results, _, _ = run(tmp_path, md_places=())
    turns = results["turns"]
    assert all(t["claude_md_loaded"] is False and t["context_memory_keys"] == [] for t in turns)
    assert all(not t["harness_ok"] and "CLAUDE.md was not loaded" in t["harness_problems"][0] for t in turns)
    c4 = next(c for c in results["checks"] if c["id"] == "C4")
    assert c4["pass"] is False  # the scripted t4 answers only from CLAUDE.md: no false pass via context keys
    assert sdk_main.harness_problems(results)


# ================= tools the model can really invoke

def test_advisor_is_disabled_and_planner_tools_still_work(tmp_path):
    results, _, home = run(tmp_path, server_tools=["advisor"])
    assert all(cli.env.get("CLAUDE_CODE_DISABLE_ADVISOR_TOOL") == "1" for cli in home.transports)
    assert results["checks_passed"] == "8/8"
    assert all(t["invoked_tools"] == [f"mcp__planner__{x['name']}" for x in t["tools"]] for t in results["turns"])
    assert all(t["tool_violations"] == [] for t in results["turns"])


def test_a_server_tool_call_fails_the_turn(tmp_path):
    def without_env(options):
        return FakeCLI(dataclasses.replace(options, env={}), good_model, home, server_tools=["advisor"])
    home = FakeHome()
    agent = SdkAgent(tmp_path, "s1", TODAY, transport_factory=without_env)
    record = agent.run_turn("תקרא את הסילבוסים")
    agent.close()
    assert "server:advisor" in record["invoked_tools"] and record["tool_violations"] == ["server:advisor"]
    assert record["harness_ok"] is False and record["error"].startswith("harness:")


def test_internal_placeholder_is_recorded_but_not_a_violation(tmp_path):
    def model(prompt, step, transcript, claude_md):
        return [tool_use("DeferredToolPlaceholder")] if step == 0 else "done"
    home = FakeHome()
    agent = SdkAgent(tmp_path, "s1", TODAY, transport_factory=lambda o: FakeCLI(o, model, home))
    record = agent.run_turn("hi")
    agent.close()
    assert record["internal_tool_calls"] == ["DeferredToolPlaceholder"] and record["tool_violations"] == []
    assert record["harness_ok"] is True and record["error"] is None
    assert record["tools"][0]["is_error"]  # the hook still denied it: it does nothing
