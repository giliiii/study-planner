"""Offline tests for API/harness/*: one section per file. FakeClient only, no key, no network."""
import json

import pytest

from API.harness import caching, compaction, context, loop, tools
from API.harness.history import History
from API.harness.memory import Memory
from API.harness.tokens import TurnUsage, cost
from shared.prompts import SYSTEM_PROMPT
from shared.schemas import TOOL_NAMES
from tests.conftest import TODAY
from tests.fake_client import FakeClient, message, plain, text, thinking, tool_use


@pytest.fixture
def history(tmp_path):
    return History(tmp_path / "history", "s1")


def file_lines(history):
    return history.path.read_text(encoding="utf-8").splitlines()


# ================= tools.py =================

def test_tools_definitions_are_the_shared_schemas_in_fixed_order():
    assert [t["name"] for t in tools.definitions()] == TOOL_NAMES
    assert tools.definitions() == tools.definitions()


def test_dispatch_ok_writes_state(planner, store):
    text_out, is_error = tools.dispatch(planner, "add_task",
                                        {"title": "HW1", "course": "calculus", "due": "2027-01-04", "hours": 3})
    assert not is_error and text_out.startswith("added T1|")
    assert store.read("tasks.json")[0]["title"] == "HW1"


@pytest.mark.parametrize("name, args, fragment", [
    ("no_such_tool", {}, "unknown tool"),
    ("add_task", {"title": "x"}, "missing"),
    ("complete_task", {"task_id": "T1", "extra": 1}, "unknown extra"),
    ("complete_task", {"task_id": "T99"}, "no task"),          # ToolError from shared.domain
    ("read_syllabus", {"course": "../secrets"}, "bad course"),
    ("list_tasks", "not a dict", "JSON object"),
])
def test_dispatch_errors_go_back_as_is_error(planner, name, args, fragment):
    text_out, is_error = tools.dispatch(planner, name, args)
    assert is_error and fragment in text_out


def test_dispatch_survives_a_crashing_tool(planner, monkeypatch):
    monkeypatch.setattr(planner, "list_tasks", lambda **kw: 1 / 0)
    text_out, is_error = tools.dispatch(planner, "list_tasks", {})
    assert is_error and text_out == "internal error in list_tasks: ZeroDivisionError"


def test_dispatch_caps_tool_output(planner, monkeypatch):
    monkeypatch.setattr(planner, "list_tasks", lambda **kw: "x" * 10_000)
    text_out, _ = tools.dispatch(planner, "list_tasks", {})
    assert len(text_out) <= 1500 and "[cut" in text_out


def test_run_all_keeps_ids_and_marks_errors(planner):
    a, b = tool_use("read_syllabus", course="calculus"), tool_use("complete_task", task_id="T9")
    results, trace = tools.run_all(planner, [a, b])
    assert [r["tool_use_id"] for r in results] == [a["id"], b["id"]]
    assert "is_error" not in results[0] and results[1]["is_error"] is True
    assert [t["is_error"] for t in trace] == [False, True]


# ================= history.py =================

def test_history_is_append_only_and_resumes(tmp_path, history):
    history.append("user", [text("hi")])
    history.append("assistant", [thinking(), text("hello")])
    before = file_lines(history)
    history.append("user", [text("again")])
    assert file_lines(history)[:2] == before

    resumed = History(tmp_path / "history", "s1")
    assert resumed.load() == 3
    assert resumed.messages == history.messages
    assert resumed.messages[1]["content"][0] == thinking()  # thinking block kept byte for byte


def test_history_compaction_adds_a_line_and_restarts_context(tmp_path, history):
    for i in range(3):
        history.append("user", [text(f"m{i}")])
    before = file_lines(history)
    history.compact("SUMMARY")
    lines = file_lines(history)
    assert lines[:3] == before and json.loads(lines[3]) == {"kind": "compaction", "summary": "SUMMARY",
                                                             "replaced_messages": 3}
    assert history.messages == [] and history.take_summary() == "SUMMARY" and history.take_summary() is None

    resumed = History(tmp_path / "history", "s1")
    resumed.load()
    assert resumed.messages == [] and resumed.summary == "SUMMARY"


def test_history_only_grew(tmp_path, history):
    history.append("user", [text("hi")])
    resumed = History(tmp_path / "history", "s1")
    resumed.load()
    assert not resumed.only_grew()
    resumed.append("user", [text("more")])
    assert resumed.only_grew()


def test_sessions_get_separate_files(tmp_path):
    History(tmp_path, "s1").append("user", [text("a")])
    History(tmp_path, "s2").append("user", [text("b")])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s1.jsonl", "s2.jsonl"]
    assert History(tmp_path, "s2").load() == 1


# ================= memory.py =================

def test_memory_digest_shows_rules_always_and_facts_only_when_relevant(planner, store):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    planner.save_memory("dropped_courses", "physics", "decision")
    planner.save_memory("exam_room", "calculus exam in room 204", "fact")
    memory = Memory(store)

    lines, keys = memory.digest("plan my week")
    assert keys == ["dropped_courses", "study_hours"]
    lines, keys = memory.digest("where is the calculus exam room?")
    assert keys == ["dropped_courses", "study_hours", "exam_room"]


def test_memory_digest_is_capped(planner, store):
    for i in range(20):
        planner.save_memory(f"pref_{i:02d}", "y" * 150, "preference")
    lines, keys = Memory(store).digest("anything")
    assert len(keys) < 20 and sum(len(line) for line in lines) <= 600


def test_memory_survives_a_new_instance(planner, store, new_planner):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    fresh = new_planner()
    _, keys = Memory(fresh.store).digest("hi")
    assert keys == ["study_hours"]


# ================= context.py =================

def test_turn_message_puts_dynamic_context_in_the_user_message(planner, store):
    planner.save_memory("study_hours", "08:00-12:00", "preference")
    for i in range(12):
        planner.add_task(f"Task {i}", "calculus", "2027-01-05", 1)
    blocks, keys = context.turn_message("plan my week", TODAY, Memory(store), planner)
    ctx = blocks[0]["text"]
    assert ctx.startswith("<context>") and "2026-12-30 (Wednesday)" in ctx and "study_hours" in ctx
    assert "12 open tasks" in ctx and "Task 3" not in ctx  # a count, not the list
    assert blocks[-1] == text("plan my week") and keys == ["study_hours"]


def test_turn_message_carries_a_pending_summary(planner, store):
    blocks, _ = context.turn_message("hi", TODAY, Memory(store), planner, summary="OLD")
    assert blocks[0]["text"].startswith("<earlier_conversation_summary>") and "OLD" in blocks[0]["text"]


def test_request_is_static_except_messages():
    a, b = context.request([{"role": "user", "content": "x"}]), context.request([])
    assert a["system"] == b["system"] == SYSTEM_PROMPT and a["tools"] == b["tools"]
    assert a["model"] == "claude-opus-5-5" and a["output_config"] == {"effort": "medium"}
    assert "thinking" not in a and "tool_choice" not in a and "2026" not in a["system"]


# ================= caching.py =================

def test_caching_adds_three_breakpoints_without_touching_history():
    messages = [{"role": "user", "content": [text("a")]}, {"role": "assistant", "content": [text("b")]},
                {"role": "user", "content": [text("c"), text("d")]}]
    original = json.dumps(messages)
    req = caching.apply(context.request(messages))
    assert caching.count_breakpoints(req) == 3
    assert "cache_control" in req["tools"][-1] and "cache_control" in req["system"][0]
    assert "cache_control" in req["messages"][-1]["content"][-1]
    assert "cache_control" not in req["messages"][-1]["content"][0]
    assert json.dumps(messages) == original  # stored history unchanged
    assert all("cache_control" not in t for t in context.request([])["tools"])


def test_cached_prefix_is_long_enough_to_cache():
    """tools + system must pass Opus 5.5's 512-token minimum, or nothing is cached (no error)."""
    req = context.request([])
    chars = len(json.dumps(req["tools"])) + len(req["system"])
    assert chars / 4 > caching.MIN_CACHEABLE_TOKENS * 1.5  # ~4 chars per token, with margin


# ================= tokens.py =================

def test_cost_uses_the_price_table():
    # 1M of each at $4 / $0.20 / $5 / $20
    assert cost({"input": 1_000_000, "cache_read": 1_000_000, "cache_write": 1_000_000,
                 "output": 1_000_000}) == 29.2


def test_turn_usage_adds_calls_and_handles_missing_cache_fields():
    usage = TurnUsage()
    usage.add(message(usage={"input_tokens": 1000, "output_tokens": 100,
                             "cache_read_input_tokens": 3000, "cache_creation_input_tokens": 500}).usage)
    usage.add(message(usage={"input_tokens": 200, "output_tokens": 50,
                             "cache_read_input_tokens": None, "cache_creation_input_tokens": None}).usage)
    assert usage.tokens() == {"input": 1200, "cache_read": 3000, "cache_write": 500, "output": 150}
    assert usage.model_calls == 2 and usage.prompt_tokens == 200
    assert usage.cache_pct() == round(100 * 3000 / 4700, 1)
    assert usage.cost_usd() == cost(usage.tokens())


# ================= compaction.py =================

def test_needs_compaction_threshold():
    assert not compaction.needs_compaction(100, 100) and compaction.needs_compaction(101, 100)


def test_compact_summarizes_and_keeps_the_file(history):
    history.append("user", [text("read the syllabi")])
    history.append("assistant", [thinking(), text("done")])
    client = FakeClient([message(text("<summary>user asked for syllabi; done</summary>"))])
    usage = TurnUsage()
    summary = compaction.compact(client, history, usage)

    req = client.requests[0]
    assert summary == "user asked for syllabi; done" and usage.model_calls == 1
    assert req["tool_choice"] == {"type": "none"} and req["system"][0]["text"] == SYSTEM_PROMPT
    assert plain(req["messages"][-1]["content"])[0]["text"] == compaction.SUMMARY_PROMPT
    assert req["messages"][1]["content"][0] == thinking()  # sent unchanged
    assert history.messages == [] and len(file_lines(history)) == 3


def test_compact_without_a_usable_summary_changes_nothing(history):
    history.append("user", [text("x")])
    client = FakeClient([message(stop="refusal")])
    assert compaction.compact(client, history, TurnUsage()) == ""
    assert len(history.messages) == 1 and history.summary is None


# ================= loop.py =================

def test_loop_returns_all_tool_results_in_one_message(planner, history, store):
    first = message(thinking("sig-A"), tool_use("read_syllabus", course="calculus"),
                    tool_use("add_task", title="HW1", course="calculus", due="2027-01-04", hours=3), stop="tool_use")
    client = FakeClient([first, message(text("done"))])
    result = loop.run(client, planner, history, TurnUsage(), [text("go")])

    assert len(client.requests) == 2 and result.text == "done" and result.stop_reason == "end_turn"
    second = client.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    results = second[2]["content"]
    assert [b["type"] for b in results] == ["tool_result", "tool_result"]
    assert [b["tool_use_id"] for b in results] == [b["id"] for b in first.model_dump()["content"][1:]]
    assert plain(second[1]["content"])[0] == thinking("sig-A")  # thinking passed back as returned
    assert [t["name"] for t in result.tools] == ["read_syllabus", "add_task"]
    assert len(store.read("tasks.json")) == 1


def test_loop_requests_are_append_only(planner, history):
    client = FakeClient([message(tool_use("list_tasks"), stop="tool_use"),
                         message(tool_use("list_tasks"), stop="tool_use"), message(text("ok"))])
    loop.run(client, planner, history, TurnUsage(), [text("go")])
    sent = [[(m["role"], plain(m["content"])) for m in r["messages"]] for r in client.requests]
    for earlier, later in zip(sent, sent[1:]):
        assert later[:len(earlier)] == earlier


def test_loop_sends_errors_to_the_model_and_continues(planner, history):
    client = FakeClient([message(tool_use("complete_task", task_id="T404"), stop="tool_use"),
                         message(text("that task does not exist"))])
    result = loop.run(client, planner, history, TurnUsage(), [text("go")])
    tool_result = client.requests[1]["messages"][-1]["content"][0]
    assert tool_result["is_error"] is True and "no task" in tool_result["content"]
    assert result.error is None and result.tools[0]["is_error"]


def test_loop_handles_refusal(planner, history):
    client = FakeClient([message(stop="refusal", stop_details={"type": "refusal", "category": "cyber",
                                                               "explanation": None})])
    result = loop.run(client, planner, history, TurnUsage(), [text("go")])
    assert result.error == "refusal (cyber)" and result.text == ""


def test_loop_answers_a_cut_off_tool_use(planner, history, store):
    client = FakeClient([message(tool_use("add_task", title="X", course="calculus", due="2027-01-01", hours=1),
                                 stop="max_tokens")])
    result = loop.run(client, planner, history, TurnUsage(), [text("go")])
    assert result.error == "max_tokens reached" and store.read("tasks.json") == []
    last = history.messages[-1]
    assert last["role"] == "user" and last["content"][0]["is_error"] is True


def test_loop_stops_at_the_call_limit(planner, history, monkeypatch):
    monkeypatch.setattr(loop, "MAX_MODEL_CALLS", 3)
    client = FakeClient(lambda req: message(tool_use("list_tasks"), stop="tool_use"))
    result = loop.run(client, planner, history, TurnUsage(), [text("go")])
    assert len(client.requests) == 3 and "stopped after 3" in result.error


# ================= regressions found in the completeness review =================

def _connection_error():
    import anthropic
    import httpx2
    return anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))


def test_caching_never_marks_a_thinking_or_empty_text_block():
    """The API rejects cache_control on thinking blocks; empty text blocks cannot be cached either."""
    messages = [{"role": "user", "content": [text("a")]},
                {"role": "assistant", "content": [text("partial"), thinking(), text("")]}]
    req = caching.apply(context.request(messages))
    marked = [b for b in req["messages"][-1]["content"] if "cache_control" in b]
    assert marked == [{**text("partial"), "cache_control": {"type": "ephemeral"}}]

    only_thinking = [{"role": "user", "content": [text("a")]}, {"role": "assistant", "content": [thinking()]}]
    req = caching.apply(context.request(only_thinking))
    assert caching.count_breakpoints(req) == 2  # tools + system only


def test_pause_turn_continues_without_marking_thinking(planner, history):
    client = FakeClient([message(thinking(), stop="pause_turn"), message(text("done"))])
    result = loop.run(client, planner, history, TurnUsage(), [text("go")])
    assert result.text == "done"
    assert all("cache_control" not in b for b in client.requests[1]["messages"][-1]["content"])


def test_empty_response_is_not_stored_as_an_empty_message(planner, history):
    """An assistant message with no content would make every later request invalid."""
    client = FakeClient([message(stop="refusal"), message(text("ok"))])
    loop.run(client, planner, history, TurnUsage(), [text("first")])
    loop.run(client, planner, history, TurnUsage(), [text("second")])
    assert all(m["content"] for m in client.requests[1]["messages"])
    assert all(m["content"] for m in history.messages)


def test_api_error_ends_the_turn_not_the_run(planner, history):
    def fail(request):
        raise _connection_error()
    usage = TurnUsage()
    result = loop.run(FakeClient(fail), planner, history, usage, [text("go")])
    assert result.error.startswith("API error: APIConnectionError") and usage.model_calls == 0
    ok = loop.run(FakeClient([message(text("back"))]), planner, history, TurnUsage(), [text("again")])
    assert ok.text == "back" and ok.error is None


def test_failed_summary_call_keeps_the_conversation(history):
    history.append("user", [text("x")])
    history.append("assistant", [text("y")])

    def fail(request):
        raise _connection_error()
    assert compaction.compact(FakeClient(fail), history, TurnUsage()) == ""
    assert len(history.messages) == 2 and history.summary is None
