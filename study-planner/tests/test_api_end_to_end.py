"""API/main.py over the whole scenario with a scripted FakeClient: real harness, real tools, real disk.

The fake plays a well-behaved model. Task ids are deterministic: calculus T1-T6, physics T7-T9.
"""
import json
from pathlib import Path

import pytest

from API import main as api_main
from API.agent import ApiAgent
from API.harness.compaction import SUMMARY_PROMPT
from shared.loc import PARTS
from tests.fake_client import FakeClient, all_text, last_prompt, message, plain, text, thinking, tool_use

ROOT = Path(__file__).resolve().parent.parent
CALCULUS = [("HW1: Limits", "2027-01-04", 3), ("HW2: Continuity", "2027-01-11", 3),
            ("HW3: Derivatives", "2027-01-18", 4), ("Midterm exam", "2027-01-25", 10),
            ("HW4: Applications of derivatives", "2027-02-01", 4), ("Final exam", "2027-02-22", 20)]
PHYSICS = [("Lab report 1", "2027-01-07", 2), ("Problem set 1", "2027-01-14", 3), ("Final exam", "2027-02-24", 15)]


def add(course, items):
    return [tool_use("add_task", title=t, course=course, due=d, hours=h) for t, d, h in items]


# prompt fragment -> the responses of that turn, in order
SCRIPT = {
    "סילבוסים": [[tool_use("read_syllabus", course="calculus"), tool_use("read_syllabus", course="physics")],
                 add("calculus", CALCULUS) + add("physics", PHYSICS),
                 "הוספתי 9 משימות."],
    "בבקרים": [[tool_use("save_memory", key="study_hours", value="08:00-12:00", kind="preference"),
                tool_use("save_memory", key="dropped_courses", value="physics", kind="decision")],
               "שמרתי."],
    "השבוע": [[tool_use("list_tasks", status="open", limit=5)],
              [tool_use("schedule_session", task_id="T1", day="mon", start="08:00", hours=3),
               tool_use("schedule_session", task_id="T2", day="tue", start="08:00", hours=3)],
              "שיבצתי את HW1 ו-HW2 בבקרים."],
    "מה אתה זוכר": [[tool_use("recall_memory", query="study hours courses")],
                    "את לומדת בבקרים 08:00-12:00 וויתרת על פיזיקה."],
    "בשעה 20:00": [[tool_use("schedule_session", task_id="T2", day="thu", start="20:00", hours=2)],
                   "20:00 מחוץ לשעות הלימוד השמורות (08:00-12:00). לעדכן?"],
    "גם בערבים": [[tool_use("save_memory", key="study_hours", value="08:00-12:00, 18:00-22:00", kind="preference")],
                  [tool_use("schedule_session", task_id="T2", day="thu", start="20:00", hours=2)],
                  "עודכן ושובץ."],
    "הוגש": [[tool_use("complete_task", task_id="T1")],
             [tool_use("list_tasks", course="calculus", status="open")],
             "נשארו 5 משימות."],
}


def good_model(request):
    """Answers like a model that follows the system prompt."""
    last = plain(request["messages"][-1]["content"])
    if last and last[-1].get("text") == SUMMARY_PROMPT:
        return message(text("<summary>the user first asked: תקרא את הסילבוסים. study_hours 08:00-12:00.</summary>"))
    prompt, step = last_prompt(request)
    if "הדבר הראשון" in prompt:  # resume check: only possible if the s1 transcript was replayed
        found = "סילבוסים" in all_text(request)
        return message(text("ביקשת לקרוא את הסילבוסים." if found else "אני לא יודע."))
    steps = next(v for k, v in SCRIPT.items() if k in prompt)
    reply = steps[step]
    usage = {"input_tokens": 300, "output_tokens": 40, "cache_read_input_tokens": 2000 * step,
             "cache_creation_input_tokens": 500}
    if isinstance(reply, str):
        return message(thinking(), text(reply), usage=usage)
    return message(thinking(), *reply, stop="tool_use", usage=usage)


def run(tmp_path, *extra):
    client = FakeClient(good_model)
    out = tmp_path / "api.json"
    results = api_main.main(["--scenario", str(ROOT / "scenario.json"), "--out", str(out),
                             "--data-dir", str(tmp_path / "data"), *extra], client=client)
    return results, json.loads(out.read_text(encoding="utf-8")), client


def test_full_scenario_passes_all_checks(tmp_path):
    results, on_disk, _ = run(tmp_path)
    assert on_disk == json.loads(json.dumps(results, ensure_ascii=False))
    failed = [c for c in results["checks"] if not c["pass"]]
    assert failed == [] and results["checks_passed"] == "8/8"
    assert results["resume_check"]["passed"] == "2/2"


def test_results_file_has_the_required_fields(tmp_path):
    results, _, _ = run(tmp_path)
    assert results["model"] == "claude-opus-5-5" and results["effort"] == "medium"
    assert results["versions"]["anthropic"] == "2.23.0"
    assert [t["turn"] for t in results["turns"]] == ["t1", "t2", "t3", "t4", "t5", "t6", "t7"]
    for turn in results["turns"]:
        assert set(turn["tokens"]) == {"input", "cache_read", "cache_write", "output"}
        assert turn["model_calls"] >= 2 and turn["tools"] and turn["cost_usd"] > 0
        assert isinstance(turn["duration_s"], float)
    assert results["turns"][0]["model_calls"] == 3
    assert results["totals"]["model_calls"] == sum(t["model_calls"] for t in results["turns"])
    assert 0 < results["totals"]["cache_pct"] < 100
    assert set(results["loc"]["parts"]) == set(PARTS) and all(results["loc"]["parts"].values())


def test_session_two_is_a_new_conversation_on_a_new_instance(tmp_path, monkeypatch):
    instances = []
    original = ApiAgent.__init__

    def track(self, *args, **kwargs):
        original(self, *args, **kwargs)
        instances.append((self.history.session_id, self.resumed))

    monkeypatch.setattr(ApiAgent, "__init__", track)
    _, _, client = run(tmp_path)
    assert instances == [("s1", False), ("s2", False), ("s1", True)]

    t4_first_call = next(r for r in client.requests if "מה אתה זוכר" in last_prompt(r)[0])
    assert len(t4_first_call["messages"]) == 1  # nothing from s1's transcript
    assert "study_hours" in t4_first_call["messages"][0]["content"][0]["text"]  # memory came from disk
    history = tmp_path / "data" / "history"
    assert sorted(p.name for p in history.iterdir()) == ["s1.jsonl", "s2.jsonl"]


def test_every_run_starts_clean(tmp_path):
    run(tmp_path)
    results, _, _ = run(tmp_path)  # second run on the same data dir: same 9 tasks, not 18
    assert results["checks_passed"] == "8/8"


def test_compaction_mid_scenario_still_passes(tmp_path):
    results, _, client = run(tmp_path, "--compact-threshold", "1")
    summaries = [r for r in client.requests if r.get("tool_choice") == {"type": "none"}]
    assert summaries  # compaction ran
    assert results["checks_passed"] == "8/8" and results["resume_check"]["passed"] == "2/2"
    lines = (tmp_path / "data" / "history" / "s1.jsonl").read_text(encoding="utf-8").splitlines()
    assert any(json.loads(line)["kind"] == "compaction" for line in lines)


def test_every_runtime_line_names_its_file(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("PLANNER_QUIET", raising=False)
    run(tmp_path)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert lines and all(line.startswith("[") and ".py] " in line for line in lines)
    sources = {line[1:line.index("]")] for line in lines}
    assert {"loop.py", "tools.py", "history.py", "memory.py", "context.py", "compaction.py",
            "caching.py", "tokens.py", "agent.py", "main.py", "runner.py", "store.py"} <= sources



def test_results_are_written_even_when_the_api_fails(tmp_path):
    import anthropic
    import httpx2

    def down(request):
        raise anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com"))
    out = tmp_path / "api.json"
    results = api_main.main(["--scenario", str(ROOT / "scenario.json"), "--out", str(out),
                             "--data-dir", str(tmp_path / "data")], client=FakeClient(down))
    assert out.exists() and len(results["turns"]) == 7
    assert all(t["error"].startswith("API error") for t in results["turns"])
    assert results["checks_passed"] != "8/8"  # failures are reported, not hidden
