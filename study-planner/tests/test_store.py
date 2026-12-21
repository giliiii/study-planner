import json

from shared.store import MEMORY, SCHEDULE, TASKS, Store


def test_missing_files_return_defaults(store):
    assert store.read(TASKS) == []
    assert store.read(SCHEDULE) == []
    assert store.read(MEMORY) == {}


def test_write_then_read_from_new_instance(store):
    store.write(TASKS, [{"id": "T1", "title": "תרגיל 1"}])
    again = Store(store.data_dir)
    assert again.read(TASKS) == [{"id": "T1", "title": "תרגיל 1"}]
    # Hebrew is stored as text, not \u escapes, and no temp file is left behind.
    assert "תרגיל" in store.path(TASKS).read_text(encoding="utf-8")
    assert not list(store.data_dir.glob("*.tmp"))


def test_files_are_valid_json(store):
    store.write(MEMORY, {"b": 1, "a": 2})
    assert json.loads(store.path(MEMORY).read_text(encoding="utf-8")) == {"a": 2, "b": 1}


def test_snapshot_and_reset(store):
    store.write(TASKS, [{"id": "T1"}])
    assert store.snapshot() == {TASKS: [{"id": "T1"}], SCHEDULE: [], MEMORY: {}}
    store.reset()
    assert store.snapshot() == {TASKS: [], SCHEDULE: [], MEMORY: {}}
