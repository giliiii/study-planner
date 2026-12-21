"""Tool definitions (name, description, JSON Schema) - one source for both versions.

API: sent as-is in the `tools` list of messages.create.
SDK: each entry feeds @tool(name, description, input_schema).
The names match the Planner method names, so dispatch is a plain getattr.
"""

TOOL_SCHEMAS: list[dict] = [
    {
        "name": "read_syllabus",
        "description": "Read a course syllabus file from disk. Returns only dated items: title|due date|hours.",
        "input_schema": {
            "type": "object",
            "properties": {
                "course": {"type": "string", "description": "Course id, lowercase, e.g. calculus"},
            },
            "required": ["course"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_task",
        "description": "Add one study task. Adding the same title+course again returns the existing task.",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "course": {"type": "string", "description": "Course id, lowercase"},
                "due": {"type": "string", "description": "YYYY-MM-DD"},
                "hours": {"type": "number", "description": "Estimated hours of work"},
            },
            "required": ["title", "course", "due", "hours"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_tasks",
        "description": "List tasks sorted by due date. Filter instead of listing everything.",
        "input_schema": {
            "type": "object",
            "properties": {
                "course": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "done", "all"]},
                "due_before": {"type": "string", "description": "YYYY-MM-DD, exclusive"},
                "limit": {"type": "integer", "description": "Max rows, default 10"},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "complete_task",
        "description": "Mark a task as done by its id (e.g. T3).",
        "input_schema": {
            "type": "object",
            "properties": {"task_id": {"type": "string"}},
            "required": ["task_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "schedule_session",
        "description": (
            "Book a weekly study session for a task. If it falls outside the saved study_hours "
            "it returns CONFLICT and books nothing; ask the user before retrying with confirm=true."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string"},
                "day": {"type": "string", "enum": ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]},
                "start": {"type": "string", "description": "HH:MM, 24h"},
                "hours": {"type": "number"},
                "confirm": {"type": "boolean", "description": "Book despite a study_hours conflict"},
            },
            "required": ["task_id", "day", "start", "hours"],
            "additionalProperties": False,
        },
    },
    {
        "name": "save_memory",
        "description": (
            "Remember a lasting user preference, decision or fact across sessions. "
            "Saving an existing key replaces it and keeps the old value as history. "
            "Use key study_hours with value like 08:00-12:00 (comma-separate ranges)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {"type": "string", "description": "snake_case, e.g. study_hours, dropped_courses"},
                "value": {"type": "string"},
                "kind": {"type": "string", "enum": ["preference", "decision", "fact"]},
            },
            "required": ["key", "value", "kind"],
            "additionalProperties": False,
        },
    },
    {
        "name": "recall_memory",
        "description": "Look up saved memories relevant to a query (English keywords work best).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "description": "Max items, default 5"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES: list[str] = [schema["name"] for schema in TOOL_SCHEMAS]
