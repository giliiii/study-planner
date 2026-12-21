"""Settings shared by the API and SDK versions (same model, same effort, same prices)."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = PROJECT_ROOT / "data_fixtures"
SYLLABUS_DIR = FIXTURES_DIR / "syllabus"
DATA_DIR = PROJECT_ROOT / "data"

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 16000

# USD per 1M tokens, Claude Opus 5.5 (cache write = 5-minute TTL, 1.25x input).
PRICES_PER_MTOK = {
    "input": 4.00,
    "output": 20.00,
    "cache_read": 0.20,
    "cache_write": 5.00,
}

# Token optimization: hard caps on what a tool may send back to the model.
TOOL_RESULT_MAX_CHARS = 1500
LIST_DEFAULT_LIMIT = 10
RECALL_DEFAULT_LIMIT = 5

# The memory key the scheduler checks for conflicts.
STUDY_HOURS_KEY = "study_hours"
