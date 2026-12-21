"""Shared test fixtures: a temporary data directory and a planner on top of it. No network, no key."""
import os
from datetime import date

import pytest

from shared.config import SYLLABUS_DIR
from shared.domain import Planner
from shared.store import Store

os.environ["PLANNER_QUIET"] = "1"

TODAY = date(2026, 12, 30)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


@pytest.fixture
def planner(store):
    return Planner(store, syllabus_dir=SYLLABUS_DIR, today=TODAY)


@pytest.fixture
def new_planner(store):
    """A factory for a fresh Planner instance on the same data directory (like a new session)."""
    def make():
        return Planner(Store(store.data_dir), syllabus_dir=SYLLABUS_DIR, today=TODAY)
    return make
