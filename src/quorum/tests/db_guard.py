"""Shared guard for the DB-gated integration tests.

These tests delete and re-insert corpus rows in their fixtures, so running them
against a database that holds a real corpus would wipe it. (This is not
hypothetical: pointing DATABASE_URL at the live deploy database and running the
full suite once truncated the production corpus.) The guard refuses to run when
the target database already contains documents, unless QUORUM_TEST_DB=1 marks it
as a throwaway test database. A fresh CI database (zero documents) passes without
the flag; a populated database is protected.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from quorum.db.models import Document


def guard_test_db(session: Session) -> None:
    """Skip the calling test unless the database is empty or explicitly opted in."""
    count = session.scalar(select(func.count()).select_from(Document)) or 0
    if count and os.environ.get("QUORUM_TEST_DB") != "1":
        pytest.skip(
            f"refusing to mutate a database that already holds {count} documents; "
            "set QUORUM_TEST_DB=1 only if this is a throwaway test database"
        )
