"""Unit tests for the DB-gated destructive-fixture guard (no database needed)."""

import pytest

from quorum.tests.db_guard import guard_test_db


class _FakeSession:
    def __init__(self, count):
        self._count = count

    def scalar(self, *args, **kwargs):
        return self._count


def test_skips_when_database_holds_documents(monkeypatch):
    monkeypatch.delenv("QUORUM_TEST_DB", raising=False)
    with pytest.raises(pytest.skip.Exception):
        guard_test_db(_FakeSession(1000))


def test_allows_empty_database(monkeypatch):
    monkeypatch.delenv("QUORUM_TEST_DB", raising=False)
    guard_test_db(_FakeSession(0))  # no skip


def test_allows_explicit_opt_in_on_populated_database(monkeypatch):
    monkeypatch.setenv("QUORUM_TEST_DB", "1")
    guard_test_db(_FakeSession(1000))  # no skip
