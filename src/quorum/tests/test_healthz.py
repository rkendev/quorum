from fastapi.testclient import TestClient

from quorum.api.app import app


def test_healthz_ok():
    client = TestClient(app)
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    # Diagnostics are always present; with no database in the test env, db is
    # reported false and the live path is disabled rather than erroring.
    assert body["db"] is False
    assert body["live_enabled"] is False
    assert "remaining_budget_usd" in body
