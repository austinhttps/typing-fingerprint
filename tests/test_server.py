"""API and WebSocket endpoint tests for Typing Fingerprint server."""

import pytest
from fastapi.testclient import TestClient
from src.server.app import app, storage


@pytest.fixture
def client(tmp_path):
    return TestClient(app)


def test_get_index(client):
    res = client.get("/")
    assert res.status_code == 200


def test_list_profiles_empty(client):
    res = client.get("/api/profiles")
    assert res.status_code == 200
    assert "profiles" in res.json()


def test_enroll_and_verify_api(client):
    events = []
    base_t = 2000.0
    sample_text = "The quick brown fox jumps over the lazy dog repeatedly"
    for i, ch in enumerate(sample_text):
        down_t = base_t + (i * 110.0)
        up_t = down_t + 70.0
        events.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": down_t})
        events.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": up_t})

    # Enroll user
    enroll_res = client.post("/api/enroll", json={
        "username": "tester",
        "events": events
    })
    assert enroll_res.status_code == 200
    data = enroll_res.json()
    assert data["status"] == "success"
    assert data["data"]["username"] == "tester"

    # Verify matching user
    verify_res = client.post("/api/verify", json={
        "username": "tester",
        "events": events[-30:]
    })
    assert verify_res.status_code == 200
    v_data = verify_res.json()
    assert v_data["match"] is True
    assert v_data["confidence"] > 50.0

    # Delete user profile cleanup
    del_res = client.delete("/api/profiles/tester")
    assert del_res.status_code == 200
