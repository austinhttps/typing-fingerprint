"""Unit and integration tests for public launch features: seed profiles, validation, and export/import."""

import pytest
from fastapi.testclient import TestClient

from src.server.app import app, storage


@pytest.fixture
def client():
    return TestClient(app)


def test_seed_default_profiles():
    profiles = storage.list_profiles()
    assert "demo_natural" in profiles
    assert "demo_burst" in profiles

    prof = storage.get_profile("demo_natural")
    assert prof is not None
    assert prof["threshold"] == 0.75
    assert prof["sample_count"] == 50


def test_enrollment_validation_invalid_username(client):
    res = client.post("/api/enroll", json={
        "username": "a",  # too short
        "events": [{"type": "keydown", "key": "a", "code": "KeyA", "timestamp": 100.0}] * 20
    })
    assert res.status_code == 422


def test_enrollment_validation_special_characters(client):
    res = client.post("/api/enroll", json={
        "username": "user!@#$%",
        "events": [{"type": "keydown", "key": "a", "code": "KeyA", "timestamp": 100.0}] * 20
    })
    assert res.status_code == 422


def test_enrollment_validation_too_few_events(client):
    res = client.post("/api/enroll", json={
        "username": "valid_user",
        "events": [{"type": "keydown", "key": "a", "code": "KeyA", "timestamp": 100.0}] * 5
    })
    assert res.status_code == 422


def test_export_and_import_profiles(client):
    # Test export
    export_res = client.get("/api/profiles/export")
    assert export_res.status_code == 200
    data = export_res.json()
    assert "profiles" in data
    assert len(data["profiles"]) >= 2

    # Test import
    import_payload = {
        "profiles": [
            {
                "username": "imported_test_user",
                "sample_count": 45,
                "threshold": 0.76,
                "baseline_stats": {"mean_hold": 65.0, "mean_flight": 50.0},
                "embedding_centroid": [0.1] * 64
            }
        ]
    }
    import_res = client.post("/api/profiles/import", json=import_payload)
    assert import_res.status_code == 200
    assert import_res.json()["count"] == 1

    # Verify profile exists
    check_prof = storage.get_profile("imported_test_user")
    assert check_prof is not None
    assert check_prof["username"] == "imported_test_user"

    # Clean up
    storage.delete_profile("imported_test_user")
