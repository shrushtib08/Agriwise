"""
AgriWise backend test suite.

Covers: auth (register/login/logout/refresh/profile/change-password/password-reset),
soil analysis, crop recommendation, disease history, notifications,
report generation, assistant chat, and admin endpoints.

Disease inference tests are skipped when the model artifacts are missing (CI/CD without
pre-trained files should still have all other tests pass).
"""
import io
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import func, select

from app.main import initialize_database, resolve_disease_label, seed_disease_knowledge
from app.models import DiseaseKnowledge
from app.services import DISEASE_KNOWLEDGE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def register(client, email="farmer@example.com", password="SecurePass123",
             name="Test Farmer", phone="9876543210", lang="kn"):
    return client.post("/api/auth/register", json={
        "name": name,
        "email": email,
        "phone": phone,
        "password": password,
        "preferred_language": lang,
    })


def login(client, email="farmer@example.com", password="SecurePass123"):
    return client.post("/api/auth/login", json={"email": email, "password": password})


# ---------------------------------------------------------------------------
# Auth: register, login, profile
# ---------------------------------------------------------------------------

def test_register_returns_tokens(client):
    response = register(client)
    assert response.status_code == 200
    data = response.json()
    assert data["access_token"]
    assert data["refresh_token"]
    assert data["user"]["email"] == "farmer@example.com"
    assert data["user"]["role"] == "farmer"


def test_register_login_profile_and_password_change(client, registered_user):
    token = registered_user["access_token"]
    headers = auth_headers(token)

    profile = client.get("/api/auth/profile", headers=headers)
    assert profile.status_code == 200
    assert profile.json()["preferred_language"] == "kn"

    updated = client.patch("/api/auth/profile", headers=headers, json={
        "name": "Updated Farmer",
        "phone": "9123456780",
        "preferred_language": "hi",
        "location": "Belagavi",
        "farm_size": 3.5,
        "primary_crop": "Rice",
    })
    assert updated.status_code == 200
    assert updated.json()["name"] == "Updated Farmer"
    assert updated.json()["preferred_language"] == "hi"
    assert updated.json()["profile"]["location"] == "Belagavi"
    assert updated.json()["profile"]["farm_size"] == 3.5
    assert updated.json()["profile"]["primary_crop"] == "Rice"

    changed = client.post("/api/auth/change-password", headers=headers, json={
        "current_password": "SecurePass123",
        "new_password": "NewSecurePass456",
    })
    assert changed.status_code == 200

    login_resp = client.post("/api/auth/login", json={
        "email": "farmer@example.com",
        "password": "NewSecurePass456",
    })
    assert login_resp.status_code == 200
    assert login_resp.json()["refresh_token"]

    refreshed = client.post("/api/auth/refresh", json={
        "refresh_token": login_resp.json()["refresh_token"],
    })
    assert refreshed.status_code == 200
    assert refreshed.json()["access_token"]


def test_wrong_password_change_is_rejected(client, registered_user):
    response = client.post(
        "/api/auth/change-password",
        headers=auth_headers(registered_user["access_token"]),
        json={"current_password": "WrongPassword123", "new_password": "NewSecurePass456"},
    )
    assert response.status_code == 400
    assert "incorrect" in response.json()["detail"].lower()


def test_same_new_password_is_rejected(client, registered_user):
    """Cannot change password to the same value."""
    response = client.post(
        "/api/auth/change-password",
        headers=auth_headers(registered_user["access_token"]),
        json={"current_password": "SecurePass123", "new_password": "SecurePass123"},
    )
    assert response.status_code == 400
    assert "different" in response.json()["detail"].lower()


def test_profile_requires_authentication(client):
    response = client.get("/api/auth/profile")
    assert response.status_code in (401, 403)


def test_duplicate_registration_is_rejected(client, registered_user):
    response = client.post("/api/auth/register", json={
        "name": "Another Farmer",
        "email": "farmer@example.com",
        "password": "AnotherPass123",
    })
    assert response.status_code == 409


def test_login_wrong_password_rejected(client, registered_user):
    response = login(client, password="WrongPassword!")
    assert response.status_code == 401


def test_login_unknown_email_rejected(client):
    response = login(client, email="nobody@example.com")
    assert response.status_code == 401


def test_login_short_password_validation(client):
    """Pydantic min_length=8 on RegisterRequest is enforced."""
    response = client.post("/api/auth/register", json={
        "name": "Too Short",
        "email": "short@example.com",
        "password": "short",
    })
    assert response.status_code == 422


def test_register_invalid_email_rejected(client):
    response = client.post("/api/auth/register", json={
        "name": "Bad Email",
        "email": "not-an-email",
        "password": "SecurePass123",
    })
    assert response.status_code == 422


def test_logout_revokes_existing_tokens(client, registered_user):
    refresh_token = registered_user["refresh_token"]
    headers = auth_headers(registered_user["access_token"])

    logout = client.post("/api/auth/logout", headers=headers)
    assert logout.status_code == 200

    refreshed = client.post("/api/auth/refresh", json={"refresh_token": refresh_token})
    assert refreshed.status_code == 401


def test_refresh_with_invalid_token_rejected(client):
    response = client.post("/api/auth/refresh", json={"refresh_token": "a" * 20})
    assert response.status_code == 401


def test_refresh_with_access_token_rejected(client, registered_user):
    """Access tokens must not be accepted as refresh tokens."""
    response = client.post("/api/auth/refresh", json={
        "refresh_token": registered_user["access_token"],
    })
    assert response.status_code == 401


# ---------------------------------------------------------------------------
# Auth: password reset
# ---------------------------------------------------------------------------

def test_password_reset_request_and_confirm(client, registered_user):
    request = client.post("/api/auth/password-reset/request", json={"email": "farmer@example.com"})
    assert request.status_code == 200
    # In development (no SMTP) the token is returned directly
    assert request.json()["reset_token"]

    confirm = client.post("/api/auth/password-reset/confirm", json={
        "token": request.json()["reset_token"],
        "new_password": "ResetPass789",
    })
    assert confirm.status_code == 200

    login_resp = client.post("/api/auth/login", json={
        "email": "farmer@example.com",
        "password": "ResetPass789",
    })
    assert login_resp.status_code == 200


def test_password_reset_unknown_email_still_returns_200(client):
    """Must not reveal whether email exists (enumeration protection)."""
    response = client.post("/api/auth/password-reset/request", json={"email": "ghost@example.com"})
    assert response.status_code == 200
    # No reset_token key for unknown email
    assert "reset_token" not in response.json()


def test_password_reset_invalid_token_rejected(client):
    response = client.post("/api/auth/password-reset/confirm", json={
        "token": "a" * 32,
        "new_password": "NewPassword123",
    })
    assert response.status_code == 400


def test_password_reset_does_not_return_token_in_production(client, registered_user, monkeypatch):
    monkeypatch.setenv("AGRIWISE_ENV", "production")
    monkeypatch.setenv("AGRIWISE_JWT_SECRET", "test-production-secret-that-is-at-least-32-chars")

    response = client.post(
        "/api/auth/password-reset/request",
        json={"email": "farmer@example.com"},
    )

    assert response.status_code == 200
    assert "reset_token" not in response.json()


def test_startup_defaults_to_production_and_rejects_missing_secret(monkeypatch):
    monkeypatch.delenv("AGRIWISE_ENV", raising=False)
    monkeypatch.delenv("AGRIWISE_JWT_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="AGRIWISE_JWT_SECRET"):
        initialize_database()


def test_startup_rejects_invalid_environment_name(monkeypatch):
    monkeypatch.setenv("AGRIWISE_ENV", "prod")
    monkeypatch.setenv("AGRIWISE_JWT_SECRET", "test-production-secret-that-is-at-least-32-chars")

    with pytest.raises(RuntimeError, match="AGRIWISE_ENV"):
        initialize_database()


def test_startup_rejects_short_production_secret(monkeypatch):
    monkeypatch.setenv("AGRIWISE_ENV", "production")
    monkeypatch.setenv("AGRIWISE_JWT_SECRET", "too-short")

    with pytest.raises(RuntimeError, match="at least 32 characters"):
        initialize_database()


def test_password_reset_token_cannot_be_reused(client, registered_user):
    request = client.post("/api/auth/password-reset/request", json={"email": "farmer@example.com"})
    token = request.json()["reset_token"]

    client.post("/api/auth/password-reset/confirm", json={
        "token": token,
        "new_password": "ResetPass789",
    })
    # Second use of same token must fail
    second = client.post("/api/auth/password-reset/confirm", json={
        "token": token,
        "new_password": "ResetPass999",
    })
    assert second.status_code == 400


# ---------------------------------------------------------------------------
# Health endpoints
# ---------------------------------------------------------------------------

def test_health_endpoint(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "disease_model_ready" in data
    assert "crop_model_ready" in data
    assert "weather_provider" in data


def test_readiness_endpoint(client):
    response = client.get("/api/health/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


# ---------------------------------------------------------------------------
# Soil analysis
# ---------------------------------------------------------------------------

SOIL_PAYLOAD = {
    "ph": 6.5,
    "nitrogen": 45,
    "phosphorus": 35,
    "potassium": 40,
    "soil_type": "Loamy",
    "moisture": 55,
    "location": "Belagavi",
    "crop": "Tomato",
}


def test_soil_analyze_returns_assessment(client, registered_user):
    response = client.post(
        "/api/soil/analyze",
        headers=auth_headers(registered_user["access_token"]),
        json=SOIL_PAYLOAD,
    )
    assert response.status_code == 200
    data = response.json()
    assert "condition" in data
    assert "indicators" in data
    assert isinstance(data["indicators"], list)
    assert data["crop"] == "Tomato"
    assert "disclaimer" in data
    assert "id" in data


def test_soil_analyze_low_ph_flagged(client, registered_user):
    payload = {**SOIL_PAYLOAD, "ph": 4.0}
    response = client.post(
        "/api/soil/analyze",
        headers=auth_headers(registered_user["access_token"]),
        json=payload,
    )
    assert response.status_code == 200
    indicators_text = " ".join(response.json()["indicators"]).lower()
    assert "acidic" in indicators_text


def test_soil_analyze_high_moisture_flagged(client, registered_user):
    payload = {**SOIL_PAYLOAD, "moisture": 90}
    response = client.post(
        "/api/soil/analyze",
        headers=auth_headers(registered_user["access_token"]),
        json=payload,
    )
    assert response.status_code == 200
    indicators_text = " ".join(response.json()["indicators"]).lower()
    assert "waterlogg" in indicators_text or "high" in indicators_text


def test_soil_analyze_invalid_ph_rejected(client, registered_user):
    payload = {**SOIL_PAYLOAD, "ph": 20}
    response = client.post(
        "/api/soil/analyze",
        headers=auth_headers(registered_user["access_token"]),
        json=payload,
    )
    assert response.status_code == 422


def test_soil_analyze_requires_auth(client):
    response = client.post("/api/soil/analyze", json=SOIL_PAYLOAD)
    assert response.status_code in (401, 403)


def test_soil_history_returns_entries(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    client.post("/api/soil/analyze", headers=headers, json=SOIL_PAYLOAD)
    response = client.get("/api/soil/history", headers=headers)
    assert response.status_code == 200
    assert len(response.json()) >= 1


# ---------------------------------------------------------------------------
# Crop recommendation
# ---------------------------------------------------------------------------

CROP_PAYLOAD = {
    "nitrogen": 50,
    "phosphorus": 40,
    "potassium": 35,
    "temperature": 28,
    "humidity": 65,
    "ph": 6.5,
    "rainfall": 100,
}


def test_crop_recommend_returns_recommendations(client, registered_user):
    response = client.post(
        "/api/crop/recommend",
        headers=auth_headers(registered_user["access_token"]),
        json=CROP_PAYLOAD,
    )
    assert response.status_code == 200
    data = response.json()
    assert "recommendations" in data
    assert len(data["recommendations"]) >= 1
    assert "crop" in data["recommendations"][0]
    assert "disclaimer" in data
    assert "model_status" in data


def test_crop_recommend_invalid_ph_rejected(client, registered_user):
    payload = {**CROP_PAYLOAD, "ph": -1}
    response = client.post(
        "/api/crop/recommend",
        headers=auth_headers(registered_user["access_token"]),
        json=payload,
    )
    assert response.status_code == 422


def test_crop_recommend_requires_auth(client):
    response = client.post("/api/crop/recommend", json=CROP_PAYLOAD)
    assert response.status_code in (401, 403)


def test_crop_history_returns_entries(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    client.post("/api/crop/recommend", headers=headers, json=CROP_PAYLOAD)
    response = client.get("/api/crop/history", headers=headers)
    assert response.status_code == 200
    assert len(response.json()) >= 1


# ---------------------------------------------------------------------------
# Disease prediction (model-independent path tests)
# ---------------------------------------------------------------------------

def test_disease_predict_requires_auth(client):
    response = client.post(
        "/api/disease/predict",
        files={"image": ("test.png", b"fake", "image/png")},
    )
    assert response.status_code in (401, 403)


def test_disease_predict_rejects_non_image(client, registered_user):
    response = client.post(
        "/api/disease/predict",
        headers=auth_headers(registered_user["access_token"]),
        files={"image": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
    )
    assert response.status_code == 400


def test_disease_predict_rejects_oversized_image(client, registered_user):
    big_content = b"x" * (11 * 1024 * 1024)
    response = client.post(
        "/api/disease/predict",
        headers=auth_headers(registered_user["access_token"]),
        files={"image": ("big.jpg", big_content, "image/jpeg")},
    )
    assert response.status_code == 400


def test_disease_predict_model_not_ready_returns_status(client, registered_user, tmp_path, monkeypatch):
    """When model files are absent the endpoint returns model_not_ready, not an error."""
    monkeypatch.setattr("app.main.BASE_DIR", tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "uploads").mkdir()

    import cv2
    import numpy as np
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    png_bytes = buf.tobytes()

    response = client.post(
        "/api/disease/predict",
        headers=auth_headers(registered_user["access_token"]),
        files={"image": ("leaf.png", png_bytes, "image/png")},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "model_not_ready"


def test_pepper_healthy_label_resolves_knowledge():
    crop, disease, knowledge = resolve_disease_label("Pepper,_bell___healthy")

    assert crop == "Pepper"
    assert disease == "Healthy"
    assert knowledge["symptoms"] == "No major disease lesions observed."


def test_every_model_class_has_disease_knowledge():
    class_names_path = Path(__file__).resolve().parents[1] / "models" / "class_names.json"
    class_names = json.loads(class_names_path.read_text(encoding="utf-8"))

    for label in class_names:
        crop, disease, knowledge = resolve_disease_label(label)
        assert crop, label
        assert disease, label
        assert all(knowledge.get(field) for field in (
            "symptoms", "causes", "prevention", "management", "sources",
        )), label


def test_seed_disease_knowledge_adds_missing_records_idempotently(db_session):
    existing = DISEASE_KNOWLEDGE["Tomato_Early_blight"]
    db_session.add(DiseaseKnowledge(
        crop_name=existing["crop"],
        disease_name=existing["name"],
        symptoms=existing["symptoms"],
        causes=existing["causes"],
        prevention=existing["prevention"],
        management=existing["management"],
        sources=existing["sources"],
    ))
    db_session.commit()

    seed_disease_knowledge(db_session)
    db_session.commit()
    count = db_session.scalar(select(func.count()).select_from(DiseaseKnowledge))
    assert count == len(DISEASE_KNOWLEDGE)

    seed_disease_knowledge(db_session)
    db_session.commit()
    count = db_session.scalar(select(func.count()).select_from(DiseaseKnowledge))
    assert count == len(DISEASE_KNOWLEDGE)


def test_disease_history_requires_auth(client):
    response = client.get("/api/disease/history")
    assert response.status_code in (401, 403)


def test_disease_history_returns_list(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    response = client.get("/api/disease/history", headers=headers)
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_disease_detail_not_found(client, registered_user):
    response = client.get(
        "/api/disease/9999",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 404


def test_disease_delete_not_found(client, registered_user):
    response = client.delete(
        "/api/disease/9999",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Notifications
# ---------------------------------------------------------------------------

def test_notifications_are_created_and_can_be_read(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    soil = client.post("/api/soil/analyze", headers=headers, json=SOIL_PAYLOAD)
    assert soil.status_code == 200

    notifications = client.get("/api/notifications", headers=headers)
    assert notifications.status_code == 200
    data = notifications.json()
    assert data["unread_count"] >= 1
    assert len(data["notifications"]) >= 1


def test_mark_single_notification_read(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    client.post("/api/soil/analyze", headers=headers, json=SOIL_PAYLOAD)
    notifications = client.get("/api/notifications", headers=headers).json()
    notif_id = notifications["notifications"][0]["id"]

    read = client.post(f"/api/notifications/{notif_id}/read", headers=headers)
    assert read.status_code == 200

    after = client.get("/api/notifications", headers=headers).json()
    matching = [n for n in after["notifications"] if n["id"] == notif_id]
    assert matching[0]["is_read"] is True


def test_mark_all_notifications_read(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    client.post("/api/soil/analyze", headers=headers, json=SOIL_PAYLOAD)
    client.post("/api/crop/recommend", headers=headers, json=CROP_PAYLOAD)

    read_all = client.post("/api/notifications/read-all", headers=headers)
    assert read_all.status_code == 200

    after = client.get("/api/notifications", headers=headers).json()
    assert after["unread_count"] == 0


def test_notifications_require_auth(client):
    response = client.get("/api/notifications")
    assert response.status_code in (401, 403)


def test_read_other_user_notification_returns_404(client, registered_user):
    """Cannot mark another user's notification as read."""
    # Create a second user and get their notification
    reg2 = register(client, email="farmer2@example.com", name="Farmer Two")
    headers2 = auth_headers(reg2.json()["access_token"])
    client.post("/api/soil/analyze", headers=headers2, json=SOIL_PAYLOAD)
    notifs2 = client.get("/api/notifications", headers=headers2).json()
    notif_id = notifs2["notifications"][0]["id"]

    # Try to mark it read with a different user's token
    headers1 = auth_headers(registered_user["access_token"])
    response = client.post(f"/api/notifications/{notif_id}/read", headers=headers1)
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Assistant / AI chat
# ---------------------------------------------------------------------------

def test_assistant_chat_uses_fallback(client, registered_user, monkeypatch):
    """Without LLM env vars, provider must be local_knowledge_fallback."""
    for key in (
        "AGRIWISE_LLM_API_KEY",
        "AGRIWISE_LLM_BASE_URL",
        "AGRIWISE_LLM_MODEL",
        "AGRIWISE_LLM_PROJECT_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    headers = auth_headers(registered_user["access_token"])
    response = client.post("/api/assistant/chat", headers=headers, json={
        "message": "What causes tomato blight?",
        "language": "en",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "local_knowledge_fallback"
    assert data["answer"]
    assert data["conversation_id"]
    assert "disclaimer" in data


def test_assistant_chat_continues_conversation(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    first = client.post("/api/assistant/chat", headers=headers, json={
        "message": "Tell me about potato blight.",
        "language": "en",
    })
    conv_id = first.json()["conversation_id"]

    second = client.post("/api/assistant/chat", headers=headers, json={
        "message": "What is the management?",
        "language": "en",
        "conversation_id": conv_id,
    })
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conv_id


def test_assistant_chat_empty_message_rejected(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    response = client.post("/api/assistant/chat", headers=headers, json={
        "message": "",
        "language": "en",
    })
    assert response.status_code == 422


def test_assistant_history_returns_conversations(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    client.post("/api/assistant/chat", headers=headers, json={
        "message": "How to manage soil pH?",
        "language": "en",
    })
    response = client.get("/api/assistant/history", headers=headers)
    assert response.status_code == 200
    assert len(response.json()) >= 1


def test_assistant_requires_auth(client):
    response = client.post("/api/assistant/chat", json={
        "message": "Hello",
        "language": "en",
    })
    assert response.status_code in (401, 403)


# ---------------------------------------------------------------------------
# Weather advisory
# ---------------------------------------------------------------------------

def test_weather_advisory_requires_auth(client):
    response = client.get("/api/weather/advisory?location=Bengaluru")
    assert response.status_code in (401, 403)


def test_weather_advisory_short_location_rejected(client, registered_user):
    response = client.get(
        "/api/weather/advisory?location=x",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 422


def test_weather_advisory_calls_open_meteo(client, registered_user, monkeypatch):
    """Verifies correct response shape when weather API returns valid data."""
    geocoding_response = json.dumps({
        "results": [{
            "name": "Bengaluru", "admin1": "Karnataka", "country": "India",
            "latitude": 12.97, "longitude": 77.59,
        }]
    }).encode()
    forecast_response = json.dumps({
        "current": {
            "temperature_2m": 29.0, "relative_humidity_2m": 68.0,
            "precipitation": 0.0, "weather_code": 0, "wind_speed_10m": 10.0,
            "time": "2024-01-01T10:00",
        },
        "daily": {"precipitation_sum": [0.5]},
    }).encode()

    class FakeResponse:
        def __init__(self, data):
            self._data = data
        def read(self):
            return self._data
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass

    call_count = [0]
    def fake_urlopen(url, timeout=None):
        if call_count[0] == 0:
            call_count[0] += 1
            return FakeResponse(geocoding_response)
        return FakeResponse(forecast_response)

    monkeypatch.setattr("app.main.urllib.request.urlopen", fake_urlopen)

    response = client.get(
        "/api/weather/advisory?location=Bengaluru",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 200
    data = response.json()
    assert data["temperature"] == 29.0
    assert data["source"] == "open_meteo"
    assert "advisory" in data
    assert data["is_sample"] is False


def test_weather_advisory_geocoding_failure_returns_502(client, registered_user, monkeypatch):
    import urllib.error

    def fake_urlopen(url, timeout=None):
        raise urllib.error.URLError("network error")

    monkeypatch.setattr("app.main.urllib.request.urlopen", fake_urlopen)

    response = client.get(
        "/api/weather/advisory?location=Bengaluru",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 502


def test_weather_advisory_location_not_found_returns_404(client, registered_user, monkeypatch):
    empty_response = json.dumps({"results": []}).encode()

    class FakeResponse:
        def read(self):
            return empty_response
        def __enter__(self):
            return self
        def __exit__(self, *_):
            pass

    monkeypatch.setattr(
        "app.main.urllib.request.urlopen",
        lambda url, timeout=None: FakeResponse(),
    )

    response = client.get(
        "/api/weather/advisory?location=Unknowncity123",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def test_soil_report_generated(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    soil = client.post("/api/soil/analyze", headers=headers, json=SOIL_PAYLOAD)
    soil_id = soil.json()["id"]

    report = client.get(f"/api/reports/soil/{soil_id}", headers=headers)
    assert report.status_code == 200
    assert report.headers["content-type"] == "application/pdf"
    assert report.content[:4] == b"%PDF"


def test_soil_report_not_found(client, registered_user):
    response = client.get(
        "/api/reports/soil/9999",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 404


def test_soil_report_isolation(client, registered_user):
    """Cannot download another user's soil report."""
    reg2 = register(client, email="farmer3@example.com", name="Farmer Three")
    headers2 = auth_headers(reg2.json()["access_token"])
    soil2 = client.post("/api/soil/analyze", headers=headers2, json=SOIL_PAYLOAD)
    soil_id = soil2.json()["id"]

    headers1 = auth_headers(registered_user["access_token"])
    response = client.get(f"/api/reports/soil/{soil_id}", headers=headers1)
    assert response.status_code == 404


def test_disease_report_not_found(client, registered_user):
    response = client.get(
        "/api/reports/disease/9999",
        headers=auth_headers(registered_user["access_token"]),
    )
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Admin endpoints
# ---------------------------------------------------------------------------

def test_admin_endpoints_require_admin_role(client, registered_user):
    headers = auth_headers(registered_user["access_token"])
    for path in ("/api/admin/dashboard", "/api/admin/users", "/api/admin/predictions"):
        response = client.get(path, headers=headers)
        assert response.status_code == 403


def test_admin_dashboard_accessible_to_admin(client, db_session):
    """Create an admin user directly in the DB and verify access."""
    from app.auth import hash_password, create_access_token
    from app.models import User
    admin = User(
        name="Admin User", email="admin@example.com",
        password_hash=hash_password("AdminPass123"),
        role="admin",
    )
    db_session.add(admin)
    db_session.commit()
    db_session.refresh(admin)

    token = create_access_token(admin)
    headers = auth_headers(token)

    response = client.get("/api/admin/dashboard", headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert "users" in data
    assert "predictions" in data
