"""Tests for the central orchestrator routing, execution, and /api/assistant/agentic endpoint."""

from __future__ import annotations

import json
import urllib.error

import cv2
import numpy as np

from app.agents.orchestrator import run_agentic_workflow
from app.agents.schemas import CropInputData, SoilInputData
from app.llm import LLMClientError, LLMProviderConfig


def _png_bytes() -> bytes:
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_orchestrator_selective_routing_skips_unrelated_agents(tmp_path):
    (tmp_path / "models").mkdir()
    response, persistence, weather = run_agentic_workflow(
        query="Analyze my soil pH 5.1 and nitrogen 15 for Tomato.",
        language="en",
        conversation_id=1,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        history=[],
        soil_input=SoilInputData(ph=5.1, nitrogen=15, crop="Tomato"),
        llm_config=LLMProviderConfig(api_key="", base_url="", model=""),
    )
    trace_map = {t.agent: t for t in response.agent_trace}
    assert trace_map["soil_agent"].status == "completed"
    assert trace_map["farming_advisor_agent"].status == "completed"
    assert trace_map["disease_agent"].status == "skipped"
    assert trace_map["crop_agent"].status == "skipped"
    assert persistence is None
    assert weather.status == "no_location"
    assert response.soil_result is not None
    assert response.soil_result.status == "partial"


def test_orchestrator_tomato_yellow_leaf_workflow_with_weather_and_missing_soil(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()

    def fake_inference(_decoded, saved_path, _base_dir):
        return {
            "status": "completed",
            "crop": "Tomato",
            "disease": "Early blight",
            "confidence": 0.86,
            "uncertain": False,
            "model_mode": "full",
            "model_warning": None,
            "knowledge": {
                "symptoms": "Concentric brown spots with yellowing.",
                "causes": "Alternaria fungal infection.",
                "prevention": "Avoid overhead irrigation.",
                "management": "Remove affected lower leaves and consult an expert.",
                "sources": "FAO Plant Health",
            },
            "image_path": str(saved_path),
            "image_url": f"/api/uploads/{saved_path.name}",
        }

    def fake_weather(location: str):
        return {
            "location": "Belagavi, Karnataka, India",
            "temperature": 28.0,
            "humidity": 87.0,
            "rainfall": 6.0,
            "wind_speed": 9.0,
            "condition": "Light rain",
            "observed_at": "2026-12-10T10:00",
            "advisory": "Wet or humid conditions may increase leaf wetness and disease pressure.",
            "source": "open_meteo",
            "is_sample": False,
        }

    monkeypatch.setattr("app.agents.disease_agent.run_disease_inference", fake_inference)
    monkeypatch.setattr("app.agents.orchestrator.fetch_open_meteo_weather", fake_weather)

    response, persistence, weather = run_agentic_workflow(
        query="Why are my tomato leaves turning yellow?",
        language="en",
        conversation_id=2,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        history=[],
        image_bytes=_png_bytes(),
        image_content_type="image/png",
        image_filename="tomato_leaf.png",
        location="Belagavi",
        llm_config=LLMProviderConfig(api_key="", base_url="", model=""),
    )

    trace_map = {t.agent: t for t in response.agent_trace}
    assert trace_map["disease_agent"].status == "completed"
    assert trace_map["soil_agent"].status == "skipped"
    assert trace_map["crop_agent"].status == "skipped"
    assert trace_map["farming_advisor_agent"].status == "completed"

    assert persistence is not None
    assert weather is not None and weather.status == "completed"
    assert response.disease_result is not None
    assert response.disease_result.disease == "Early blight"
    assert response.disease_result.confidence == 0.86
    assert any("soil test readings" in m.lower() for m in response.missing_information)
    assert "Early blight" in response.answer


def test_orchestrator_llm_routing_enforces_uploaded_image_guard_and_handles_ibm_failure(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()

    # Case 1: LLM tries to skip disease_agent even though an image was uploaded -> guard overrides
    calls = [0]

    def fake_chat_completion(messages, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            # Orchestrator routing step returns run_disease=False erroneously
            return {
                "provider": "ibm_watsonx",
                "model": "ibm/granite-3-8b-instruct",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({
                        "run_disease": False,
                        "disease_reason": "Skipped",
                        "run_soil": False,
                        "soil_reason": "Skipped",
                        "run_crop": False,
                        "crop_reason": "Skipped",
                        "run_weather": False,
                        "weather_reason": "Skipped",
                        "summary": "No tools",
                    }),
                },
            }
        return {
            "provider": "ibm_watsonx",
            "model": "ibm/granite-3-8b-instruct",
            "message": {
                "role": "assistant",
                "content": json.dumps({
                    "guidance": "Model artifacts are not ready, so please consult a local specialist.",
                    "next_steps": ["Consult local agricultural expert"],
                    "missing_information_questions": [],
                }),
            },
        }

    monkeypatch.setattr("app.agents.orchestrator.chat_completion", fake_chat_completion)
    monkeypatch.setattr("app.agents.advisor_agent.chat_completion", fake_chat_completion)

    cfg = LLMProviderConfig(
        api_key="fake-key",
        base_url="https://au-syd.ml.cloud.ibm.com/ml/v1",
        model="ibm/granite-3-8b-instruct",
        project_id="proj-1",
    )
    resp, _, _ = run_agentic_workflow(
        query="What is wrong with this leaf?",
        language="en",
        conversation_id=3,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        history=[],
        image_bytes=_png_bytes(),
        image_content_type="image/png",
        image_filename="leaf.png",
        llm_config=cfg,
    )
    assert resp.routing_mode == "ibm_watsonx"
    trace_map = {t.agent: t for t in resp.agent_trace}
    assert trace_map["disease_agent"].status == "completed"
    assert resp.disease_result is not None
    assert resp.disease_result.status == "model_not_ready"

    # Case 2: IBM fails during both routing & advisor -> graceful fallback
    def fake_ibm_error(*args, **kwargs):
        raise LLMClientError("IBM unavailable", status_code=503, retryable=True)

    monkeypatch.setattr("app.agents.orchestrator.chat_completion", fake_ibm_error)
    monkeypatch.setattr("app.agents.advisor_agent.chat_completion", fake_ibm_error)

    resp_fail, _, _ = run_agentic_workflow(
        query="Which crop should I plant?",
        language="en",
        conversation_id=4,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        history=[],
        crop_input=CropInputData(
            nitrogen=50, phosphorus=40, potassium=35,
            temperature=26, humidity=65, ph=6.5, rainfall=120,
        ),
        llm_config=cfg,
    )
    assert resp_fail.routing_mode == "deterministic_fallback"
    assert resp_fail.provider == "local_knowledge_fallback"
    assert resp_fail.crop_result is not None
    assert resp_fail.crop_result.status == "completed"


def test_orchestrator_handles_weather_api_failure(tmp_path, monkeypatch):
    (tmp_path / "models").mkdir()

    def fail_urlopen(url, timeout=None):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("app.domain_services.urllib.request.urlopen", fail_urlopen)

    resp, _, weather = run_agentic_workflow(
        query="Should I irrigate or expect disease in Bengaluru?",
        language="en",
        conversation_id=5,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        history=[],
        location="Bengaluru",
        llm_config=LLMProviderConfig(api_key="", base_url="", model=""),
    )
    assert weather is not None and weather.status == "failed"
    assert resp.weather is not None and resp.weather.status == "failed"
    assert any("weather limitation" in item.lower() for item in resp.limitations)


# ---------------------------------------------------------------------------
# FastAPI Endpoint E2E Tests: POST /api/assistant/agentic
# ---------------------------------------------------------------------------

def test_agentic_endpoint_requires_auth(client):
    response = client.post("/api/assistant/agentic", data={"message": "Hello"})
    assert response.status_code in (401, 403)


def test_agentic_endpoint_rejects_invalid_soil_json(client, registered_user):
    headers = _auth_headers(registered_user["access_token"])
    bad_json = client.post(
        "/api/assistant/agentic",
        headers=headers,
        data={"message": "Check soil", "soil_data": "{not-json"},
    )
    assert bad_json.status_code == 422

    out_of_range = client.post(
        "/api/assistant/agentic",
        headers=headers,
        data={"message": "Check soil", "soil_data": json.dumps({"ph": 25})},
    )
    assert out_of_range.status_code == 422


def test_agentic_endpoint_end_to_end_persists_conversation_and_handles_missing_model(
    client, registered_user, tmp_path, monkeypatch
):
    monkeypatch.setattr("app.main.BASE_DIR", tmp_path)
    monkeypatch.setattr("app.main.UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "models").mkdir()
    (tmp_path / "uploads").mkdir()

    headers = _auth_headers(registered_user["access_token"])
    response = client.post(
        "/api/assistant/agentic",
        headers=headers,
        data={
            "message": "Why are my tomato leaves turning yellow?",
            "language": "en",
            "soil_data": json.dumps({"ph": 6.4, "nitrogen": 14, "crop": "Tomato"}),
        },
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["conversation_id"]
    assert data["disease_result"]["status"] == "model_not_ready"
    assert data["soil_result"]["status"] == "partial"
    assert data["soil_result"]["data_source"] == "user_submitted"
    assert len(data["agent_trace"]) == 4

    # Conversation history should persist both user and assistant messages
    hist = client.get("/api/assistant/history", headers=headers)
    assert hist.status_code == 200
    convs = [c for c in hist.json() if c["id"] == data["conversation_id"]]
    assert len(convs) == 1
    assert len(convs[0]["messages"]) == 2


def test_agentic_endpoint_isolates_conversations_across_users(client, registered_user):
    headers1 = _auth_headers(registered_user["access_token"])
    first = client.post(
        "/api/assistant/agentic",
        headers=headers1,
        data={"message": "How should I manage tomato early blight?"},
    )
    assert first.status_code == 200
    conv_id = first.json()["conversation_id"]

    reg2 = client.post("/api/auth/register", json={
        "name": "Farmer Two",
        "email": "agentic_other@example.com",
        "phone": "9998887776",
        "password": "SecurePass123",
        "preferred_language": "en",
    })
    headers2 = _auth_headers(reg2.json()["access_token"])
    hijack = client.post(
        "/api/assistant/agentic",
        headers=headers2,
        data={"message": "Continue", "conversation_id": str(conv_id)},
    )
    assert hijack.status_code == 404


def test_agentic_endpoint_uses_saved_soil_context_when_enabled(client, registered_user):
    headers = _auth_headers(registered_user["access_token"])
    soil_save = client.post(
        "/api/soil/analyze",
        headers=headers,
        json={
            "ph": 5.3,
            "nitrogen": 16,
            "phosphorus": 32,
            "potassium": 38,
            "soil_type": "Loamy",
            "moisture": 52,
            "location": "Belagavi",
            "crop": "Tomato",
        },
    )
    assert soil_save.status_code == 200

    with_saved = client.post(
        "/api/assistant/agentic",
        headers=headers,
        data={"message": "Why are my tomato leaves yellow? Check my soil.", "use_saved_context": "true"},
    )
    assert with_saved.status_code == 200
    data = with_saved.json()
    assert data["soil_result"] is not None
    assert data["soil_result"]["data_source"] == "saved_soil_history"
    assert data["soil_result"]["status"] == "completed"

    without_saved = client.post(
        "/api/assistant/agentic",
        headers=headers,
        data={"message": "Why are my tomato leaves yellow? Check my soil.", "use_saved_context": "false"},
    )
    assert without_saved.status_code == 200
    no_ctx = without_saved.json()
    trace_map = {t["agent"]: t for t in no_ctx["agent_trace"]}
    assert trace_map["soil_agent"]["status"] == "skipped"
    assert no_ctx["soil_result"] is None
