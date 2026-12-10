"""Unit tests for the four specialized AGRIWISE AI agents."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.agents.advisor_agent import run_farming_advisor_agent
from app.agents.crop_agent import run_crop_agent
from app.agents.disease_agent import run_disease_agent
from app.agents.schemas import (
    CropInputData,
    DiseaseAgentResult,
    SoilInputData,
    WeatherContextResult,
)
from app.agents.soil_agent import run_soil_agent
from app.llm import LLMClientError, LLMProviderConfig


def _make_png_bytes() -> bytes:
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Disease Agent
# ---------------------------------------------------------------------------

def test_disease_agent_missing_model_returns_model_not_ready(tmp_path):
    (tmp_path / "models").mkdir()
    result, persistence = run_disease_agent(
        image_bytes=_make_png_bytes(),
        image_content_type="image/png",
        image_filename="leaf.png",
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
    )
    assert result.status == "model_not_ready"
    assert result.disease is None
    assert persistence is None


def test_disease_agent_rejects_invalid_image(tmp_path):
    result, persistence = run_disease_agent(
        image_bytes=b"not-an-image",
        image_content_type="image/png",
        image_filename="bad.png",
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
    )
    assert result.status == "invalid_image"
    assert persistence is None

    result_mime, _ = run_disease_agent(
        image_bytes=b"%PDF-1.4",
        image_content_type="application/pdf",
        image_filename="doc.pdf",
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
    )
    assert result_mime.status == "invalid_image"


def test_disease_agent_high_and_low_confidence(tmp_path, monkeypatch):
    def fake_high(_decoded, saved_path, _base_dir):
        return {
            "status": "completed",
            "crop": "Tomato",
            "disease": "Early blight",
            "confidence": 0.91,
            "uncertain": False,
            "model_mode": "full",
            "model_warning": "Prototype warning",
            "knowledge": {"symptoms": "Concentric spots"},
            "image_path": str(saved_path),
            "image_url": f"/api/uploads/{saved_path.name}",
        }

    monkeypatch.setattr("app.agents.disease_agent.run_disease_inference", fake_high)
    result, persistence = run_disease_agent(
        image_bytes=_make_png_bytes(),
        image_content_type="image/png",
        image_filename="tomato.png",
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
    )
    assert result.status == "completed"
    assert result.crop == "Tomato"
    assert result.disease == "Early blight"
    assert result.confidence == 0.91
    assert persistence is not None

    def fake_low(_decoded, saved_path, _base_dir):
        return {
            "status": "completed",
            "crop": None,
            "disease": "Uncertain / unsupported",
            "confidence": 0.42,
            "uncertain": True,
            "model_mode": "full",
            "model_warning": None,
            "knowledge": {},
            "image_path": str(saved_path),
            "image_url": f"/api/uploads/{saved_path.name}",
        }

    monkeypatch.setattr("app.agents.disease_agent.run_disease_inference", fake_low)
    low_result, _ = run_disease_agent(
        image_bytes=_make_png_bytes(),
        image_content_type="image/png",
        image_filename="unclear.png",
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
    )
    assert low_result.status == "completed"
    assert low_result.uncertain is True
    assert any("below the 60% threshold" in item for item in low_result.limitations)


def test_disease_agent_no_image_and_saved_scan_fallback(tmp_path):
    no_img, _ = run_disease_agent(
        image_bytes=None,
        image_content_type=None,
        image_filename=None,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
    )
    assert no_img.status == "no_image"

    hist, persistence = run_disease_agent(
        image_bytes=None,
        image_content_type=None,
        image_filename=None,
        user_id=1,
        base_dir=tmp_path,
        upload_dir=tmp_path / "uploads",
        latest_scan={"id": 7, "crop": "Rice", "disease": "Blast", "confidence": 0.85, "uncertain": False},
        allow_latest_scan_fallback=True,
    )
    assert hist.status == "completed"
    assert hist.source == "latest_scan_history"
    assert hist.prediction_id == 7
    assert persistence is None


# ---------------------------------------------------------------------------
# Soil Agent
# ---------------------------------------------------------------------------

def test_soil_agent_user_partial_and_missing():
    full = run_soil_agent(
        soil_input=SoilInputData(ph=5.0, nitrogen=15, phosphorus=35, potassium=40, moisture=55, crop="Tomato")
    )
    assert full.status == "completed"
    assert full.data_source == "user_submitted"
    assert full.missing_parameters == []
    assert any("acidic" in ind.lower() for ind in full.indicators)

    partial = run_soil_agent(soil_input=SoilInputData(ph=6.4, nitrogen=12))
    assert partial.status == "partial"
    assert partial.data_source == "user_submitted"
    assert partial.measured_parameters == {"ph": 6.4, "nitrogen": 12.0}
    assert set(partial.missing_parameters) == {"phosphorus", "potassium", "moisture"}

    mixed = run_soil_agent(
        soil_input=SoilInputData(ph=6.2),
        saved_soil={"nitrogen": 40, "phosphorus": 30, "potassium": 35, "moisture": 50, "crop": "Rice"},
    )
    assert mixed.status == "completed"
    assert mixed.data_source == "mixed"

    none_res = run_soil_agent()
    assert none_res.status == "insufficient_data"
    assert none_res.data_source == "none"
    assert len(none_res.missing_parameters) == 5


# ---------------------------------------------------------------------------
# Crop Agent
# ---------------------------------------------------------------------------

def test_crop_agent_missing_parameters_never_fabricates(tmp_path):
    res = run_crop_agent(
        model_path=tmp_path / "missing.joblib",
        soil_input=SoilInputData(ph=6.5, nitrogen=50),
    )
    assert res.status == "insufficient_data"
    assert res.model_status == "not_run"
    assert res.recommendations == []
    assert "temperature" in res.missing_parameters


def test_crop_agent_combines_soil_and_weather(tmp_path):
    weather = WeatherContextResult(
        status="completed",
        location="Belagavi",
        temperature=27.5,
        humidity=72.0,
        rainfall=110.0,
    )
    soil = SoilInputData(ph=6.5, nitrogen=50, phosphorus=40, potassium=35)
    # Without joblib file, should honestly report rule_based_demo
    demo_res = run_crop_agent(
        model_path=tmp_path / "missing.joblib",
        soil_input=soil,
        weather=weather,
    )
    assert demo_res.status == "completed"
    assert demo_res.model_status == "rule_based_demo"
    assert demo_res.parameter_sources["temperature"] == "open_meteo_weather"
    assert demo_res.parameter_sources["nitrogen"] == "soil_input"
    assert len(demo_res.recommendations) >= 1

    # With the real Random Forest model when present in backend/models
    real_model = Path(__file__).resolve().parents[1] / "models" / "crop_recommendation.joblib"
    if real_model.exists():
        ml_res = run_crop_agent(model_path=real_model, soil_input=soil, weather=weather)
        assert ml_res.status == "completed"
        assert ml_res.model_status == "trained_random_forest"
        assert len(ml_res.recommendations) == 3


# ---------------------------------------------------------------------------
# Farming Advisor Agent
# ---------------------------------------------------------------------------

def test_advisor_agent_uses_ibm_watsonx_when_available(monkeypatch):
    def fake_chat(messages, **kwargs):
        return {
            "provider": "ibm_watsonx",
            "model": "ibm/granite-3-8b-instruct",
            "message": {
                "role": "assistant",
                "content": json.dumps({
                    "guidance": "Preliminary leaf screening suggests Early blight on Tomato. Verify locally.",
                    "next_steps": ["Remove heavily spotted lower leaves", "Consult local extension staff"],
                    "missing_information_questions": ["Please share recent soil NPK values."],
                }),
            },
            "usage": {},
        }

    import json
    monkeypatch.setattr("app.agents.advisor_agent.chat_completion", fake_chat)
    cfg = LLMProviderConfig(
        api_key="fake",
        base_url="https://au-syd.ml.cloud.ibm.com/ml/v1",
        model="ibm/granite-3-8b-instruct",
        project_id="proj-1",
    )
    disease = DiseaseAgentResult(
        status="completed",
        source="uploaded_image",
        crop="Tomato",
        disease="Early blight",
        confidence=0.88,
        message="Predicted Early blight",
    )
    result = run_farming_advisor_agent(
        query="Why are my tomato leaves yellowing?",
        disease_result=disease,
        llm_config=cfg,
    )
    assert result.status == "completed"
    assert result.provider == "ibm_watsonx"
    assert "Early blight" in result.guidance
    assert len(result.next_steps) == 2
    assert len(result.safety_notes) >= 1


def test_advisor_agent_falls_back_gracefully_on_ibm_failure(monkeypatch):
    def fake_fail(*args, **kwargs):
        raise LLMClientError("IBM watsonx HTTP 503", status_code=503, retryable=True)

    monkeypatch.setattr("app.agents.advisor_agent.chat_completion", fake_fail)
    cfg = LLMProviderConfig(
        api_key="fake",
        base_url="https://au-syd.ml.cloud.ibm.com/ml/v1",
        model="ibm/granite-3-8b-instruct",
        project_id="proj-1",
    )
    result = run_farming_advisor_agent(
        query="Why are tomato leaves turning yellow?",
        weather=WeatherContextResult(status="failed", location="Belagavi", error="Network down"),
        llm_config=cfg,
    )
    assert result.status == "fallback"
    assert result.provider == "local_knowledge_fallback"
    assert "503" in (result.fallback_reason or "")
    assert "Weather lookup failed" in result.guidance
