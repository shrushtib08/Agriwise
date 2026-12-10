"""Typed Pydantic schemas shared across agents, orchestrator, and API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

AgentStatus = Literal["completed", "skipped", "failed"]
AgentName = Literal["disease_agent", "soil_agent", "crop_agent", "farming_advisor_agent"]


class SoilInputData(BaseModel):
    ph: float | None = Field(default=None, ge=0, le=14)
    nitrogen: float | None = Field(default=None, ge=0)
    phosphorus: float | None = Field(default=None, ge=0)
    potassium: float | None = Field(default=None, ge=0)
    moisture: float | None = Field(default=None, ge=0, le=100)
    soil_type: str | None = Field(default=None, max_length=80)
    crop: str | None = Field(default=None, max_length=80)
    location: str | None = Field(default=None, max_length=255)


class CropInputData(BaseModel):
    nitrogen: float | None = Field(default=None, ge=0)
    phosphorus: float | None = Field(default=None, ge=0)
    potassium: float | None = Field(default=None, ge=0)
    temperature: float | None = None
    humidity: float | None = Field(default=None, ge=0, le=100)
    ph: float | None = Field(default=None, ge=0, le=14)
    rainfall: float | None = Field(default=None, ge=0)


class DiseaseAgentResult(BaseModel):
    status: Literal["completed", "model_not_ready", "no_image", "invalid_image", "failed"]
    source: Literal["uploaded_image", "latest_scan_history", "none"] = "none"
    crop: str | None = None
    disease: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertain: bool = False
    model_mode: str | None = None
    model_warning: str | None = None
    knowledge: dict[str, str] = Field(default_factory=dict)
    image_url: str | None = None
    prediction_id: int | None = None
    message: str
    limitations: list[str] = Field(default_factory=list)


class SoilAgentResult(BaseModel):
    status: Literal["completed", "partial", "insufficient_data", "failed"]
    data_source: Literal["user_submitted", "saved_soil_history", "mixed", "none"] = "none"
    condition: str
    indicators: list[str] = Field(default_factory=list)
    measured_parameters: dict[str, float] = Field(default_factory=dict)
    missing_parameters: list[str] = Field(default_factory=list)
    soil_type: str | None = None
    crop: str | None = None
    analysis_mode: str = "rule_based"
    disclaimer: str


class CropAgentResult(BaseModel):
    status: Literal["completed", "insufficient_data", "failed"]
    model_status: Literal["trained_random_forest", "rule_based_demo", "not_run"] = "not_run"
    parameter_sources: dict[str, str] = Field(default_factory=dict)
    missing_parameters: list[str] = Field(default_factory=list)
    recommendations: list[dict] = Field(default_factory=list)
    disclaimer: str


class WeatherContextResult(BaseModel):
    status: Literal["completed", "skipped", "failed", "no_location"]
    location: str | None = None
    temperature: float | None = None
    humidity: float | None = None
    rainfall: float | None = None
    wind_speed: float | None = None
    condition: str | None = None
    observed_at: str | None = None
    advisory: str | None = None
    source: str | None = None
    error: str | None = None


class AdvisorAgentResult(BaseModel):
    status: Literal["completed", "fallback", "failed"]
    provider: str
    model: str | None = None
    fallback_reason: str | None = None
    guidance: str
    next_steps: list[str] = Field(default_factory=list)
    missing_information_questions: list[str] = Field(default_factory=list)
    safety_notes: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)


class AgentTrace(BaseModel):
    agent: AgentName
    label: str
    status: AgentStatus
    reason: str
    duration_ms: float = Field(ge=0.0)
    summary: str | None = None
    error: str | None = None


class AgenticAssistantResponse(BaseModel):
    conversation_id: int
    answer: str
    provider: str
    fallback_reason: str | None = None
    routing_mode: Literal["ibm_watsonx", "openai_compatible", "deterministic_fallback"]
    routing_reason: str
    agent_trace: list[AgentTrace]
    weather: WeatherContextResult | None = None
    disease_result: DiseaseAgentResult | None = None
    soil_result: SoilAgentResult | None = None
    crop_result: CropAgentResult | None = None
    advisor_result: AdvisorAgentResult
    missing_information: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    disclaimer: str
