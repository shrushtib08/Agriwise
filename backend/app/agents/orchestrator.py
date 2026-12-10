"""Central Python orchestrator for AGRIWISE AI's four-agent workflow."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
import json
import logging
from pathlib import Path
import time
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from ..domain_services import WeatherServiceError, fetch_open_meteo_weather
from ..llm import LLMClientError, LLMConfigurationError, LLMProviderConfig, chat_completion, get_llm_config
from .advisor_agent import run_farming_advisor_agent
from .crop_agent import run_crop_agent
from .disease_agent import run_disease_agent
from .schemas import (
    AgentTrace,
    AgenticAssistantResponse,
    CropAgentResult,
    CropInputData,
    DiseaseAgentResult,
    SoilAgentResult,
    SoilInputData,
    WeatherContextResult,
)
from .soil_agent import run_soil_agent

logger = logging.getLogger("agriwise.orchestrator")

MAX_AGENT_TIMEOUT_SECONDS = 35.0
MAX_ORCHESTRATOR_STEPS = 4


class OrchestrationPlan(BaseModel):
    run_disease: bool = False
    disease_reason: str = Field(default="Not needed for this query.", max_length=240)
    run_soil: bool = False
    soil_reason: str = Field(default="Not needed for this query.", max_length=240)
    run_crop: bool = False
    crop_reason: str = Field(default="Not needed for this query.", max_length=240)
    run_weather: bool = False
    weather_reason: str = Field(default="Not needed for this query.", max_length=240)
    summary: str = Field(default="Selected relevant agents based on query and inputs.", max_length=300)


def _deterministic_route(
    *,
    query: str,
    has_image: bool,
    has_soil_input: bool,
    has_crop_input: bool,
    has_location: bool,
    has_saved_soil: bool,
    has_saved_scan: bool,
) -> OrchestrationPlan:
    text = query.lower()
    disease_kw = any(
        k in text
        for k in (
            "disease", "blight", "spot", "leaf", "leaves", "yellow", "curl", "mosaic",
            "mold", "rust", "pest", "borer", "hispa", "tungro", "blast", "symptom", "scan",
        )
    )
    soil_kw = any(
        k in text
        for k in ("soil", "ph", "nitrogen", "phosphorus", "potassium", "npk", "fertilizer", "moisture", "yellow")
    )
    crop_kw = any(
        k in text
        for k in ("recommend", "which crop", "what crop", "best crop", "grow", "plant", "suitable crop", "sow")
    )
    weather_kw = any(
        k in text
        for k in ("weather", "rain", "humidity", "temperature", "climate", "forecast", "irrigate", "irrigation")
    )

    run_disease = has_image or (disease_kw and has_saved_scan)
    run_soil = has_soil_input or (soil_kw and has_saved_soil)
    run_crop = has_crop_input or crop_kw
    run_weather = has_location and (weather_kw or run_disease or run_crop or soil_kw)

    return OrchestrationPlan(
        run_disease=run_disease,
        disease_reason=(
            "Uploaded leaf image will be analyzed by the Disease Agent."
            if has_image
            else "Checking latest saved crop scan for symptom context."
            if run_disease
            else "Skipped — no leaf image provided and query is not requesting scan inspection."
        ),
        run_soil=run_soil,
        soil_reason=(
            "Analyzing user-submitted soil parameters."
            if has_soil_input
            else "Analyzing saved soil test values for nutrient/pH context."
            if run_soil
            else "Skipped — no soil measurements submitted or on file."
        ),
        run_crop=run_crop,
        crop_reason=(
            "Evaluating crop suitability from soil and climate parameters."
            if run_crop
            else "Skipped — query does not ask for crop selection or planting recommendations."
        ),
        run_weather=run_weather,
        weather_reason=(
            "Fetching live Open-Meteo weather for field location."
            if run_weather
            else "Skipped — no location supplied or weather context not required."
        ),
        summary="Deterministic intent and input-aware routing.",
    )


def _plan_with_llm(
    *,
    query: str,
    has_image: bool,
    has_soil_input: bool,
    has_crop_input: bool,
    has_location: bool,
    has_saved_soil: bool,
    has_saved_scan: bool,
    cfg: LLMProviderConfig,
) -> tuple[OrchestrationPlan, Literal["ibm_watsonx", "openai_compatible", "deterministic_fallback"], str]:
    fallback_plan = _deterministic_route(
        query=query,
        has_image=has_image,
        has_soil_input=has_soil_input,
        has_crop_input=has_crop_input,
        has_location=has_location,
        has_saved_soil=has_saved_soil,
        has_saved_scan=has_saved_scan,
    )
    if not cfg.is_configured:
        return fallback_plan, "deterministic_fallback", "LLM provider not configured; used deterministic router."

    routing_context = {
        "query": query,
        "available_inputs": {
            "has_uploaded_image": has_image,
            "has_soil_input": has_soil_input,
            "has_crop_input": has_crop_input,
            "has_location": has_location,
            "has_saved_soil_history": has_saved_soil,
            "has_saved_disease_scan": has_saved_scan,
        },
        "agents": {
            "disease_agent": "Classifies leaf diseases from uploaded images or saved scan.",
            "soil_agent": "Analyzes pH, N, P, K, moisture from submitted or saved soil readings.",
            "crop_agent": "Recommends suitable crops from N, P, K, pH, temperature, humidity, rainfall.",
            "weather": "Fetches live Open-Meteo weather for the location.",
        },
    }
    system_prompt = (
        "You are the central orchestrator of AGRIWISE AI. Select ONLY the agents relevant to the farmer's "
        "request and available inputs. Do NOT blindly enable all agents. "
        "Note: the Farming Advisor Agent always runs last to synthesize results.\n"
        "Return valid JSON only matching schema:\n"
        '{"run_disease": bool, "disease_reason": str, "run_soil": bool, "soil_reason": str, '
        '"run_crop": bool, "crop_reason": str, "run_weather": bool, "weather_reason": str, "summary": str}'
    )

    try:
        completion = chat_completion(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(routing_context)},
            ],
            temperature=0.0,
            max_tokens=300,
            timeout=15.0,
            config=cfg,
        )
        raw = (completion["message"].get("content") or "").strip()
        if raw.startswith("```"):
            lines = raw.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines).strip()
        parsed = OrchestrationPlan.model_validate_json(raw)

        # Enforce hard safety & input constraints so explicitly provided inputs are never ignored
        # and missing-input agents aren't hallucinated.
        if has_image and not parsed.run_disease:
            parsed.run_disease = True
            parsed.disease_reason = "Forced by orchestrator: leaf image was uploaded."
        if has_soil_input and not parsed.run_soil:
            parsed.run_soil = True
            parsed.soil_reason = "Forced by orchestrator: soil parameters were submitted."
        if has_crop_input and not parsed.run_crop:
            parsed.run_crop = True
            parsed.crop_reason = "Forced by orchestrator: crop parameters were submitted."
        if not has_location and parsed.run_weather:
            parsed.run_weather = False
            parsed.weather_reason = "Skipped — no location provided for Open-Meteo lookup."
        if not (has_image or has_saved_scan) and parsed.run_disease:
            parsed.run_disease = False
            parsed.disease_reason = "Skipped — no leaf image or saved crop scan available."
        if not (has_soil_input or has_saved_soil) and parsed.run_soil:
            parsed.run_soil = False
            parsed.soil_reason = "Skipped — no soil measurements submitted or on file."

        routing_mode: Literal["ibm_watsonx", "openai_compatible"] = (
            "ibm_watsonx" if completion["provider"] == "ibm_watsonx" else "openai_compatible"
        )
        return parsed, routing_mode, parsed.summary
    except (LLMConfigurationError, LLMClientError, ValidationError, ValueError, json.JSONDecodeError) as exc:
        logger.info("LLM orchestrator routing fell back to deterministic router: %s", exc)
        return (
            fallback_plan,
            "deterministic_fallback",
            f"LLM router unavailable ({type(exc).__name__}); used deterministic router.",
        )


def _fetch_weather_context(location: str | None) -> WeatherContextResult:
    if not location or len(location.strip()) < 2:
        return WeatherContextResult(status="no_location")
    try:
        data = fetch_open_meteo_weather(location.strip())
        return WeatherContextResult(status="completed", **data)
    except WeatherServiceError as exc:
        return WeatherContextResult(status="failed", location=location.strip(), error=exc.detail)
    except Exception as exc:
        logger.warning("Unexpected weather error: %s", type(exc).__name__)
        return WeatherContextResult(
            status="failed",
            location=location.strip(),
            error=f"Weather service error: {type(exc).__name__}",
        )


def _collect_missing_information(
    *,
    query: str,
    plan: OrchestrationPlan,
    has_image: bool,
    has_soil_input: bool,
    has_saved_soil: bool,
    has_location: bool,
    disease_result: DiseaseAgentResult | None,
    soil_result: SoilAgentResult | None,
    crop_result: CropAgentResult | None,
) -> list[str]:
    missing: list[str] = []
    text = query.lower()

    if any(k in text for k in ("yellow", "spot", "blight", "leaf", "disease")) and not has_image:
        if not (disease_result and disease_result.status == "completed"):
            missing.append("Upload a clear close-up photo of the affected leaf for visual disease screening.")

    if any(k in text for k in ("yellow", "soil", "nutrient", "fertilizer", "ph")) and not (has_soil_input or has_saved_soil):
        missing.append("Provide recent soil test readings (pH, Nitrogen, Phosphorus, Potassium, moisture) to evaluate nutrient balance.")
    elif soil_result and soil_result.missing_parameters:
        missing.append(
            "Missing soil parameters for full assessment: " + ", ".join(soil_result.missing_parameters) + "."
        )

    if crop_result and crop_result.status == "insufficient_data" and crop_result.missing_parameters:
        missing.append(
            "Missing parameters for crop recommendation: " + ", ".join(crop_result.missing_parameters) + "."
        )

    if (plan.run_crop or any(k in text for k in ("weather", "yellow", "blight", "disease"))) and not has_location:
        missing.append("Share your city, village, or district to include live Open-Meteo weather context.")

    return list(dict.fromkeys(missing))


def run_agentic_workflow(
    *,
    query: str,
    language: str,
    conversation_id: int,
    user_id: int,
    base_dir: Path,
    upload_dir: Path,
    history: list[dict],
    image_bytes: bytes | None = None,
    image_content_type: str | None = None,
    image_filename: str | None = None,
    soil_input: SoilInputData | None = None,
    crop_input: CropInputData | None = None,
    location: str | None = None,
    saved_soil: dict | None = None,
    latest_scan: dict | None = None,
    use_saved_context: bool = True,
    llm_config: LLMProviderConfig | None = None,
) -> tuple[AgenticAssistantResponse, dict | None, WeatherContextResult | None]:
    """Orchestrate the four AGRIWISE AI agents with bounded parallel/sequential execution.

    Returns `(AgenticAssistantResponse, disease_persistence_payload, weather_record_payload)`.
    """
    cfg = llm_config or get_llm_config()

    has_image = image_bytes is not None
    has_soil_input = bool(soil_input and soil_input.model_dump(exclude_none=True))
    has_crop_input = bool(crop_input and crop_input.model_dump(exclude_none=True))
    effective_location = (location or (soil_input.location if soil_input else None) or "").strip() or None
    has_location = bool(effective_location and len(effective_location) >= 2)
    has_saved_soil = bool(use_saved_context and saved_soil)
    has_saved_scan = bool(use_saved_context and latest_scan)

    plan, routing_mode, routing_reason = _plan_with_llm(
        query=query,
        has_image=has_image,
        has_soil_input=has_soil_input,
        has_crop_input=has_crop_input,
        has_location=has_location,
        has_saved_soil=has_saved_soil,
        has_saved_scan=has_saved_scan,
        cfg=cfg,
    )

    traces: list[AgentTrace] = []
    disease_result: DiseaseAgentResult | None = None
    disease_persistence: dict | None = None
    soil_result: SoilAgentResult | None = None
    crop_result: CropAgentResult | None = None
    weather_result: WeatherContextResult | None = None

    # Bounded execution count guard
    steps_executed = 0

    # Stage 1: Independent agents & weather lookup run in parallel.
    stage1_futures: dict[str, tuple[object, float]] = {}
    with ThreadPoolExecutor(max_workers=3) as executor:
        if plan.run_disease and steps_executed < MAX_ORCHESTRATOR_STEPS:
            steps_executed += 1
            stage1_futures["disease"] = (
                executor.submit(
                    run_disease_agent,
                    image_bytes=image_bytes,
                    image_content_type=image_content_type,
                    image_filename=image_filename,
                    user_id=user_id,
                    base_dir=base_dir,
                    upload_dir=upload_dir,
                    latest_scan=latest_scan,
                    allow_latest_scan_fallback=has_saved_scan and not has_image,
                ),
                time.monotonic(),
            )
        if plan.run_soil and steps_executed < MAX_ORCHESTRATOR_STEPS:
            steps_executed += 1
            fallback_crop = (soil_input.crop if soil_input else None) or (
                latest_scan.get("crop") if latest_scan and use_saved_context else None
            )
            stage1_futures["soil"] = (
                executor.submit(
                    run_soil_agent,
                    soil_input=soil_input,
                    saved_soil=saved_soil,
                    use_saved_soil=use_saved_context,
                    fallback_crop=fallback_crop,
                ),
                time.monotonic(),
            )
        if plan.run_weather and has_location:
            stage1_futures["weather"] = (
                executor.submit(_fetch_weather_context, effective_location),
                time.monotonic(),
            )

        if "disease" in stage1_futures:
            future, start = stage1_futures["disease"]
            try:
                disease_result, disease_persistence = future.result(timeout=MAX_AGENT_TIMEOUT_SECONDS)
                elapsed = (time.monotonic() - start) * 1000
                status = "failed" if disease_result.status in ("invalid_image", "failed") else "completed"
                traces.append(AgentTrace(
                    agent="disease_agent",
                    label="Disease Agent",
                    status=status,
                    reason=plan.disease_reason,
                    duration_ms=round(elapsed, 1),
                    summary=disease_result.message,
                    error=disease_result.message if status == "failed" else None,
                ))
            except (FutureTimeoutError, Exception) as exc:
                elapsed = (time.monotonic() - start) * 1000
                disease_result = DiseaseAgentResult(
                    status="failed",
                    message=f"Disease Agent timed out or failed ({type(exc).__name__}).",
                    limitations=["Disease screening did not complete."],
                )
                traces.append(AgentTrace(
                    agent="disease_agent",
                    label="Disease Agent",
                    status="failed",
                    reason=plan.disease_reason,
                    duration_ms=round(elapsed, 1),
                    error=disease_result.message,
                ))
        else:
            traces.append(AgentTrace(
                agent="disease_agent",
                label="Disease Agent",
                status="skipped",
                reason=plan.disease_reason,
                duration_ms=0.0,
            ))

        if "soil" in stage1_futures:
            future, start = stage1_futures["soil"]
            try:
                soil_result = future.result(timeout=MAX_AGENT_TIMEOUT_SECONDS)
                elapsed = (time.monotonic() - start) * 1000
                traces.append(AgentTrace(
                    agent="soil_agent",
                    label="Soil Agent",
                    status="completed",
                    reason=plan.soil_reason,
                    duration_ms=round(elapsed, 1),
                    summary=f"{soil_result.condition} ({soil_result.data_source.replace('_', ' ')})",
                ))
            except (FutureTimeoutError, Exception) as exc:
                elapsed = (time.monotonic() - start) * 1000
                soil_result = SoilAgentResult(
                    status="failed",
                    condition="Soil analysis failed",
                    disclaimer="Soil Agent encountered an unexpected error.",
                )
                traces.append(AgentTrace(
                    agent="soil_agent",
                    label="Soil Agent",
                    status="failed",
                    reason=plan.soil_reason,
                    duration_ms=round(elapsed, 1),
                    error=f"Soil Agent failed ({type(exc).__name__}).",
                ))
        else:
            traces.append(AgentTrace(
                agent="soil_agent",
                label="Soil Agent",
                status="skipped",
                reason=plan.soil_reason,
                duration_ms=0.0,
            ))

        if "weather" in stage1_futures:
            future, start = stage1_futures["weather"]
            try:
                weather_result = future.result(timeout=MAX_AGENT_TIMEOUT_SECONDS)
            except (FutureTimeoutError, Exception) as exc:
                weather_result = WeatherContextResult(
                    status="failed",
                    location=effective_location,
                    error=f"Weather lookup failed ({type(exc).__name__}).",
                )
        elif has_location:
            weather_result = WeatherContextResult(status="skipped", location=effective_location)
        else:
            weather_result = WeatherContextResult(status="no_location")

    # Stage 2: Dependent Crop Agent (uses verified soil + weather outputs).
    if plan.run_crop and steps_executed < MAX_ORCHESTRATOR_STEPS:
        steps_executed += 1
        crop_start = time.monotonic()
        try:
            crop_result = run_crop_agent(
                model_path=base_dir / "models" / "crop_recommendation.joblib",
                crop_input=crop_input,
                soil_input=soil_input,
                saved_soil=saved_soil,
                weather=weather_result,
                use_saved_soil=use_saved_context,
            )
            elapsed = (time.monotonic() - crop_start) * 1000
            summary = (
                f"Top crop: {crop_result.recommendations[0]['crop']} ({crop_result.model_status})"
                if crop_result.status == "completed" and crop_result.recommendations
                else f"Missing inputs: {', '.join(crop_result.missing_parameters)}"
            )
            traces.append(AgentTrace(
                agent="crop_agent",
                label="Crop Agent",
                status="completed",
                reason=plan.crop_reason,
                duration_ms=round(elapsed, 1),
                summary=summary,
            ))
        except Exception as exc:
            elapsed = (time.monotonic() - crop_start) * 1000
            crop_result = CropAgentResult(
                status="failed",
                model_status="not_run",
                disclaimer=f"Crop Agent failed ({type(exc).__name__}).",
            )
            traces.append(AgentTrace(
                agent="crop_agent",
                label="Crop Agent",
                status="failed",
                reason=plan.crop_reason,
                duration_ms=round(elapsed, 1),
                error=crop_result.disclaimer,
            ))
    else:
        traces.append(AgentTrace(
            agent="crop_agent",
            label="Crop Agent",
            status="skipped",
            reason=plan.crop_reason,
            duration_ms=0.0,
        ))

    missing_information = _collect_missing_information(
        query=query,
        plan=plan,
        has_image=has_image,
        has_soil_input=has_soil_input,
        has_saved_soil=has_saved_soil,
        has_location=has_location,
        disease_result=disease_result,
        soil_result=soil_result,
        crop_result=crop_result,
    )

    # Stage 3: Farming Advisor Agent synthesizes verified findings via IBM watsonx.ai Granite.
    advisor_start = time.monotonic()
    advisor_result = run_farming_advisor_agent(
        query=query,
        language=language,
        history=history,
        disease_result=disease_result,
        soil_result=soil_result,
        crop_result=crop_result,
        weather=weather_result,
        missing_information=missing_information,
        llm_config=cfg,
    )
    advisor_elapsed = (time.monotonic() - advisor_start) * 1000
    traces.append(AgentTrace(
        agent="farming_advisor_agent",
        label="Farming Advisor Agent",
        status="failed" if advisor_result.status == "failed" else "completed",
        reason=(
            "Synthesized verified findings via IBM watsonx.ai Granite."
            if advisor_result.provider == "ibm_watsonx"
            else "Synthesized verified findings via configured LLM."
            if advisor_result.status == "completed"
            else f"Synthesized verified findings via local grounded fallback ({advisor_result.fallback_reason})."
        ),
        duration_ms=round(advisor_elapsed, 1),
        summary=f"Provider: {advisor_result.provider}",
    ))

    limitations: list[str] = []
    if disease_result:
        limitations.extend(disease_result.limitations)
    if soil_result and soil_result.status in ("partial", "insufficient_data"):
        limitations.append(soil_result.disclaimer)
    if crop_result and crop_result.status == "insufficient_data":
        limitations.append(crop_result.disclaimer)
    if weather_result and weather_result.status == "failed" and weather_result.error:
        limitations.append(f"Weather limitation: {weather_result.error}")
    if advisor_result.status == "fallback" and advisor_result.fallback_reason:
        limitations.append(f"Advisor fallback: {advisor_result.fallback_reason}")

    response = AgenticAssistantResponse(
        conversation_id=conversation_id,
        answer=advisor_result.guidance,
        provider=advisor_result.provider,
        fallback_reason=advisor_result.fallback_reason,
        routing_mode=routing_mode,
        routing_reason=routing_reason,
        agent_trace=traces,
        weather=weather_result,
        disease_result=disease_result,
        soil_result=soil_result,
        crop_result=crop_result,
        advisor_result=advisor_result,
        missing_information=missing_information,
        limitations=list(dict.fromkeys(limitations)),
        disclaimer=(
            "Preliminary AI-assisted guidance only. ML predictions and rule-based indicators are not "
            "definitive diagnoses or prescriptions; consult a local agricultural expert before field or chemical decisions."
        ),
    )
    return response, disease_persistence, weather_result
