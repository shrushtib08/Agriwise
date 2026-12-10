"""Farming Advisor Agent: synthesizes verified agent results via IBM watsonx.ai Granite."""

from __future__ import annotations

import json
import logging

from ..llm import LLMClientError, LLMConfigurationError, LLMProviderConfig, chat_completion, get_llm_config
from ..services import local_assistant_answer, retrieve_agricultural_context
from .schemas import (
    AdvisorAgentResult,
    CropAgentResult,
    DiseaseAgentResult,
    SoilAgentResult,
    WeatherContextResult,
)

logger = logging.getLogger("agriwise.agents.advisor")

LANGUAGE_NAMES = {
    "en": "English", "kn": "Kannada", "hi": "Hindi", "te": "Telugu",
    "ta": "Tamil", "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali",
    "gu": "Gujarati", "pa": "Punjabi", "or": "Odia", "as": "Assamese",
}

SAFETY_NOTES = [
    "Treat ML disease and crop predictions as preliminary screening signals, not definitive diagnoses.",
    "Never apply unverified chemical mixtures or dosages; verify registered treatments with a local agricultural expert.",
    "Consult an accredited agronomist or local agricultural extension office for severe crop damage or soil remediation.",
]


def _build_evidence_bundle(
    *,
    query: str,
    disease_result: DiseaseAgentResult | None,
    soil_result: SoilAgentResult | None,
    crop_result: CropAgentResult | None,
    weather: WeatherContextResult | None,
    knowledge_context: list[dict],
    missing_information: list[str],
) -> dict:
    return {
        "farmer_query": query,
        "disease_agent": disease_result.model_dump() if disease_result else None,
        "soil_agent": soil_result.model_dump() if soil_result else None,
        "crop_agent": crop_result.model_dump() if crop_result else None,
        "weather_context": weather.model_dump() if weather else None,
        "knowledge_base_context": knowledge_context,
        "missing_information": missing_information,
    }


def _build_local_fallback_guidance(
    *,
    query: str,
    language: str,
    disease_result: DiseaseAgentResult | None,
    soil_result: SoilAgentResult | None,
    crop_result: CropAgentResult | None,
    weather: WeatherContextResult | None,
    knowledge_context: list[dict],
    missing_information: list[str],
) -> tuple[str, list[str], list[str]]:
    sections: list[str] = []
    next_steps: list[str] = []
    questions: list[str] = []

    if disease_result and disease_result.status == "completed":
        conf = f"{disease_result.confidence:.1%}" if disease_result.confidence is not None else "unknown"
        sections.append(
            f"Disease screening ({disease_result.source.replace('_', ' ')}): "
            f"predicted {disease_result.disease} on {disease_result.crop or 'crop unconfirmed'} "
            f"(confidence {conf})."
        )
        if disease_result.knowledge:
            if disease_result.knowledge.get("causes"):
                sections.append(f"Possible cause: {disease_result.knowledge['causes']}")
            if disease_result.knowledge.get("management"):
                next_steps.append(disease_result.knowledge["management"])
            if disease_result.knowledge.get("prevention"):
                next_steps.append(disease_result.knowledge["prevention"])
        if disease_result.uncertain:
            next_steps.append("Confidence is below 60%; capture a sharper close-up leaf photo in daylight and inspect multiple leaves.")
    elif disease_result and disease_result.status in ("model_not_ready", "invalid_image", "failed"):
        sections.append(f"Disease screening unavailable: {disease_result.message}")

    if soil_result and soil_result.status in ("completed", "partial"):
        measured_str = ", ".join(f"{k}={v}" for k, v in soil_result.measured_parameters.items())
        sections.append(
            f"Soil assessment ({soil_result.data_source.replace('_', ' ')}, rule-based): "
            f"{soil_result.condition} based on {measured_str}."
        )
        if soil_result.indicators:
            sections.append("Key soil indicators: " + " ".join(soil_result.indicators[:3]))
        if soil_result.missing_parameters:
            questions.append(
                "Please share missing soil parameters ("
                + ", ".join(soil_result.missing_parameters)
                + ") from an accredited soil test for a complete soil assessment."
            )
    elif soil_result and soil_result.status == "insufficient_data":
        sections.append("Soil assessment: no measured soil values were provided or available on file.")

    if crop_result and crop_result.status == "completed":
        top_crops = ", ".join(
            f"{item['crop']} ({round(float(item['score']) * 100)}%)"
            for item in crop_result.recommendations[:3]
        )
        sections.append(
            f"Crop recommendation ({crop_result.model_status.replace('_', ' ')}): {top_crops}."
        )
    elif crop_result and crop_result.status == "insufficient_data":
        questions.append(
            "To run crop recommendation, please provide: " + ", ".join(crop_result.missing_parameters) + "."
        )

    if weather and weather.status == "completed":
        sections.append(
            f"Weather ({weather.location}): {weather.temperature}°C, {weather.humidity}% humidity, "
            f"{weather.rainfall} mm rainfall ({weather.condition}). {weather.advisory}"
        )
    elif weather and weather.status == "failed":
        sections.append(f"Weather lookup failed ({weather.error}); guidance below does not assume live weather.")

    if not sections:
        sections.append(local_assistant_answer(query, language, knowledge_context))
    elif language != "en":
        sections.append(
            "[Local fallback synthesis is in English; configure IBM watsonx.ai for multilingual output.]"
        )

    for item in missing_information:
        if item not in questions:
            questions.append(item)

    if not next_steps:
        next_steps.append("Inspect affected plants across multiple parts of the field and record symptom progression.")
    next_steps.append("Verify any diagnosis or treatment decision with a local agricultural extension officer.")

    return "\n\n".join(sections), next_steps, questions


def _parse_advisor_json(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("guidance"), str) and parsed["guidance"].strip():
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def run_farming_advisor_agent(
    *,
    query: str,
    language: str = "en",
    history: list[dict] | None = None,
    disease_result: DiseaseAgentResult | None = None,
    soil_result: SoilAgentResult | None = None,
    crop_result: CropAgentResult | None = None,
    weather: WeatherContextResult | None = None,
    missing_information: list[str] | None = None,
    llm_config: LLMProviderConfig | None = None,
) -> AdvisorAgentResult:
    """Generate contextual farming advice using IBM watsonx.ai Granite or grounded fallback."""
    missing = list(missing_information or [])

    search_terms = [query]
    if disease_result and disease_result.disease:
        search_terms.append(f"{disease_result.crop or ''} {disease_result.disease}")
    if soil_result and soil_result.crop:
        search_terms.append(soil_result.crop)
    knowledge_context = retrieve_agricultural_context(" ".join(search_terms), limit=4)
    retrieved_sources = list(dict.fromkeys(item["source"] for item in knowledge_context))

    cfg = llm_config or get_llm_config()
    if not cfg.is_configured:
        guidance, next_steps, questions = _build_local_fallback_guidance(
            query=query,
            language=language,
            disease_result=disease_result,
            soil_result=soil_result,
            crop_result=crop_result,
            weather=weather,
            knowledge_context=knowledge_context,
            missing_information=missing,
        )
        return AdvisorAgentResult(
            status="fallback",
            provider="local_knowledge_fallback",
            model=None,
            fallback_reason="IBM watsonx.ai / LLM provider is not fully configured.",
            guidance=guidance,
            next_steps=next_steps,
            missing_information_questions=questions,
            safety_notes=SAFETY_NOTES,
            retrieved_sources=retrieved_sources,
        )

    evidence = _build_evidence_bundle(
        query=query,
        disease_result=disease_result,
        soil_result=soil_result,
        crop_result=crop_result,
        weather=weather,
        knowledge_context=knowledge_context,
        missing_information=missing,
    )
    target_language = LANGUAGE_NAMES.get(language, "English")
    system_prompt = (
        "You are the Farming Advisor Agent inside AGRIWISE AI. "
        f"Respond in {target_language}. "
        "Synthesize ONLY the verified agent results and retrieved knowledge provided in the evidence JSON. "
        "Strict rules:\n"
        "1. Treat ML predictions (MobileNetV2 disease, Random Forest crop) as preliminary predictions, never definitive diagnoses.\n"
        "2. Never fabricate soil measurements, weather readings, confidence numbers, or test results.\n"
        "3. Never recommend specific pesticide dosages, application rates, or unverified chemical mixtures.\n"
        "4. Explicitly mention uncertainty, model limitations, and missing information, and ask the farmer for missing inputs when needed.\n"
        "5. Recommend consulting a local agricultural expert for severe crop damage or chemical treatments.\n"
        "Return valid JSON only with keys: "
        '{"guidance": str, "next_steps": [str], "missing_information_questions": [str]}.'
    )
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    for item in (history or [])[-4:]:
        if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({
        "role": "user",
        "content": "Verified evidence JSON:\n" + json.dumps(evidence, ensure_ascii=False),
    })

    try:
        completion = chat_completion(
            messages,
            temperature=0.2,
            max_tokens=900,
            config=cfg,
        )
        content = completion["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Empty advisor completion")

        parsed = _parse_advisor_json(content)
        if parsed:
            guidance = parsed["guidance"].strip()
            next_steps = [str(s).strip() for s in (parsed.get("next_steps") or []) if str(s).strip()][:6]
            questions = [
                str(q).strip() for q in (parsed.get("missing_information_questions") or []) if str(q).strip()
            ][:5]
        else:
            guidance = content.strip()
            next_steps = [
                "Verify any preliminary ML prediction against field symptoms across multiple plants.",
                "Consult a local agricultural extension expert before applying chemical treatments.",
            ]
            questions = list(missing)

        return AdvisorAgentResult(
            status="completed",
            provider=completion["provider"],
            model=completion["model"],
            fallback_reason=None,
            guidance=guidance,
            next_steps=next_steps,
            missing_information_questions=questions,
            safety_notes=SAFETY_NOTES,
            retrieved_sources=retrieved_sources,
        )
    except (LLMConfigurationError, LLMClientError, ValueError) as exc:
        logger.warning("Farming Advisor falling back due to LLM error: %s", exc)
        guidance, next_steps, questions = _build_local_fallback_guidance(
            query=query,
            language=language,
            disease_result=disease_result,
            soil_result=soil_result,
            crop_result=crop_result,
            weather=weather,
            knowledge_context=knowledge_context,
            missing_information=missing,
        )
        return AdvisorAgentResult(
            status="fallback",
            provider="local_knowledge_fallback",
            model=cfg.model or None,
            fallback_reason=str(exc),
            guidance=guidance,
            next_steps=next_steps,
            missing_information_questions=questions,
            safety_notes=SAFETY_NOTES,
            retrieved_sources=retrieved_sources,
        )
