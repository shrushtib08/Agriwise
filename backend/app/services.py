from collections.abc import Callable
import json
import logging
import os
from pathlib import Path
import re
import urllib.error
import urllib.request

from .llm import LLMClientError, LLMConfigurationError, chat_completion, get_llm_config

logger = logging.getLogger("agriwise.services")


DISEASE_KNOWLEDGE = {
    "Tomato_Early_blight": {
        "crop": "Tomato", "name": "Early blight",
        "symptoms": "Concentric brown spots, often with yellowing around lesions.",
        "causes": "Alternaria fungal infection favored by warm, humid conditions.",
        "prevention": "Use certified seed, rotate crops, improve spacing and airflow, avoid overhead irrigation.",
        "management": "Remove affected lower leaves and consult an agricultural expert for locally registered treatments.",
        "sources": "FAO Plant Health; ICAR crop protection guidance",
    },
    "Tomato_Late_blight": {
        "crop": "Tomato", "name": "Late blight",
        "symptoms": "Large water-soaked lesions that turn brown, with possible white growth on moist leaf undersides.",
        "causes": "Phytophthora infection favored by cool, wet weather.",
        "prevention": "Use resistant varieties, avoid overhead irrigation, and destroy infected plant debris.",
        "management": "Inspect plants frequently and seek local expert guidance for registered disease-control options.",
        "sources": "FAO Plant Health; EPPO",
    },
    "Tomato_healthy": {
        "crop": "Tomato", "name": "Healthy",
        "symptoms": "No major disease lesions observed.",
        "causes": "Not applicable.",
        "prevention": "Maintain balanced nutrition, crop sanitation, irrigation and regular scouting.",
        "management": "Continue routine monitoring.",
        "sources": "ICAR agricultural guidance",
    },
    "Potato_Early_blight": {
        "crop": "Potato", "name": "Early blight",
        "symptoms": "Dark, concentric leaf spots that expand and may cause yellowing.",
        "causes": "Alternaria infection under warm conditions.",
        "prevention": "Rotate crops and remove infected debris.",
        "management": "Use locally recommended, label-compliant control measures after expert confirmation.",
        "sources": "FAO Potato Health; ICAR",
    },
    "Potato_Late_blight": {
        "crop": "Potato", "name": "Late blight",
        "symptoms": "Water-soaked lesions with rapid spread in cool, humid weather.",
        "causes": "Phytophthora infection.",
        "prevention": "Use resistant varieties and certified seed.",
        "management": "Remove and isolate severely affected plants; consult a local plant-health expert.",
        "sources": "FAO Potato Health",
    },
    "Potato_healthy": {
        "crop": "Potato", "name": "Healthy",
        "symptoms": "No major disease lesions observed.",
        "causes": "Not applicable.",
        "prevention": "Maintain crop sanitation and monitor for rapid symptom changes.",
        "management": "Continue routine monitoring.",
        "sources": "ICAR agricultural guidance",
    },
    "Pepper_healthy": {
        "crop": "Pepper", "name": "Healthy",
        "symptoms": "No major disease lesions observed.",
        "causes": "Not applicable.",
        "prevention": "Maintain balanced irrigation and crop monitoring.",
        "management": "Continue routine monitoring.",
        "sources": "ICAR agricultural guidance",
    },
    "Pepper_Bacterial_spot": {
        "crop": "Pepper", "name": "Bacterial spot",
        "symptoms": "Small water-soaked leaf spots may become dark and angular; severe cases can cause yellowing and leaf drop.",
        "causes": "A bacterial infection that can spread on infected seed or transplants and through splashing water.",
        "prevention": "Use clean seed and transplants, choose resistant varieties where available, rotate away from peppers and tomatoes, and avoid handling wet plants.",
        "management": "Remove infected crop debris and avoid overhead irrigation. Confirm the cause with an agricultural expert before using any locally registered treatment.",
        "sources": "UC IPM; local agricultural extension",
    },
    "Rice_Bacterial_leaf_blight": {
        "crop": "Rice", "name": "Bacterial leaf blight",
        "symptoms": "Yellow or straw-colored streaks along leaf edges.",
        "causes": "Xanthomonas bacterial infection.",
        "prevention": "Use resistant varieties and manage irrigation and nitrogen appropriately.",
        "management": "Remove infected residues and consult local rice extension guidance.",
        "sources": "IRRI Rice Knowledge Bank",
    },
    "Rice_Bacterial_leaf_streak": {
        "crop": "Rice", "name": "Bacterial leaf streak",
        "symptoms": "Narrow, translucent water-soaked streaks between leaf veins can turn yellow or brown, especially in humid weather.",
        "causes": "Xanthomonas oryzae pv. oryzicola bacteria, spread by infected seed and splashing water.",
        "prevention": "Use clean seed and resistant varieties where available, remove infected residues, and avoid excessive nitrogen.",
        "management": "Symptoms can resemble other leaf problems. Confirm with rice extension staff, maintain balanced nutrition, and follow local disease guidance.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Bacterial_panicle_blight": {
        "crop": "Rice", "name": "Bacterial panicle blight",
        "symptoms": "Panicles may emerge but develop discolored spikelets, poor grain filling, or partially empty grains.",
        "causes": "Bacterial infection, commonly associated with Burkholderia glumae, favored by warm, humid conditions around flowering.",
        "prevention": "Use clean seed and locally adapted varieties, avoid excessive nitrogen, and reduce volunteer rice and crop residues.",
        "management": "There is no reliable cure once panicles are infected. Confirm the diagnosis and seek local rice extension advice before taking action.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Blast": {
        "crop": "Rice", "name": "Blast",
        "symptoms": "Leaf lesions are often spindle-shaped with pale or gray centers and darker margins; neck infection can weaken or break panicles.",
        "causes": "Magnaporthe oryzae fungal infection, favored by susceptible varieties and prolonged leaf wetness.",
        "prevention": "Choose resistant varieties where available, use healthy seed, avoid excessive nitrogen, and manage infected residues.",
        "management": "Scout fields and confirm suspected blast with local extension staff. Use only locally recommended, registered measures.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Brown_spot": {
        "crop": "Rice", "name": "Brown spot",
        "symptoms": "Small oval brown lesions may have gray centers and yellow margins, often appearing first on older leaves.",
        "causes": "Bipolaris oryzae fungal infection; seed infection and crop stress can contribute.",
        "prevention": "Use clean seed, maintain balanced crop nutrition based on soil tests, and manage infected residues.",
        "management": "Confirm the diagnosis because leaf spots have several causes. Ask local rice extension staff for variety- and region-specific advice.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Dead_heart": {
        "crop": "Rice", "name": "Dead heart (stem borer damage)",
        "symptoms": "A young central shoot dries and may pull out easily; stem borer damage later in the season can cause pale, empty panicles called whiteheads.",
        "causes": "Larvae of rice stem borers feeding inside stems; this is pest damage, not an infectious disease.",
        "prevention": "Monitor for egg masses and damaged shoots, use locally recommended planting schedules, manage stubble, and conserve beneficial insects.",
        "management": "Inspect and sample plants to confirm stem borer activity. Follow local integrated-pest-management thresholds; do not apply insecticides based only on an image result.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Downy_mildew": {
        "crop": "Rice", "name": "Downy mildew",
        "symptoms": "Yellow-green streaking, distorted or stunted leaves, and abnormal tillers may occur in wet conditions.",
        "causes": "Sclerophthora macrospora infection associated with persistent moisture; symptoms can resemble other rice disorders.",
        "prevention": "Use healthy seed and locally adapted varieties, improve drainage where practical, and remove affected residues.",
        "management": "Seek confirmation from a rice plant-health expert before treatment; follow local guidance for water and crop-residue management.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_healthy": {
        "crop": "Rice", "name": "Healthy",
        "symptoms": "No major disease or pest symptoms are visible in the assessed image.",
        "causes": "Not applicable.",
        "prevention": "Continue field scouting and maintain crop nutrition and water management suited to the variety and growth stage.",
        "management": "Continue routine monitoring; a healthy-looking image does not rule out problems elsewhere in the field.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Hispa": {
        "crop": "Rice", "name": "Rice hispa",
        "symptoms": "Adults scrape leaf surfaces, leaving white streaks; larvae can mine leaves and cause pale, damaged patches.",
        "causes": "Feeding by the rice hispa beetle, Dicladispa armigera.",
        "prevention": "Scout fields and field margins, remove grassy weed hosts where appropriate, and conserve natural enemies.",
        "management": "Confirm the insect and assess field damage. For small areas, remove affected leaves where practical; follow local integrated-pest-management advice for control thresholds.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Rice_Tungro": {
        "crop": "Rice", "name": "Rice tungro",
        "symptoms": "Plants may be stunted with yellow-to-orange leaves, fewer tillers, and delayed or poor panicle development.",
        "causes": "A viral disease complex transmitted by green leafhoppers.",
        "prevention": "Use resistant varieties where available, coordinate planting locally, and remove volunteer rice and weed hosts.",
        "management": "There is no curative treatment for infected plants. Confirm suspected tungro and follow local extension advice for resistant varieties and vector management.",
        "sources": "IRRI Rice Knowledge Bank; local rice extension",
    },
    "Tomato_Bacterial_spot": {
        "crop": "Tomato", "name": "Bacterial spot",
        "symptoms": "Small water-soaked leaf spots can become dark and angular; fruit may develop raised, scabby spots.",
        "causes": "Xanthomonas bacteria spread by infected seed or transplants and by splashing water.",
        "prevention": "Use clean seed and transplants, choose resistant varieties where available, rotate crops, and avoid overhead irrigation and handling wet plants.",
        "management": "Remove infected debris and confirm the diagnosis. Ask local extension staff about locally registered options before treatment.",
        "sources": "UC IPM; local agricultural extension",
    },
    "Tomato_Leaf_Mold": {
        "crop": "Tomato", "name": "Leaf mold",
        "symptoms": "Pale yellow patches may appear on upper leaf surfaces, with olive-green or brown fuzzy growth underneath in humid conditions.",
        "causes": "Passalora fulva fungal infection favored by high humidity and poor airflow.",
        "prevention": "Improve spacing and ventilation, avoid overhead watering, and choose resistant varieties where available.",
        "management": "Remove affected leaves and crop debris when practical, reduce prolonged leaf wetness, and seek local advice if symptoms spread.",
        "sources": "UC IPM; local agricultural extension",
    },
    "Tomato_Septoria_leaf_spot": {
        "crop": "Tomato", "name": "Septoria leaf spot",
        "symptoms": "Many small round spots with pale centers and dark margins often begin on lower leaves; tiny dark fruiting bodies may be visible in the centers.",
        "causes": "Septoria lycopersici fungal infection spread by splashing water and infected plant debris.",
        "prevention": "Rotate crops, mulch to reduce soil splash, avoid overhead irrigation, and remove infected leaves and debris.",
        "management": "Confirm the cause and improve sanitation and airflow. Consult local extension staff for region-specific control options.",
        "sources": "UC IPM; Cornell Cooperative Extension",
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "crop": "Tomato", "name": "Two-spotted spider mites",
        "symptoms": "Fine pale stippling can develop into bronzing or leaf drying; fine webbing may be visible under leaves in heavier infestations.",
        "causes": "Two-spotted spider mites feeding on leaf undersides, often increasing in hot, dry, dusty conditions.",
        "prevention": "Monitor leaf undersides, reduce dust and plant stress, and conserve predatory mites and other beneficial insects.",
        "management": "Confirm mites with close inspection. Avoid unnecessary broad-spectrum insecticides that can harm natural enemies; seek local integrated-pest-management advice.",
        "sources": "UC IPM; local agricultural extension",
    },
    "Tomato_Target_Spot": {
        "crop": "Tomato", "name": "Target spot",
        "symptoms": "Brown leaf lesions may show concentric rings; stems and fruit can also develop dark, sunken lesions.",
        "causes": "Corynespora cassiicola fungal infection favored by warm, humid conditions and prolonged leaf wetness.",
        "prevention": "Improve spacing and airflow, use drip irrigation where possible, and remove infected crop debris.",
        "management": "Confirm the diagnosis because several tomato diseases cause ringed spots. Follow local extension guidance for management.",
        "sources": "UC IPM; local agricultural extension",
    },
    "Tomato_Tomato_Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato", "name": "Tomato yellow leaf curl virus",
        "symptoms": "Young leaves may yellow and curl upward; plants can become stunted with reduced flowering and fruit set.",
        "causes": "A begomovirus transmitted by whiteflies; infected transplants and nearby host plants can contribute to spread.",
        "prevention": "Use healthy transplants and resistant varieties where available, control volunteer tomatoes and weed hosts, and monitor whiteflies.",
        "management": "There is no cure for infected plants. Confirm the diagnosis and seek local advice on removal and integrated whitefly management.",
        "sources": "UC IPM; University of Florida IFAS Extension",
    },
    "Tomato_Tomato_mosaic_virus": {
        "crop": "Tomato", "name": "Tomato mosaic virus",
        "symptoms": "Leaves may show light-and-dark green mottling, distortion, or reduced growth; symptoms vary with variety and conditions.",
        "causes": "A mechanically transmitted virus that can spread through infected seed, sap, hands, tools, or plant debris.",
        "prevention": "Use clean seed, resistant varieties where available, and good hand and tool hygiene; avoid handling plants after tobacco use.",
        "management": "There is no curative treatment. Confirm the diagnosis, remove infected plants carefully, and follow local guidance for sanitation and disposal.",
        "sources": "UC IPM; Penn State Extension",
    },
}


def analyze_soil(ph: float, nitrogen: float, phosphorus: float, potassium: float, moisture: float, crop: str) -> dict:
    issues = []
    if ph < 5.5:
        issues.append("Soil is acidic; consider liming only after a soil test confirms need.")
    elif ph > 7.8:
        issues.append("Soil is alkaline; test micronutrients and improve availability with expert guidance.")
    else:
        issues.append("Soil pH is within the broad 5.5-7.8 range.")
    for nutrient, value in (("Nitrogen", nitrogen), ("Phosphorus", phosphorus), ("Potassium", potassium)):
        if value < 20:
            issues.append(f"{nutrient} appears low; conduct an accredited soil test before fertilization.")
        elif value > 70:
            issues.append(f"{nutrient} appears high; avoid additional application until confirmed.")
        else:
            issues.append(f"{nutrient} level is in a moderate indicative range.")
    if moisture < 30:
        issues.append("Moisture is low; review irrigation timing and soil moisture conservation.")
    elif moisture > 80:
        issues.append("Moisture is very high; risk of waterlogging and root diseases.")
    else:
        issues.append("Moisture is within a generally workable indicative range.")
    return {
        "condition": "Requires attention" if len([x for x in issues if "low" in x.lower() or "high" in x.lower() or "acidic" in x.lower() or "alkaline" in x.lower()]) else "Generally balanced",
        "indicators": issues,
        "crop": crop,
        "disclaimer": "Indicative analysis only. Confirm decisions with an accredited soil test and local agricultural expert.",
    }


def retrieve_agricultural_context(message: str, limit: int = 3) -> list[dict]:
    documents = [
        {
            "text": f"{data['crop']} {data['name']}. Symptoms: {data['symptoms']} Causes: {data['causes']} Prevention: {data['prevention']} Management: {data['management']}",
            "source": data["sources"],
        }
        for data in DISEASE_KNOWLEDGE.values()
    ]
    documents.extend([
        {
            "text": "Soil health: test pH and available nitrogen, phosphorus and potassium. Interpret nutrient values using local soil laboratory units and crop-specific recommendations before adding fertilizer.",
            "source": "Soil testing best practice; consult local agricultural extension",
        },
        {
            "text": "Irrigation: use crop growth stage and root-zone soil moisture. Avoid waterlogging and reduce leaf wetness where fungal or bacterial disease is a concern.",
            "source": "General crop water management guidance",
        },
        {
            "text": "Crop choice depends on season, local climate, irrigation, soil test, variety availability and market access. A model recommendation is preliminary and not a substitute for local agronomic advice.",
            "source": "General crop planning guidance",
        },
    ])
    terms = set(re.findall(r"[a-z0-9]+", message.lower()))
    scored = []
    for document in documents:
        doc_terms = set(re.findall(r"[a-z0-9]+", document["text"].lower()))
        score = len({term for term in terms if len(term) > 2 and term in doc_terms})
        if score:
            scored.append((score, document))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [document for _, document in scored[:limit]]


def local_assistant_answer(message: str, language: str = "en", context: list[dict] | None = None) -> str:
    text = message.lower()
    if any(word in text for word in ("soil", "fertilizer", "nitrogen", "ph")):
        answer = "For soil questions, test pH, nitrogen, phosphorus and potassium before fertilizer decisions. Match recommendations to the crop and local soil laboratory advice."
    elif any(word in text for word in ("blight", "spot", "leaf", "disease")):
        answer = "This may have several causes. Upload a clear leaf image for detection, isolate severely affected plants, improve airflow, avoid overhead watering, and seek local agricultural advice."
    elif any(word in text for word in ("water", "irrigation", "moisture")):
        answer = "Use soil moisture and crop stage rather than a fixed schedule. Avoid waterlogging, irrigate near the root zone, and conserve moisture with appropriate mulching."
    else:
        answer = "Good farming decisions use local crop-stage, weather and soil information. Please share the crop, symptoms or soil values for more specific guidance."
    if language != "en":
        answer += " [Local fallback is currently English; configure the multilingual assistant provider for a translated response.]"
    if context:
        answer += "\n\nRelevant knowledge-base context:\n" + "\n".join(
            f"- {item['text']} (Reference: {item['source']})" for item in context
        )
    return answer


AGRIWISE_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_agricultural_knowledge",
            "description": "Search the built-in agricultural knowledge base for information relevant to the user's question.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "A concise agricultural search query"}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_latest_crop_scan",
            "description": "Read the signed-in user's most recent crop image scan when they ask about their scan or previous result.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def generate_assistant_answer(
    message: str,
    language: str,
    context: list[dict],
    history: list[dict],
    tool_executor: dict[str, Callable[[dict], object]] | None = None,
) -> dict:
    cfg = get_llm_config()
    if not cfg.is_configured:
        return {
            "answer": local_assistant_answer(message, language, context),
            "provider": "local_knowledge_fallback",
            "fallback_reason": "LLM provider is not fully configured.",
            "agent_tools_used": [],
        }

    language_names = {
        "en": "English", "kn": "Kannada", "hi": "Hindi", "te": "Telugu",
        "ta": "Tamil", "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali",
        "gu": "Gujarati", "pa": "Punjabi", "or": "Odia", "as": "Assamese",
    }
    context_text = "\n\n".join(
        f"Knowledge: {item['text']}\nReference: {item['source']}" for item in context
    ) or "No directly relevant reference was retrieved. Ask clarifying questions rather than inventing facts."
    messages = [
        {
            "role": "system",
            "content": (
                "You are AGRIWISE AI, a careful agricultural information assistant. "
                f"Answer in {language_names.get(language, 'English')}. Use the provided retrieved context "
                "when relevant, distinguish general information from diagnosis, and never invent a diagnosis, "
                "pesticide dosage, chemical mixture, or claim that weather is live. For severe crop damage, "
                "recommend a local agricultural expert. Keep answers understandable and practical. "
                "You may use the available read-only tools when they help answer the user's request. "
                "Only inspect the user's latest scan when they ask about their own scan or result. "
                "Never claim to have used a tool unless its result is present."
                + ("" if tool_executor else f"\n\nRetrieved knowledge:\n{context_text}")
            ),
        },
    ]
    messages.extend(history[-6:])
    messages.append({"role": "user", "content": message})

    used_tools: list[str] = []
    try:
        for iteration in range(4):
            tools_enabled = tool_executor is not None and iteration < 3
            completion = chat_completion(
                messages,
                temperature=0.3,
                tools=AGRIWISE_AGENT_TOOLS if tools_enabled else None,
                tool_choice="auto" if tools_enabled else None,
                config=cfg,
            )
            assistant_message = completion["message"]
            tool_calls = assistant_message.get("tool_calls") or []
            if not tool_calls:
                answer = assistant_message.get("content")
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("The configured provider returned an empty answer")
                return {
                    "answer": answer.strip(),
                    "provider": completion["provider"],
                    "agent_tools_used": used_tools,
                }
            if not tools_enabled:
                break

            messages.append(assistant_message)
            for tool_call in tool_calls:
                function = tool_call["function"]
                name = function["name"]
                if name not in tool_executor:
                    result = {"error": "This tool is not available."}
                elif len(used_tools) >= 3:
                    result = {"error": "The agent reached its tool-call limit."}
                else:
                    arguments = json.loads(function.get("arguments") or "{}")
                    if not isinstance(arguments, dict):
                        raise ValueError("The assistant returned invalid tool arguments")
                    result = tool_executor[name](arguments)
                    used_tools.append(name)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": json.dumps(result),
                })
    except LLMConfigurationError as exc:
        return {
            "answer": local_assistant_answer(message, language, context),
            "provider": "local_knowledge_fallback",
            "fallback_reason": str(exc),
            "agent_tools_used": used_tools,
        }
    except (LLMClientError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
        logger.warning("Assistant LLM fallback triggered: %s", exc)
        return {
            "answer": local_assistant_answer(message, language, context),
            "provider": "local_knowledge_fallback",
            "fallback_reason": f"{cfg.provider_name} is temporarily unavailable or returned an error.",
            "agent_tools_used": used_tools,
        }
    return {
        "answer": local_assistant_answer(message, language, context),
        "provider": "local_knowledge_fallback",
        "fallback_reason": "The assistant could not complete its bounded tool workflow.",
        "agent_tools_used": used_tools,
    }


def recommend_crops(features: dict, model_path: Path | None = None) -> dict:
    if model_path and model_path.exists():
        import joblib
        import pandas as pd

        model = joblib.load(model_path)
        input_frame = pd.DataFrame([{
            "N": features["nitrogen"],
            "P": features["phosphorus"],
            "K": features["potassium"],
            "temperature": features["temperature"],
            "humidity": features["humidity"],
            "ph": features["ph"],
            "rainfall": features["rainfall"],
        }])
        probabilities = model.predict_proba(input_frame)[0]
        ranked = sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True)[:3]
        return {
            "recommendations": [
                {
                    "crop": str(crop),
                    "score": float(score),
                    "reason": "Ranked by the trained Random Forest using the submitted soil and climate values.",
                }
                for crop, score in ranked
            ],
            "disclaimer": "Model output is preliminary. Confirm local season, irrigation, soil test and market suitability with an agricultural expert.",
            "model_status": "trained_random_forest",
        }

    candidates = [
        ("Rice", 0.82, "Suited to higher rainfall and warm humidity"),
        ("Maize", 0.78, "Adaptable when temperature and drainage are suitable"),
        ("Pulses", 0.74, "Useful for crop rotation and moderate nutrient conditions"),
        ("Groundnut", 0.70, "May suit warm, well-drained soils"),
        ("Cotton", 0.68, "Consider where climate and market access are suitable"),
    ]
    if features["humidity"] < 45:
        candidates[2] = ("Groundnut", 0.79, "Lower humidity and warm conditions may be more suitable")
    if features["rainfall"] > 180:
        candidates[0] = ("Rice", 0.88, "High rainfall supports rice where water is manageable")
    return {
        "recommendations": [{"crop": crop, "score": score, "reason": reason} for crop, score, reason in candidates[:3]],
        "disclaimer": "Preliminary recommendation only. Confirm local climate, season, irrigation, soil test and market suitability.",
        "model_status": "rule_based_demo",
    }
