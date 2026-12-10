"""Shared domain services reused by REST endpoints and multi-agent workers."""

from __future__ import annotations

from datetime import datetime
import json
import logging
from pathlib import Path
import threading
import urllib.error
import urllib.parse
import urllib.request

from .services import DISEASE_KNOWLEDGE, analyze_soil, recommend_crops

logger = logging.getLogger("agriwise.domain")

ALLOWED_IMAGE_TYPES = ("image/jpeg", "image/png", "image/webp")
MAX_IMAGE_BYTES = 10 * 1024 * 1024

_model_lock = threading.Lock()
_disease_model_cache: dict[tuple[str, int], object] = {}


class DomainValidationError(ValueError):
    """Raised when user-supplied domain input (such as an image) is invalid."""


class DomainDependencyError(RuntimeError):
    """Raised when a required runtime dependency (e.g. TensorFlow) is unavailable."""


class WeatherServiceError(RuntimeError):
    """Raised when geocoding or Open-Meteo weather retrieval fails."""

    def __init__(self, detail: str, *, status_code: int = 502):
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def resolve_disease_label(label: str) -> tuple[str | None, str, dict]:
    crop_part, separator, disease_part = label.partition("___")
    crop_aliases = {
        "pepper bell": "Pepper",
        "pepper, bell": "Pepper",
        "pepper": "Pepper",
        "rice": "Rice",
        "tomato": "Tomato",
        "potato": "Potato",
    }
    if separator:
        crop_name = crop_aliases.get(crop_part.lower().replace("_", " "), crop_part.replace("_", " ").strip())
        normalized_disease = disease_part.replace(" ", "_").replace("-", "_")
        key = f"{crop_name}_{normalized_disease}"
        data = next(
            (value for known_key, value in DISEASE_KNOWLEDGE.items() if known_key.lower() == key.lower()),
            None,
        )
        if data:
            return crop_name, data["name"], data
        disease_name = "Healthy" if normalized_disease.lower() == "healthy" else normalized_disease.replace("_", " ")
        return crop_name, disease_name, {}
    for known_label, data in DISEASE_KNOWLEDGE.items():
        if label.lower() == known_label.lower():
            return data["crop"], data["name"], data
    return None, label.replace("_", " ").replace("-", " "), {}


def _load_disease_model(model_path: Path, tf_module):
    stat = model_path.stat()
    cache_key = (str(model_path.resolve()), stat.st_mtime_ns)
    with _model_lock:
        model = _disease_model_cache.get(cache_key)
        if model is None:
            model = tf_module.keras.models.load_model(model_path)
            _disease_model_cache.clear()
            _disease_model_cache[cache_key] = model
        return model


def validate_and_save_image(
    content: bytes,
    content_type: str | None,
    filename: str | None,
    user_id: int,
    upload_dir: Path,
) -> tuple[object, Path]:
    if content_type not in ALLOWED_IMAGE_TYPES:
        raise DomainValidationError("Upload a JPEG, PNG or WebP image")
    if len(content) > MAX_IMAGE_BYTES:
        raise DomainValidationError("Image must be smaller than 10 MB")
    if not content:
        raise DomainValidationError("Uploaded image file is empty")

    import cv2
    import numpy as np

    arr = np.frombuffer(content, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise DomainValidationError("Invalid image file")
    decoded = cv2.resize(decoded, (224, 224))

    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename or "leaf.jpg").name or "leaf.jpg"
    saved_name = f"{user_id}_{int(datetime.utcnow().timestamp())}_{safe_name}"
    path = upload_dir / saved_name
    path.write_bytes(content)
    return decoded, path


def run_disease_inference(decoded_bgr, saved_image_path: Path, base_dir: Path) -> dict:
    model_path = base_dir / "models" / "crop_disease_mobilenet.h5"
    classes_path = base_dir / "models" / "class_names.json"
    if not model_path.exists() or not classes_path.exists():
        return {
            "status": "model_not_ready",
            "message": "A trained crop disease model is not available. Train the model using ml/training/train_disease_model.py before inference.",
            "image_path": str(saved_image_path),
            "image_url": f"/api/uploads/{saved_image_path.name}",
        }

    try:
        import cv2
        import numpy as np
        import tensorflow as tf
    except ImportError as exc:
        raise DomainDependencyError(
            "TensorFlow is unavailable. Install backend requirements before inference."
        ) from exc

    model = _load_disease_model(model_path, tf)
    class_names = json.loads(classes_path.read_text(encoding="utf-8"))
    disease_metadata_path = base_dir / "models" / "disease_model_metadata.json"
    disease_metadata = (
        json.loads(disease_metadata_path.read_text(encoding="utf-8"))
        if disease_metadata_path.exists() else {}
    )
    preprocessing = disease_metadata.get("preprocessing", "rescale_0_1")
    rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    if preprocessing == "mobilenet_v2":
        rgb = tf.keras.applications.mobilenet_v2.preprocess_input(rgb)
    elif preprocessing == "rescale_0_1":
        rgb /= 255.0
    else:
        raise RuntimeError("Disease model has an unsupported preprocessing configuration")

    probabilities = model.predict(np.expand_dims(rgb, axis=0), verbose=0)[0]
    index = int(np.argmax(probabilities))
    confidence = float(probabilities[index])
    label = class_names[index]
    crop_name, disease_name, knowledge = resolve_disease_label(label)
    if confidence < 0.60:
        predicted = "Uncertain / unsupported"
        crop_name = None
        uncertain = True
    else:
        predicted = disease_name
        uncertain = False

    return {
        "status": "completed",
        "crop": crop_name,
        "disease": predicted,
        "raw_label": label,
        "confidence": confidence,
        "uncertain": uncertain,
        "model_mode": disease_metadata.get("training_mode", "legacy_or_unrecorded"),
        "model_warning": disease_metadata.get("warning"),
        "knowledge": knowledge,
        "image_path": str(saved_image_path),
        "image_url": f"/api/uploads/{saved_image_path.name}",
    }


def fetch_open_meteo_weather(location: str) -> dict:
    cleaned = (location or "").strip()
    if len(cleaned) < 2:
        raise WeatherServiceError("Location must be at least 2 characters.", status_code=422)

    geocoding_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({
        "name": cleaned,
        "count": 1,
        "language": "en",
        "format": "json",
    })
    try:
        with urllib.request.urlopen(geocoding_url, timeout=12) as response:
            places = json.loads(response.read().decode("utf-8")).get("results", [])
        if not places:
            raise WeatherServiceError(f"Could not find a location matching '{cleaned}'", status_code=404)
        place = places[0]
        forecast_url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
            "daily": "precipitation_sum",
            "timezone": "auto",
            "forecast_days": 1,
        })
        with urllib.request.urlopen(forecast_url, timeout=12) as response:
            forecast = json.loads(response.read().decode("utf-8"))
    except WeatherServiceError:
        raise
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError, OSError) as exc:
        raise WeatherServiceError(f"Live weather service is unavailable: {type(exc).__name__}", status_code=502) from exc

    try:
        current = forecast["current"]
        daily = forecast.get("daily", {})
        temperature = float(current["temperature_2m"])
        humidity = float(current["relative_humidity_2m"])
        daily_rainfall = daily.get("precipitation_sum")
        rainfall = float(daily_rainfall[0] if daily_rainfall else current["precipitation"])
        weather_code = int(current["weather_code"])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise WeatherServiceError("Live weather service returned incomplete or invalid data", status_code=502) from exc

    conditions = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Drizzle",
        55: "Dense drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
        71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers",
        81: "Rain showers", 82: "Heavy rain showers", 95: "Thunderstorm",
        96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail",
    }
    if rainfall >= 5 or humidity >= 85:
        advisory = "Wet or humid conditions may increase leaf wetness and disease pressure. Scout crops and avoid unnecessary overhead irrigation."
    elif temperature >= 35:
        advisory = "Hot conditions may stress crops. Check root-zone moisture and irrigate according to crop stage and local guidance."
    else:
        advisory = "Use current weather together with crop stage and soil moisture when planning field work and irrigation."

    display_location = ", ".join(filter(None, (place.get("name"), place.get("admin1"), place.get("country"))))
    return {
        "location": display_location or cleaned,
        "temperature": temperature,
        "humidity": humidity,
        "rainfall": rainfall,
        "wind_speed": current.get("wind_speed_10m"),
        "condition": conditions.get(weather_code, "Current conditions"),
        "observed_at": current.get("time"),
        "advisory": advisory,
        "source": "open_meteo",
        "is_sample": False,
    }


def analyze_partial_soil(
    *,
    ph: float | None = None,
    nitrogen: float | None = None,
    phosphorus: float | None = None,
    potassium: float | None = None,
    moisture: float | None = None,
    soil_type: str | None = None,
    crop: str | None = None,
) -> dict:
    """Run existing rule-based soil logic on whatever parameters are actually measured."""
    measured = {
        name: value
        for name, value in (
            ("ph", ph),
            ("nitrogen", nitrogen),
            ("phosphorus", phosphorus),
            ("potassium", potassium),
            ("moisture", moisture),
        )
        if value is not None
    }
    missing = [name for name in ("ph", "nitrogen", "phosphorus", "potassium", "moisture") if name not in measured]
    if not measured:
        return {
            "status": "insufficient_data",
            "condition": "Insufficient soil data",
            "indicators": [],
            "measured_parameters": {},
            "missing_parameters": missing,
            "soil_type": soil_type,
            "crop": crop or "unspecified",
            "analysis_mode": "rule_based",
            "disclaimer": "No soil measurements were provided or found on file. Provide soil test values (pH, N, P, K, moisture) for assessment.",
        }

    # Reuse analyze_soil when all five core numeric parameters are available.
    if not missing:
        full_result = analyze_soil(
            float(ph), float(nitrogen), float(phosphorus), float(potassium), float(moisture), crop or "General crop"
        )
        return {
            "status": "completed",
            **full_result,
            "measured_parameters": measured,
            "missing_parameters": [],
            "soil_type": soil_type,
            "analysis_mode": "rule_based",
        }

    # Partial measurements: evaluate only the supplied values using the same thresholds, never inventing missing ones.
    issues = []
    if ph is not None:
        if ph < 5.5:
            issues.append("Soil is acidic; consider liming only after a soil test confirms need.")
        elif ph > 7.8:
            issues.append("Soil is alkaline; test micronutrients and improve availability with expert guidance.")
        else:
            issues.append("Soil pH is within the broad 5.5-7.8 range.")
    for label, value in (("Nitrogen", nitrogen), ("Phosphorus", phosphorus), ("Potassium", potassium)):
        if value is None:
            continue
        if value < 20:
            issues.append(f"{label} appears low; conduct an accredited soil test before fertilization.")
        elif value > 70:
            issues.append(f"{label} appears high; avoid additional application until confirmed.")
        else:
            issues.append(f"{label} level is in a moderate indicative range.")
    if moisture is not None:
        if moisture < 30:
            issues.append("Moisture is low; review irrigation timing and soil moisture conservation.")
        elif moisture > 80:
            issues.append("Moisture is very high; risk of waterlogging and root diseases.")
        else:
            issues.append("Moisture is within a generally workable indicative range.")

    needs_attention = any(
        token in item.lower()
        for item in issues
        for token in ("low", "high", "acidic", "alkaline")
    )
    return {
        "status": "partial",
        "condition": "Requires attention (partial data)" if needs_attention else "Generally balanced (partial data)",
        "indicators": issues,
        "measured_parameters": measured,
        "missing_parameters": missing,
        "soil_type": soil_type,
        "crop": crop or "General crop",
        "analysis_mode": "rule_based",
        "disclaimer": (
            "Partial indicative analysis only (missing: "
            + ", ".join(missing)
            + "). Confirm decisions with an accredited soil test and local agricultural expert."
        ),
    }


def recommend_crops_checked(features: dict[str, float | None], model_path: Path) -> dict:
    required_keys = ("nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall")
    missing = [key for key in required_keys if features.get(key) is None]
    if missing:
        return {
            "status": "insufficient_data",
            "recommendations": [],
            "missing_parameters": missing,
            "model_status": "not_run",
            "disclaimer": (
                "Crop recommendation requires soil and climate parameters: "
                + ", ".join(missing)
                + ". Provide these values or a location for live weather."
            ),
        }
    clean_features = {key: float(features[key]) for key in required_keys}
    result = recommend_crops(clean_features, model_path)
    return {
        "status": "completed",
        "missing_parameters": [],
        "input_features": clean_features,
        **result,
    }
