"""Crop Agent: reuses the Random Forest crop recommendation pipeline."""

from __future__ import annotations

from pathlib import Path

from ..domain_services import recommend_crops_checked
from .schemas import CropAgentResult, CropInputData, SoilInputData, WeatherContextResult


def run_crop_agent(
    *,
    model_path: Path,
    crop_input: CropInputData | None = None,
    soil_input: SoilInputData | None = None,
    saved_soil: dict | None = None,
    weather: WeatherContextResult | None = None,
    use_saved_soil: bool = True,
) -> CropAgentResult:
    """Recommend crops from verified soil and environmental parameters.

    Never fabricates missing parameters; uses live Open-Meteo weather values only
    when weather retrieval succeeded and explicit crop climate values were omitted.
    """
    explicit = crop_input.model_dump(exclude_none=True) if crop_input else {}
    soil_dict = soil_input.model_dump(exclude_none=True) if soil_input else {}
    saved_dict = saved_soil if (use_saved_soil and saved_soil) else {}

    features: dict[str, float | None] = {}
    sources: dict[str, str] = {}

    for key in ("nitrogen", "phosphorus", "potassium", "ph"):
        if key in explicit:
            features[key] = float(explicit[key])
            sources[key] = "crop_input"
        elif key in soil_dict:
            features[key] = float(soil_dict[key])
            sources[key] = "soil_input"
        elif key in saved_dict and saved_dict[key] is not None:
            features[key] = float(saved_dict[key])
            sources[key] = "saved_soil_history"
        else:
            features[key] = None

    for key in ("temperature", "humidity", "rainfall"):
        if key in explicit:
            features[key] = float(explicit[key])
            sources[key] = "crop_input"
        elif weather and weather.status == "completed" and getattr(weather, key) is not None:
            features[key] = float(getattr(weather, key))
            sources[key] = "open_meteo_weather"
        else:
            features[key] = None

    checked = recommend_crops_checked(features, model_path)
    return CropAgentResult(
        status=checked["status"],
        model_status=checked["model_status"],
        parameter_sources=sources,
        missing_parameters=checked["missing_parameters"],
        recommendations=checked["recommendations"],
        disclaimer=checked["disclaimer"],
    )
