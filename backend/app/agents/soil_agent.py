"""Soil Agent: reuses existing rule-based soil assessment while tracking real vs. missing inputs."""

from __future__ import annotations

from ..domain_services import analyze_partial_soil
from .schemas import SoilAgentResult, SoilInputData


def run_soil_agent(
    *,
    soil_input: SoilInputData | None = None,
    saved_soil: dict | None = None,
    use_saved_soil: bool = True,
    fallback_crop: str | None = None,
) -> SoilAgentResult:
    """Assess soil health from user-submitted measurements and/or saved soil history.

    Clearly distinguishes user-submitted measurements, saved records, and missing values.
    """
    user_vals = soil_input.model_dump(exclude_none=True) if soil_input else {}
    saved_vals = saved_soil if (use_saved_soil and saved_soil) else {}

    numeric_fields = ("ph", "nitrogen", "phosphorus", "potassium", "moisture")
    merged_numeric: dict[str, float] = {}
    used_user = False
    used_saved = False

    for field in numeric_fields:
        if field in user_vals:
            merged_numeric[field] = float(user_vals[field])
            used_user = True
        elif field in saved_vals and saved_vals[field] is not None:
            merged_numeric[field] = float(saved_vals[field])
            used_saved = True

    soil_type = user_vals.get("soil_type") or saved_vals.get("soil_type")
    crop = user_vals.get("crop") or saved_vals.get("crop") or fallback_crop

    if used_user and used_saved:
        data_source = "mixed"
    elif used_user:
        data_source = "user_submitted"
    elif used_saved:
        data_source = "saved_soil_history"
    else:
        data_source = "none"

    assessment = analyze_partial_soil(
        ph=merged_numeric.get("ph"),
        nitrogen=merged_numeric.get("nitrogen"),
        phosphorus=merged_numeric.get("phosphorus"),
        potassium=merged_numeric.get("potassium"),
        moisture=merged_numeric.get("moisture"),
        soil_type=soil_type,
        crop=crop,
    )

    return SoilAgentResult(
        status=assessment["status"],
        data_source=data_source,
        condition=assessment["condition"],
        indicators=assessment["indicators"],
        measured_parameters=assessment["measured_parameters"],
        missing_parameters=assessment["missing_parameters"],
        soil_type=assessment.get("soil_type"),
        crop=assessment.get("crop"),
        analysis_mode=assessment.get("analysis_mode", "rule_based"),
        disclaimer=assessment["disclaimer"],
    )
