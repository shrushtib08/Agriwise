"""Disease Agent: reuses the MobileNetV2 pipeline and disease knowledge catalog."""

from __future__ import annotations

import logging
from pathlib import Path

from ..domain_services import (
    DomainDependencyError,
    DomainValidationError,
    run_disease_inference,
    validate_and_save_image,
)
from .schemas import DiseaseAgentResult

logger = logging.getLogger("agriwise.agents.disease")


def run_disease_agent(
    *,
    image_bytes: bytes | None,
    image_content_type: str | None,
    image_filename: str | None,
    user_id: int,
    base_dir: Path,
    upload_dir: Path,
    latest_scan: dict | None = None,
    allow_latest_scan_fallback: bool = False,
) -> tuple[DiseaseAgentResult, dict | None]:
    """Analyze an uploaded leaf image or report why screening could not run.

    Returns `(DiseaseAgentResult, persistence_payload)` where `persistence_payload`
    is non-None only when a new uploaded image produced a model prediction.
    """
    if image_bytes is not None:
        try:
            decoded, saved_path = validate_and_save_image(
                image_bytes,
                image_content_type,
                image_filename,
                user_id,
                upload_dir,
            )
        except DomainValidationError as exc:
            return (
                DiseaseAgentResult(
                    status="invalid_image",
                    source="uploaded_image",
                    message=str(exc),
                    limitations=["Uploaded image failed validation; no disease prediction was generated."],
                ),
                None,
            )

        try:
            prediction = run_disease_inference(decoded, saved_path, base_dir)
        except DomainDependencyError as exc:
            return (
                DiseaseAgentResult(
                    status="failed",
                    source="uploaded_image",
                    image_url=f"/api/uploads/{saved_path.name}",
                    message=str(exc),
                    limitations=["Disease ML runtime is unavailable; no prediction was generated."],
                ),
                None,
            )
        except Exception as exc:
            logger.exception("Disease inference failed unexpectedly")
            return (
                DiseaseAgentResult(
                    status="failed",
                    source="uploaded_image",
                    image_url=f"/api/uploads/{saved_path.name}",
                    message=f"Disease inference failed: {type(exc).__name__}.",
                    limitations=["Disease classification failed; no prediction was fabricated."],
                ),
                None,
            )

        if prediction["status"] == "model_not_ready":
            return (
                DiseaseAgentResult(
                    status="model_not_ready",
                    source="uploaded_image",
                    image_url=prediction.get("image_url"),
                    message=prediction["message"],
                    limitations=[
                        "Trained disease model artifacts are missing; no prediction was fabricated."
                    ],
                ),
                None,
            )

        limitations: list[str] = [
            "Image classification is a preliminary ML prediction, not a definitive laboratory diagnosis."
        ]
        if prediction.get("model_warning"):
            limitations.append(str(prediction["model_warning"]))
        if prediction.get("uncertain"):
            limitations.append(
                f"Model confidence ({prediction['confidence']:.1%}) is below the 60% threshold; treat result as uncertain."
            )

        result = DiseaseAgentResult(
            status="completed",
            source="uploaded_image",
            crop=prediction.get("crop"),
            disease=prediction.get("disease"),
            confidence=prediction.get("confidence"),
            uncertain=bool(prediction.get("uncertain")),
            model_mode=prediction.get("model_mode"),
            model_warning=prediction.get("model_warning"),
            knowledge=prediction.get("knowledge") or {},
            image_url=prediction.get("image_url"),
            message=(
                f"Predicted {prediction.get('disease')} "
                f"({prediction.get('crop') or 'crop unconfirmed'}) "
                f"with {prediction.get('confidence', 0.0):.1%} confidence."
            ),
            limitations=limitations,
        )
        persistence_payload = {
            "crop_name": prediction.get("crop"),
            "predicted_disease": prediction.get("disease"),
            "confidence": float(prediction.get("confidence") or 0.0),
            "image_path": str(saved_path),
            "uncertain": bool(prediction.get("uncertain")),
            "knowledge": prediction.get("knowledge") or {},
        }
        return result, persistence_payload

    if allow_latest_scan_fallback and latest_scan:
        limitations = [
            "Based on your previously saved crop scan rather than a new leaf image.",
            "Image classification is a preliminary ML prediction, not a definitive diagnosis.",
        ]
        if latest_scan.get("uncertain"):
            limitations.append("The saved scan had low confidence and was flagged as uncertain.")
        return (
            DiseaseAgentResult(
                status="completed",
                source="latest_scan_history",
                crop=latest_scan.get("crop"),
                disease=latest_scan.get("disease"),
                confidence=latest_scan.get("confidence"),
                uncertain=bool(latest_scan.get("uncertain")),
                knowledge=latest_scan.get("knowledge") or {},
                image_url=latest_scan.get("image_url"),
                prediction_id=latest_scan.get("id"),
                message=(
                    f"Using your most recent saved scan: {latest_scan.get('disease')} "
                    f"({float(latest_scan.get('confidence') or 0.0):.1%} confidence)."
                ),
                limitations=limitations,
            ),
            None,
        )

    return (
        DiseaseAgentResult(
            status="no_image",
            source="none",
            message="No crop leaf image was uploaded. Upload a clear JPEG, PNG, or WebP leaf photo for disease screening.",
            limitations=["Visual disease detection was skipped because no leaf image was provided."],
        ),
        None,
    )
