from pathlib import Path
from datetime import datetime, timedelta
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from jose import JWTError
import hashlib
import secrets
from contextlib import asynccontextmanager
import smtplib
from email.message import EmailMessage

from fastapi import FastAPI, Depends, UploadFile, File, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("agriwise")

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

from .database import SessionLocal, get_db
from .models import (
    User, FarmerProfile, Crop, Disease, DiseaseKnowledge, DiseasePrediction,
    SoilAnalysis, CropRecommendation, ChatConversation, ChatMessage, WeatherRecord, Report,
    Notification, PasswordResetToken,
)
from .schemas import (
    RegisterRequest, LoginRequest, SoilRequest, CropRequest, ChatRequest, WeatherRequest,
    ProfileUpdateRequest, PasswordChangeRequest, PasswordResetRequest, PasswordResetConfirmRequest,
    RefreshRequest,
)
from .auth import (
    hash_password, verify_password, create_access_token, create_refresh_token,
    decode_refresh_token, get_current_user, require_admin,
)
from .services import (
    DISEASE_KNOWLEDGE, analyze_soil, generate_assistant_answer,
    recommend_crops, retrieve_agricultural_context,
)
from .pdf_reports import create_disease_report, create_soil_report

UPLOAD_DIR = BASE_DIR / "uploads"
REPORT_DIR = BASE_DIR / "reports"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

LOGIN_ATTEMPTS: dict[str, list[datetime]] = {}


def get_app_environment() -> str:
    environment = os.getenv("AGRIWISE_ENV", "production").strip().lower()
    if environment not in {"development", "production"}:
        raise RuntimeError("AGRIWISE_ENV must be either 'development' or 'production'")
    return environment


def send_password_reset_email(recipient: str, token: str) -> bool:
    smtp_host = os.getenv("AGRIWISE_SMTP_HOST", "").strip()
    smtp_port = int(os.getenv("AGRIWISE_SMTP_PORT", "587").strip() or "587")
    smtp_user = os.getenv("AGRIWISE_SMTP_USER", "").strip()
    smtp_password = os.getenv("AGRIWISE_SMTP_PASSWORD", "").strip()
    smtp_sender = os.getenv("AGRIWISE_SMTP_FROM", smtp_user).strip()
    reset_url = os.getenv("AGRIWISE_PASSWORD_RESET_URL", "http://localhost:5173/forgot-password").rstrip("/")
    if not (smtp_host and smtp_sender):
        return False

    message = EmailMessage()
    message["Subject"] = "AgriWise password reset"
    message["From"] = smtp_sender
    message["To"] = recipient
    message.set_content(
        "A password reset was requested for your AgriWise account.\n\n"
        f"Open {reset_url} and enter this reset token:\n{token}\n\n"
        "This token expires in 30 minutes. If you did not request it, ignore this email."
    )
    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as smtp:
            smtp.ehlo()
            smtp.starttls()
            if smtp_user:
                smtp.login(smtp_user, smtp_password)
            smtp.send_message(message)
        return True
    except (smtplib.SMTPException, TimeoutError, OSError):
        return False

def seed_disease_knowledge(db: Session) -> None:
    existing = {
        (crop_name.casefold(), disease_name.casefold())
        for crop_name, disease_name in db.execute(
            select(DiseaseKnowledge.crop_name, DiseaseKnowledge.disease_name)
        )
    }
    for data in DISEASE_KNOWLEDGE.values():
        key = (data["crop"].casefold(), data["name"].casefold())
        if key in existing:
            continue
        db.add(DiseaseKnowledge(
            disease_name=data["name"], crop_name=data["crop"],
            symptoms=data["symptoms"], causes=data["causes"],
            prevention=data["prevention"], management=data["management"],
            sources=data["sources"],
        ))
        existing.add(key)


def initialize_database():
    environment = get_app_environment()
    secret = os.getenv("AGRIWISE_JWT_SECRET", "").strip()
    weak_secrets = ("", "replace-with-a-long-random-secret", "local-academic-demo-change-me")
    if environment == "production" and (secret in weak_secrets or len(secret) < 32):
        raise RuntimeError("AGRIWISE_JWT_SECRET must be at least 32 characters in production")
    if secret in weak_secrets or len(secret) < 32:
        print("WARNING: AGRIWISE_JWT_SECRET is missing or using a weak default.")
    db = SessionLocal()
    try:
        if not db.scalar(select(Crop).limit(1)):
            for name in ("Tomato", "Potato", "Pepper", "Rice"):
                db.add(Crop(name=name, supported=True))
        seed_disease_knowledge(db)
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_database()
    yield


app = FastAPI(title="AGRIWISE AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv(
            "AGRIWISE_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(self), geolocation=(self)"
    if get_app_environment() == "production":
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.middleware("http")
async def request_logging(request: Request, call_next):
    start = time.monotonic()
    response = await call_next(request)
    duration_ms = (time.monotonic() - start) * 1000
    logger.info(
        "%s %s %s %.1fms",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response

@app.get("/api/health")
def health():
    model_path = BASE_DIR / "models" / "crop_disease_mobilenet.h5"
    crop_model_path = BASE_DIR / "models" / "crop_recommendation.joblib"
    disease_metadata_path = BASE_DIR / "models" / "disease_model_metadata.json"
    disease_metadata = (
        json.loads(disease_metadata_path.read_text(encoding="utf-8"))
        if disease_metadata_path.exists() else {}
    )
    assistant_ready = all(os.getenv(key) for key in (
        "AGRIWISE_LLM_API_KEY", "AGRIWISE_LLM_BASE_URL", "AGRIWISE_LLM_MODEL",
    ))
    return {
        "status": "ok",
        "disease_model_ready": model_path.exists() and (BASE_DIR / "models" / "class_names.json").exists(),
        "disease_model_mode": disease_metadata.get("training_mode"),
        "crop_model_ready": crop_model_path.exists(),
        "assistant_provider_ready": assistant_ready,
        "weather_provider": "Open-Meteo",
    }


@app.get("/api/health/ready")
def readiness(db: Session = Depends(get_db)):
    try:
        db.scalar(select(User).limit(1))
        return {"status": "ready"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable") from exc


@app.get("/api/notifications")
def notifications(user=Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(
        select(Notification)
        .where(Notification.user_id == user.id)
        .order_by(Notification.created_at.desc())
        .limit(30)
    ).all()
    return {
        "unread_count": sum(not item.is_read for item in rows),
        "notifications": [{
            "id": item.id,
            "title": item.title,
            "message": item.message,
            "link": item.link,
            "is_read": item.is_read,
            "created_at": item.created_at.isoformat(),
        } for item in rows],
    }


@app.post("/api/notifications/{notification_id}/read")
def read_notification(notification_id: int, user=Depends(get_current_user), db: Session = Depends(get_db)):
    item = db.get(Notification, notification_id)
    if not item or item.user_id != user.id:
        raise HTTPException(status_code=404, detail="Notification not found")
    item.is_read = True
    db.commit()
    return {"status": "read"}


@app.post("/api/notifications/read-all")
def read_all_notifications(user=Depends(get_current_user), db: Session = Depends(get_db)):
    db.query(Notification).filter(
        Notification.user_id == user.id,
        Notification.is_read == False,
    ).update({"is_read": True})
    db.commit()
    return {"status": "All notifications marked as read"}


@app.post("/api/auth/register")
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    if db.scalar(select(User).where(User.email == str(payload.email))):
        raise HTTPException(status_code=409, detail="Email is already registered")
    role = "farmer"
    user = User(
        name=payload.name, email=str(payload.email),
        phone=payload.phone,
        password_hash=hash_password(payload.password),
        role=role, preferred_language=payload.preferred_language,
    )
    db.add(user)
    db.flush()
    db.add(FarmerProfile(user_id=user.id))
    db.commit()
    db.refresh(user)
    return {
        "access_token": create_access_token(user),
        "refresh_token": create_refresh_token(user),
        "token_type": "bearer",
        "user": {"id": user.id, "name": user.name, "email": user.email, "role": user.role},
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    key = f"{request.client.host if request.client else 'unknown'}:{str(payload.email).lower()}"
    now = datetime.utcnow()
    attempts = [attempt for attempt in LOGIN_ATTEMPTS.get(key, []) if now - attempt < timedelta(minutes=15)]
    if len(attempts) >= 5:
        raise HTTPException(status_code=429, detail="Too many login attempts. Try again in 15 minutes.")
    user = db.scalar(select(User).where(User.email == str(payload.email)))
    if not user or not verify_password(payload.password, user.password_hash):
        attempts.append(now)
        LOGIN_ATTEMPTS[key] = attempts
        raise HTTPException(status_code=401, detail="Invalid email or password")
    LOGIN_ATTEMPTS.pop(key, None)
    return {
        "access_token": create_access_token(user),
        "refresh_token": create_refresh_token(user),
        "token_type": "bearer",
        "user": {"id": user.id, "name": user.name, "email": user.email, "role": user.role},
    }


@app.post("/api/auth/refresh")
def refresh(payload: RefreshRequest, db: Session = Depends(get_db)):
    try:
        token_payload = decode_refresh_token(payload.refresh_token)
        user_id = int(token_payload["sub"])
        token_version = int(token_payload.get("tv", -1))
    except (JWTError, KeyError, ValueError):
        raise HTTPException(status_code=401, detail="Invalid or expired refresh token")
    user = db.get(User, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=401, detail="Inactive or missing user")
    if token_version != user.token_version:
        raise HTTPException(status_code=401, detail="Refresh token has been revoked")
    return {
        "access_token": create_access_token(user),
        "refresh_token": create_refresh_token(user),
        "token_type": "bearer",
    }


@app.post("/api/auth/logout")
def logout(user=Depends(get_current_user), db: Session = Depends(get_db)):
    user.token_version += 1
    db.commit()
    return {"status": "Logged out"}


@app.post("/api/auth/password-reset/request")
def request_password_reset(payload: PasswordResetRequest, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == str(payload.email)))
    if user:
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        db.query(PasswordResetToken).filter(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.used == False,
        ).update({"used": True})
        db.add(PasswordResetToken(
            user_id=user.id,
            token_hash=token_hash,
            expires_at=datetime.utcnow() + timedelta(minutes=30),
        ))
        db.commit()
        sent = send_password_reset_email(user.email, token)
        response = {"status": "If the account exists, reset instructions have been prepared"}
        if get_app_environment() == "development" and not sent:
            response["reset_token"] = token
        return response
    return {"status": "If the account exists, reset instructions have been prepared"}


@app.post("/api/auth/password-reset/confirm")
def confirm_password_reset(payload: PasswordResetConfirmRequest, db: Session = Depends(get_db)):
    token_hash = hashlib.sha256(payload.token.encode()).hexdigest()
    reset = db.scalar(select(PasswordResetToken).where(
        PasswordResetToken.token_hash == token_hash,
        PasswordResetToken.used == False,
    ))
    if not reset or reset.expires_at < datetime.utcnow():
        raise HTTPException(status_code=400, detail="Reset token is invalid or expired")
    user = db.get(User, reset.user_id)
    if not user:
        raise HTTPException(status_code=400, detail="Reset token is invalid")
    user.password_hash = hash_password(payload.new_password)
    user.token_version += 1
    reset.used = True
    db.query(PasswordResetToken).filter(
        PasswordResetToken.user_id == user.id,
        PasswordResetToken.used == False,
    ).update({"used": True})
    db.commit()
    return {"status": "Password reset successfully"}


@app.get("/api/auth/profile")
def profile(user=Depends(get_current_user), db: Session = Depends(get_db)):
    profile = db.scalar(select(FarmerProfile).where(FarmerProfile.user_id == user.id))
    return {"id": user.id, "name": user.name, "email": user.email, "phone": user.phone, "role": user.role, "preferred_language": user.preferred_language,
            "profile": {"location": profile.location if profile else None, "farm_size": profile.farm_size if profile else None, "primary_crop": profile.primary_crop if profile else None}}


@app.patch("/api/auth/profile")
def update_profile(payload: ProfileUpdateRequest, user=Depends(get_current_user), db: Session = Depends(get_db)):
    if payload.name is not None:
        user.name = payload.name.strip()
    if payload.phone is not None:
        user.phone = payload.phone.strip() or None
    if payload.preferred_language is not None:
        user.preferred_language = payload.preferred_language

    farmer_profile = db.scalar(select(FarmerProfile).where(FarmerProfile.user_id == user.id))
    if not farmer_profile:
        farmer_profile = FarmerProfile(user_id=user.id)
        db.add(farmer_profile)
    if payload.location is not None:
        farmer_profile.location = payload.location.strip() or None
    if payload.farm_size is not None:
        farmer_profile.farm_size = payload.farm_size
    if payload.primary_crop is not None:
        farmer_profile.primary_crop = payload.primary_crop.strip() or None

    db.commit()
    db.refresh(user)
    db.refresh(farmer_profile)
    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "phone": user.phone,
        "role": user.role,
        "preferred_language": user.preferred_language,
        "profile": {
            "location": farmer_profile.location,
            "farm_size": farmer_profile.farm_size,
            "primary_crop": farmer_profile.primary_crop,
        },
    }


@app.post("/api/auth/change-password")
def change_password(payload: PasswordChangeRequest, user=Depends(get_current_user), db: Session = Depends(get_db)):
    if not verify_password(payload.current_password, user.password_hash):
        raise HTTPException(status_code=400, detail="Current password is incorrect")
    if verify_password(payload.new_password, user.password_hash):
        raise HTTPException(status_code=400, detail="New password must be different from the current password")
    user.password_hash = hash_password(payload.new_password)
    user.token_version += 1
    db.commit()
    return {"status": "Password changed successfully"}


def add_notification(db: Session, user_id: int, title: str, message: str, link: str):
    db.add(Notification(user_id=user_id, title=title, message=message, link=link))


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


@app.post("/api/disease/predict")
async def predict_disease(
    image: UploadFile = File(...),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if image.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(status_code=400, detail="Upload a JPEG, PNG or WebP image")
    content = await image.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image must be smaller than 10 MB")
    import cv2
    import numpy as np
    arr = np.frombuffer(content, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Invalid image file")
    decoded = cv2.resize(decoded, (224, 224))
    # Strip any directory component from the client-supplied filename to prevent
    # the saved path from escaping UPLOAD_DIR.
    safe_name = Path(image.filename or "leaf.jpg").name or "leaf.jpg"
    filename = f"{user.id}_{int(datetime.utcnow().timestamp())}_{safe_name}"
    path = UPLOAD_DIR / filename
    path.write_bytes(content)

    model_path = BASE_DIR / "models" / "crop_disease_mobilenet.h5"
    classes_path = BASE_DIR / "models" / "class_names.json"
    if not model_path.exists() or not classes_path.exists():
        return {
            "status": "model_not_ready",
            "message": "A trained crop disease model is not available. Train the model using ml/training/train_disease_model.py before inference.",
            "image_path": str(path),
        }

    try:
        import tensorflow as tf
    except ImportError:
        raise HTTPException(status_code=503, detail="TensorFlow is unavailable. Install backend requirements before inference.")
    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(classes_path.read_text(encoding="utf-8"))
    disease_metadata_path = BASE_DIR / "models" / "disease_model_metadata.json"
    disease_metadata = (
        json.loads(disease_metadata_path.read_text(encoding="utf-8"))
        if disease_metadata_path.exists() else {}
    )
    preprocessing = disease_metadata.get("preprocessing", "rescale_0_1")
    rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB).astype(np.float32)
    if preprocessing == "mobilenet_v2":
        rgb = tf.keras.applications.mobilenet_v2.preprocess_input(rgb)
    elif preprocessing == "rescale_0_1":
        rgb /= 255.0
    else:
        raise HTTPException(status_code=500, detail="Disease model has an unsupported preprocessing configuration")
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
    record = DiseasePrediction(
        user_id=user.id, crop_name=crop_name, predicted_disease=predicted,
        confidence=confidence, image_path=str(path), uncertain=uncertain,
        recommendations=json.dumps(knowledge),
    )
    db.add(record)
    add_notification(
        db, user.id,
        "Crop scan complete",
        f"{predicted} detected" if predicted != "Uncertain / unsupported" else "Crop scan needs review",
        "/history",
    )
    db.commit()
    db.refresh(record)
    return {
        "id": record.id, "status": "completed", "crop": crop_name,
        "disease": predicted, "confidence": confidence, "uncertain": uncertain,
        "model_mode": disease_metadata.get("training_mode", "legacy_or_unrecorded"),
        "model_warning": disease_metadata.get("warning"),
        "knowledge": knowledge,
        "image_url": f"/api/uploads/{path.name}",
    }


@app.get("/api/disease/history")
def disease_history(user=Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(DiseasePrediction).where(DiseasePrediction.user_id == user.id).order_by(DiseasePrediction.created_at.desc())).all()
    return [{"id": r.id, "crop": r.crop_name, "disease": r.predicted_disease, "confidence": r.confidence, "uncertain": r.uncertain, "created_at": r.created_at.isoformat(), "image_url": f"/api/uploads/{Path(r.image_path).name}"} for r in rows]


@app.get("/api/disease/{prediction_id}")
def disease_detail(prediction_id: int, user=Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(DiseasePrediction, prediction_id)
    if not row or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="Prediction not found")
    knowledge = json.loads(row.recommendations) if row.recommendations else {}
    return {"id": row.id, "crop": row.crop_name, "disease": row.predicted_disease, "confidence": row.confidence, "uncertain": row.uncertain, "created_at": row.created_at.isoformat(), "image_url": f"/api/uploads/{Path(row.image_path).name}", "knowledge": knowledge}


@app.delete("/api/disease/{prediction_id}")
def delete_prediction(prediction_id: int, user=Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(DiseasePrediction, prediction_id)
    if not row or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="Prediction not found")
    db.delete(row)
    db.commit()
    return {"status": "deleted"}


@app.get("/api/uploads/{filename}")
def uploaded_file(filename: str):
    # Resolve the absolute path and confirm it is inside UPLOAD_DIR to prevent
    # path-traversal attacks (e.g. ../../etc/passwd).
    try:
        path = (UPLOAD_DIR / filename).resolve()
        path.relative_to(UPLOAD_DIR.resolve())
    except (ValueError, OSError):
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@app.post("/api/soil/analyze")
def soil_analyze(payload: SoilRequest, user=Depends(get_current_user), db: Session = Depends(get_db)):
    result = analyze_soil(payload.ph, payload.nitrogen, payload.phosphorus, payload.potassium, payload.moisture, payload.crop)
    row = SoilAnalysis(user_id=user.id, ph=payload.ph, nitrogen=payload.nitrogen, phosphorus=payload.phosphorus,
                       potassium=payload.potassium, soil_type=payload.soil_type, moisture=payload.moisture,
                       location=payload.location, crop=payload.crop, result=json.dumps(result))
    db.add(row)
    add_notification(db, user.id, "Soil analysis complete", f"Soil assessment saved for {payload.crop}", "/soil")
    db.commit()
    db.refresh(row)
    return {"id": row.id, **result, "created_at": row.created_at.isoformat()}


@app.get("/api/soil/history")
def soil_history(user=Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(SoilAnalysis).where(SoilAnalysis.user_id == user.id).order_by(SoilAnalysis.created_at.desc())).all()
    return [{"id": r.id, "crop": r.crop, "ph": r.ph, "nitrogen": r.nitrogen, "phosphorus": r.phosphorus, "potassium": r.potassium, "result": json.loads(r.result), "created_at": r.created_at.isoformat()} for r in rows]


@app.post("/api/crop/recommend")
def crop_recommend(payload: CropRequest, user=Depends(get_current_user), db: Session = Depends(get_db)):
    features = payload.model_dump()
    result = recommend_crops(features, BASE_DIR / "models" / "crop_recommendation.joblib")
    row = CropRecommendation(user_id=user.id, **features, recommendations=json.dumps(result))
    db.add(row)
    add_notification(db, user.id, "Crop recommendations ready", "Your crop recommendation report is available", "/crops")
    db.commit()
    db.refresh(row)
    return {"id": row.id, **result, "created_at": row.created_at.isoformat()}


@app.get("/api/crop/history")
def crop_history(user=Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(CropRecommendation).where(CropRecommendation.user_id == user.id).order_by(CropRecommendation.created_at.desc())).all()
    return [{"id": r.id, "recommendations": json.loads(r.recommendations), "created_at": r.created_at.isoformat()} for r in rows]


@app.post("/api/assistant/chat")
def assistant_chat(payload: ChatRequest, user=Depends(get_current_user), db: Session = Depends(get_db)):
    conversation = db.get(ChatConversation, payload.conversation_id) if payload.conversation_id else None
    if conversation and conversation.user_id != user.id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if not conversation:
        conversation = ChatConversation(user_id=user.id)
        db.add(conversation)
        db.flush()
    previous_messages = db.scalars(
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation.id)
        .order_by(ChatMessage.created_at.desc())
        .limit(6)
    ).all()
    history = [{"role": item.role, "content": item.content} for item in reversed(previous_messages)]
    db.add(ChatMessage(conversation_id=conversation.id, role="user", content=payload.message))
    db.flush()
    context = retrieve_agricultural_context(payload.message)
    latest_prediction = db.scalar(
        select(DiseasePrediction)
        .where(DiseasePrediction.user_id == user.id)
        .order_by(DiseasePrediction.created_at.desc())
        .limit(1)
    )
    if latest_prediction:
        context.insert(0, {
            "text": (
                f"User's latest image model result: crop={latest_prediction.crop_name or 'unknown'}, "
                f"prediction={latest_prediction.predicted_disease}, "
                f"confidence={latest_prediction.confidence:.1%}, uncertain={latest_prediction.uncertain}."
            ),
            "source": "User-authorized latest crop scan",
        })
        context = context[:3]
    answer_result = generate_assistant_answer(payload.message, payload.language, context, history)
    db.add(ChatMessage(conversation_id=conversation.id, role="assistant", content=answer_result["answer"]))
    db.commit()
    db.refresh(conversation)
    return {
        "conversation_id": conversation.id,
        **answer_result,
        "retrieved_sources": list(dict.fromkeys(item["source"] for item in context)),
        "disclaimer": "General guidance only; verify locally for diagnosis or chemical use.",
    }


@app.get("/api/assistant/history")
def assistant_history(user=Depends(get_current_user), db: Session = Depends(get_db)):
    conversations = db.scalars(select(ChatConversation).where(ChatConversation.user_id == user.id).order_by(ChatConversation.created_at.desc())).all()
    return [{"id": c.id, "title": c.title, "messages": [{"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()} for m in sorted(c.messages, key=lambda x: x.created_at)]} for c in conversations]


@app.get("/api/weather/advisory")
def weather_advisory(location: str = Query(..., min_length=2), user=Depends(get_current_user), db: Session = Depends(get_db)):
    geocoding_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode({
        "name": location, "count": 1, "language": "en", "format": "json",
    })
    try:
        with urllib.request.urlopen(geocoding_url, timeout=12) as response:
            places = json.loads(response.read().decode("utf-8")).get("results", [])
        if not places:
            raise HTTPException(status_code=404, detail=f"Could not find a location matching '{location}'")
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
    except HTTPException:
        raise
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail=f"Live weather service is unavailable: {type(exc).__name__}")

    try:
        current = forecast["current"]
        daily = forecast.get("daily", {})
        temperature = float(current["temperature_2m"])
        humidity = float(current["relative_humidity_2m"])
        daily_rainfall = daily.get("precipitation_sum")
        rainfall = float(daily_rainfall[0] if daily_rainfall else current["precipitation"])
        weather_code = int(current["weather_code"])
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        raise HTTPException(status_code=502, detail="Live weather service returned incomplete or invalid data") from exc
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
    row = WeatherRecord(
        user_id=user.id, location=display_location or location,
        temperature=temperature, humidity=humidity, rainfall=rainfall,
        advisory=advisory, is_sample=False,
    )
    db.add(row)
    db.commit()
    return {
        "location": display_location or location, "temperature": temperature,
        "humidity": humidity, "rainfall": rainfall,
        "wind_speed": current.get("wind_speed_10m"),
        "condition": conditions.get(weather_code, "Current conditions"),
        "observed_at": current.get("time"),
        "advisory": advisory, "source": "open_meteo", "is_sample": False,
    }


@app.get("/api/reports/disease/{prediction_id}")
def disease_report(prediction_id: int, user=Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(DiseasePrediction, prediction_id)
    if not row or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="Prediction not found")
    path = create_disease_report(REPORT_DIR, row, json.loads(row.recommendations) if row.recommendations else {})
    return FileResponse(path, filename=path.name, media_type="application/pdf")


@app.get("/api/reports/soil/{analysis_id}")
def soil_report(analysis_id: int, user=Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(SoilAnalysis, analysis_id)
    if not row or row.user_id != user.id:
        raise HTTPException(status_code=404, detail="Analysis not found")
    path = create_soil_report(REPORT_DIR, row, json.loads(row.result))
    return FileResponse(path, filename=path.name, media_type="application/pdf")


@app.get("/api/admin/dashboard")
def admin_dashboard(admin=Depends(require_admin), db: Session = Depends(get_db)):
    users = db.query(User).count()
    predictions = db.query(DiseasePrediction).count()
    soil = db.query(SoilAnalysis).count()
    crop = db.query(CropRecommendation).count()
    return {"users": users, "predictions": predictions, "soil_analyses": soil, "crop_recommendations": crop}


@app.get("/api/admin/users")
def admin_users(admin=Depends(require_admin), db: Session = Depends(get_db)):
    return [{"id": u.id, "name": u.name, "email": u.email, "role": u.role, "active": u.is_active, "created_at": u.created_at.isoformat()} for u in db.scalars(select(User).order_by(User.created_at.desc())).all()]


@app.get("/api/admin/predictions")
def admin_predictions(admin=Depends(require_admin), db: Session = Depends(get_db)):
    return [{"id": r.id, "user_id": r.user_id, "crop": r.crop_name, "disease": r.predicted_disease, "confidence": r.confidence, "created_at": r.created_at.isoformat()} for r in db.scalars(select(DiseasePrediction).order_by(DiseasePrediction.created_at.desc())).all()]
