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

from fastapi import FastAPI, Depends, UploadFile, File, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import ValidationError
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
from .domain_services import (
    DomainDependencyError,
    DomainValidationError,
    WeatherServiceError,
    fetch_open_meteo_weather,
    resolve_disease_label,
    run_disease_inference,
    validate_and_save_image,
)
from .agents import (
    AgenticAssistantResponse,
    CropInputData,
    SoilInputData,
    run_agentic_workflow,
)
from .llm import get_llm_config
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
    llm_cfg = get_llm_config()
    return {
        "status": "ok",
        "disease_model_ready": model_path.exists() and (BASE_DIR / "models" / "class_names.json").exists(),
        "disease_model_mode": disease_metadata.get("training_mode"),
        "crop_model_ready": crop_model_path.exists(),
        "assistant_provider_ready": llm_cfg.is_configured,
        "assistant_provider": llm_cfg.provider_name if llm_cfg.is_configured else "local_knowledge_fallback",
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


@app.post("/api/disease/predict")
async def predict_disease(
    image: UploadFile = File(...),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    content = await image.read()
    try:
        decoded, path = validate_and_save_image(
            content,
            image.content_type,
            image.filename,
            user.id,
            UPLOAD_DIR,
        )
    except DomainValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        prediction = run_disease_inference(decoded, path, BASE_DIR)
    except DomainDependencyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if prediction["status"] == "model_not_ready":
        return {
            "status": "model_not_ready",
            "message": prediction["message"],
            "image_path": prediction["image_path"],
        }

    crop_name = prediction["crop"]
    predicted = prediction["disease"]
    confidence = prediction["confidence"]
    uncertain = prediction["uncertain"]
    knowledge = prediction["knowledge"]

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
        "model_mode": prediction["model_mode"],
        "model_warning": prediction["model_warning"],
        "knowledge": knowledge,
        "image_url": prediction["image_url"],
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
    tool_executor = {
        "search_agricultural_knowledge": lambda args: retrieve_agricultural_context(
            str(args.get("query") or payload.message), limit=3
        ),
        "get_latest_crop_scan": lambda _args: (
            {
                "crop": latest_prediction.crop_name,
                "disease": latest_prediction.predicted_disease,
                "confidence": latest_prediction.confidence,
                "uncertain": latest_prediction.uncertain,
            }
            if latest_prediction
            else {"message": "No previous crop scan found for this user."}
        ),
    }
    answer_result = generate_assistant_answer(
        payload.message, payload.language, context, history, tool_executor=tool_executor
    )
    db.add(ChatMessage(conversation_id=conversation.id, role="assistant", content=answer_result["answer"]))
    db.commit()
    db.refresh(conversation)
    return {
        "conversation_id": conversation.id,
        **answer_result,
        "retrieved_sources": list(dict.fromkeys(item["source"] for item in context)),
        "disclaimer": "General guidance only; verify locally for diagnosis or chemical use.",
    }


@app.post("/api/assistant/agentic", response_model=AgenticAssistantResponse)
async def assistant_agentic(
    message: str = Form(...),
    language: str = Form("en"),
    conversation_id: int | None = Form(None),
    location: str | None = Form(None),
    soil_data: str | None = Form(None),
    crop_data: str | None = Form(None),
    use_saved_context: bool = Form(True),
    image: UploadFile | None = File(None),
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    cleaned_message = message.strip()
    if not cleaned_message or len(cleaned_message) > 3000:
        raise HTTPException(status_code=422, detail="Message must be between 1 and 3000 characters.")

    parsed_soil: SoilInputData | None = None
    if soil_data and soil_data.strip():
        try:
            raw_soil = json.loads(soil_data)
            if not isinstance(raw_soil, dict):
                raise ValueError("soil_data must be a JSON object")
            parsed_soil = SoilInputData.model_validate(raw_soil)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid soil_data payload: {exc}") from exc

    parsed_crop: CropInputData | None = None
    if crop_data and crop_data.strip():
        try:
            raw_crop = json.loads(crop_data)
            if not isinstance(raw_crop, dict):
                raise ValueError("crop_data must be a JSON object")
            parsed_crop = CropInputData.model_validate(raw_crop)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid crop_data payload: {exc}") from exc

    conversation = db.get(ChatConversation, conversation_id) if conversation_id else None
    if conversation and conversation.user_id != user.id:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if not conversation:
        conversation = ChatConversation(user_id=user.id, title="Agentic Farming Assistant")
        db.add(conversation)
        db.flush()

    previous_messages = db.scalars(
        select(ChatMessage)
        .where(ChatMessage.conversation_id == conversation.id)
        .order_by(ChatMessage.created_at.desc())
        .limit(6)
    ).all()
    history = [{"role": item.role, "content": item.content} for item in reversed(previous_messages)]

    farmer_profile = db.scalar(select(FarmerProfile).where(FarmerProfile.user_id == user.id))
    effective_location = (
        (location or "").strip()
        or (parsed_soil.location if parsed_soil and parsed_soil.location else "")
        or (farmer_profile.location if (use_saved_context and farmer_profile and farmer_profile.location) else "")
    ) or None

    saved_soil_dict: dict | None = None
    latest_scan_dict: dict | None = None
    if use_saved_context:
        latest_soil = db.scalar(
            select(SoilAnalysis)
            .where(SoilAnalysis.user_id == user.id)
            .order_by(SoilAnalysis.created_at.desc())
            .limit(1)
        )
        if latest_soil:
            saved_soil_dict = {
                "ph": latest_soil.ph,
                "nitrogen": latest_soil.nitrogen,
                "phosphorus": latest_soil.phosphorus,
                "potassium": latest_soil.potassium,
                "moisture": latest_soil.moisture,
                "soil_type": latest_soil.soil_type,
                "crop": latest_soil.crop,
                "location": latest_soil.location,
            }
        latest_prediction = db.scalar(
            select(DiseasePrediction)
            .where(DiseasePrediction.user_id == user.id)
            .order_by(DiseasePrediction.created_at.desc())
            .limit(1)
        )
        if latest_prediction:
            latest_scan_dict = {
                "id": latest_prediction.id,
                "crop": latest_prediction.crop_name,
                "disease": latest_prediction.predicted_disease,
                "confidence": latest_prediction.confidence,
                "uncertain": latest_prediction.uncertain,
                "knowledge": json.loads(latest_prediction.recommendations) if latest_prediction.recommendations else {},
                "image_url": f"/api/uploads/{Path(latest_prediction.image_path).name}",
            }

    image_bytes: bytes | None = None
    image_content_type: str | None = None
    image_filename: str | None = None
    if image is not None:
        image_bytes = await image.read()
        image_content_type = image.content_type
        image_filename = image.filename

    db.add(ChatMessage(conversation_id=conversation.id, role="user", content=cleaned_message))
    db.flush()

    response, disease_persistence, weather_result = run_agentic_workflow(
        query=cleaned_message,
        language=language,
        conversation_id=conversation.id,
        user_id=user.id,
        base_dir=BASE_DIR,
        upload_dir=UPLOAD_DIR,
        history=history,
        image_bytes=image_bytes,
        image_content_type=image_content_type,
        image_filename=image_filename,
        soil_input=parsed_soil,
        crop_input=parsed_crop,
        location=effective_location,
        saved_soil=saved_soil_dict,
        latest_scan=latest_scan_dict,
        use_saved_context=use_saved_context,
    )

    if disease_persistence is not None:
        pred_row = DiseasePrediction(
            user_id=user.id,
            crop_name=disease_persistence["crop_name"],
            predicted_disease=disease_persistence["predicted_disease"],
            confidence=disease_persistence["confidence"],
            image_path=disease_persistence["image_path"],
            uncertain=disease_persistence["uncertain"],
            recommendations=json.dumps(disease_persistence["knowledge"]),
        )
        db.add(pred_row)
        db.flush()
        if response.disease_result is not None:
            response.disease_result.prediction_id = pred_row.id
        add_notification(
            db,
            user.id,
            "Agentic crop scan complete",
            f"{pred_row.predicted_disease} detected"
            if pred_row.predicted_disease != "Uncertain / unsupported"
            else "Crop scan needs review",
            "/history",
        )

    if weather_result and weather_result.status == "completed" and weather_result.temperature is not None:
        db.add(WeatherRecord(
            user_id=user.id,
            location=weather_result.location or (effective_location or "Unknown"),
            temperature=weather_result.temperature,
            humidity=float(weather_result.humidity or 0.0),
            rainfall=float(weather_result.rainfall or 0.0),
            advisory=weather_result.advisory or "",
            is_sample=False,
        ))

    db.add(ChatMessage(conversation_id=conversation.id, role="assistant", content=response.answer))
    db.commit()
    return response


@app.get("/api/assistant/history")
def assistant_history(user=Depends(get_current_user), db: Session = Depends(get_db)):
    conversations = db.scalars(select(ChatConversation).where(ChatConversation.user_id == user.id).order_by(ChatConversation.created_at.desc())).all()
    return [{"id": c.id, "title": c.title, "messages": [{"role": m.role, "content": m.content, "created_at": m.created_at.isoformat()} for m in sorted(c.messages, key=lambda x: x.created_at)]} for c in conversations]


@app.get("/api/weather/advisory")
def weather_advisory(location: str = Query(..., min_length=2), user=Depends(get_current_user), db: Session = Depends(get_db)):
    try:
        weather = fetch_open_meteo_weather(location)
    except WeatherServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    row = WeatherRecord(
        user_id=user.id,
        location=weather["location"],
        temperature=weather["temperature"],
        humidity=weather["humidity"],
        rainfall=weather["rainfall"],
        advisory=weather["advisory"],
        is_sample=False,
    )
    db.add(row)
    db.commit()
    return weather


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
