import hashlib
import hmac
import os
from datetime import datetime, timedelta
from jose import jwt, JWTError
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session
from .database import get_db
from .models import User

WEAK_SECRET_VALUES = (
    "",
    "local-academic-demo-change-me",
    "replace-with-a-long-random-secret",
)
SECRET_KEY = os.getenv("AGRIWISE_JWT_SECRET", "").strip()
APP_ENV = os.getenv("AGRIWISE_ENV", "production").strip().lower()
if APP_ENV not in {"development", "production"}:
    raise RuntimeError("AGRIWISE_ENV must be either 'development' or 'production'")
if APP_ENV == "production" and (
    SECRET_KEY in WEAK_SECRET_VALUES or len(SECRET_KEY) < 32
):
    raise RuntimeError("AGRIWISE_JWT_SECRET must be at least 32 characters in production")
if SECRET_KEY in WEAK_SECRET_VALUES:
    SECRET_KEY = "local-academic-demo-change-me"
ALGORITHM = "HS256"
security = HTTPBearer()


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000)
    return f"pbkdf2_sha256${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, salt_hex, digest_hex = encoded.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt_hex), 200_000).hex()
        return hmac.compare_digest(candidate, digest_hex)
    except (ValueError, TypeError):
        return False


def create_access_token(user: User) -> str:
    expire = datetime.utcnow() + timedelta(minutes=30)
    return jwt.encode({
        "sub": str(user.id),
        "role": user.role,
        "type": "access",
        "tv": user.token_version,
        "exp": expire,
    }, SECRET_KEY, algorithm=ALGORITHM)


def create_refresh_token(user: User) -> str:
    expire = datetime.utcnow() + timedelta(days=7)
    return jwt.encode({
        "sub": str(user.id),
        "role": user.role,
        "type": "refresh",
        "tv": user.token_version,
        "exp": expire,
    }, SECRET_KEY, algorithm=ALGORITHM)


def decode_refresh_token(token: str) -> dict:
    payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
    if payload.get("type") != "refresh":
        raise JWTError("Not a refresh token")
    return payload


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = int(payload["sub"])
        if payload.get("type") != "access":
            raise JWTError("Not an access token")
        token_version = int(payload.get("tv", -1))
    except (JWTError, KeyError, ValueError):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")
    user = db.get(User, user_id)
    if not user or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Inactive or missing user")
    if token_version != user.token_version:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has been revoked")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator access required")
    return user
