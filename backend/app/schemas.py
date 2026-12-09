from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    phone: str | None = Field(default=None, max_length=20)
    password: str = Field(min_length=8, max_length=128)
    role: str = "farmer"
    preferred_language: str = "en"


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class SoilRequest(BaseModel):
    ph: float = Field(ge=0, le=14)
    nitrogen: float = Field(ge=0)
    phosphorus: float = Field(ge=0)
    potassium: float = Field(ge=0)
    soil_type: str
    moisture: float = Field(ge=0, le=100)
    location: str = ""
    crop: str


class CropRequest(BaseModel):
    nitrogen: float = Field(ge=0)
    phosphorus: float = Field(ge=0)
    potassium: float = Field(ge=0)
    temperature: float
    humidity: float = Field(ge=0, le=100)
    ph: float = Field(ge=0, le=14)
    rainfall: float = Field(ge=0)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=3000)
    language: str = "en"
    conversation_id: int | None = None


class WeatherRequest(BaseModel):
    location: str = Field(min_length=2)


class ProfileUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    phone: str | None = Field(default=None, max_length=20)
    preferred_language: str | None = Field(default=None, min_length=2, max_length=20)
    location: str | None = Field(default=None, max_length=255)
    farm_size: float | None = Field(default=None, ge=0)
    primary_crop: str | None = Field(default=None, max_length=80)


class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=20)


class PasswordResetRequest(BaseModel):
    email: EmailStr


class PasswordResetConfirmRequest(BaseModel):
    token: str = Field(min_length=20)
    new_password: str = Field(min_length=8, max_length=128)
