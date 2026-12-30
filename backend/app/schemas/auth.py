"""
Authentication & researcher identity schemas (M3 Security Hardening).
Location: backend/app/schemas/auth.py
"""

import re
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class RegisterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def _validate_username(cls, v: str) -> str:
        clean = v.strip()
        if not USERNAME_RE.match(clean):
            raise ValueError("Username must be 3-32 characters of letters, digits, '_', '.', or '-'.")
        return clean

    @field_validator("email")
    @classmethod
    def _validate_email(cls, v: str) -> str:
        clean = v.strip().lower()
        if not EMAIL_RE.match(clean):
            raise ValueError("Please provide a valid email address.")
        return clean


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identifier: str = Field(..., min_length=3, max_length=120, description="Username or email")
    password: str = Field(..., min_length=1, max_length=128)


class UserProfileSchema(BaseModel):
    user_id: str
    username: str
    email: str
    role: str = "researcher"
    created_at: str


class AuthTokenResponse(BaseModel):
    status: str = "success"
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserProfileSchema


class AuthStatusResponse(BaseModel):
    status: str = "success"
    auth_required: bool
    environment: str
    authenticated: bool
    user: Optional[UserProfileSchema] = None
