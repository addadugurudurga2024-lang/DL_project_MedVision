"""
MedVision AI — M3 Authentication, Password Hashing & Stateless HS256 JWT Service
Location: backend/app/services/auth_service.py

Uses Python stdlib hashlib.scrypt (N=16384, r=8, p=1) with per-user random salt,
constant-time digest comparison, and HMAC-SHA256 signed JWT tokens without external dependencies.
"""

import base64
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import secrets
import uuid
from typing import Any, Dict, Optional

from pymongo.errors import DuplicateKeyError, PyMongoError

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger
from backend.app.db.mongodb import MongoDBManager
from backend.app.utils.errors import (
    AuthenticationError,
    ConflictError,
    DatabaseUnavailableError,
)

logger = get_logger("services.auth")

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


@dataclass(frozen=True)
class AuthenticatedUser:
    """Resolved request identity (authenticated researcher or optional local anonymous mode)."""

    user_id: Optional[str]
    username: str
    email: str
    role: str
    is_authenticated: bool
    created_at: str = ""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * ((4 - len(segment) % 4) % 4)
    return base64.urlsafe_b64decode((segment + pad).encode("ascii"))


def hash_password(password: str) -> str:
    """Hash a password with per-user 16-byte CSPRNG salt and hashlib.scrypt."""
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64url_encode(salt)}${_b64url_encode(derived)}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify password against stored scrypt hash in constant time."""
    try:
        parts = stored_hash.split("$")
        if len(parts) != 6 or parts[0] != "scrypt":
            return False
        n_val = int(parts[1])
        r_val = int(parts[2])
        p_val = int(parts[3])
        salt = _b64url_decode(parts[4])
        expected = _b64url_decode(parts[5])
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n_val,
            r=r_val,
            p=p_val,
            dklen=len(expected),
        )
        return hmac.compare_digest(derived, expected)
    except Exception:
        return False


def create_access_token(
    *,
    user_id: str,
    username: str,
    role: str,
    secret_key: str,
    expire_minutes: int,
) -> tuple[str, int]:
    """Create signed HS256 JWT access token with iat/exp/jti claims."""
    now = datetime.now(timezone.utc)
    expires_in = max(60, int(expire_minutes) * 60)
    exp_ts = int((now + timedelta(seconds=expires_in)).timestamp())

    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user_id,
        "username": username,
        "role": role,
        "iat": int(now.timestamp()),
        "exp": exp_ts,
        "jti": secrets.token_hex(12),
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}", expires_in


def decode_access_token(token: str, secret_key: str) -> Dict[str, Any]:
    """Validate HS256 signature and expiration strictly; raise AuthenticationError on any tamper."""
    if not token or token.count(".") != 2:
        raise AuthenticationError("Invalid or malformed authentication token.")

    h_b64, p_b64, s_b64 = token.split(".", 2)
    try:
        header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
        if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
            raise AuthenticationError("Unsupported authentication token header.")

        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        expected_sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
        provided_sig = _b64url_decode(s_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise AuthenticationError("Invalid authentication token signature.")

        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        if not isinstance(payload, dict) or not payload.get("sub"):
            raise AuthenticationError("Malformed authentication token claims.")

        exp = int(payload.get("exp", 0))
        if exp <= int(datetime.now(timezone.utc).timestamp()):
            raise AuthenticationError("Authentication token has expired.")
        return payload
    except AuthenticationError:
        raise
    except Exception as exc:
        raise AuthenticationError("Invalid or corrupted authentication token.") from exc


class AuthService:
    """Manages researcher registration, login, and Bearer token resolution."""

    def __init__(self, settings: Settings, mongo_manager: MongoDBManager):
        self._settings = settings
        self._mongo = mongo_manager

    @staticmethod
    def _to_public_profile(doc: Dict[str, Any]) -> Dict[str, Any]:
        created = doc.get("created_at")
        if isinstance(created, datetime):
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            created_str = created.isoformat()
        else:
            created_str = str(created or datetime.now(timezone.utc).isoformat())
        return {
            "user_id": str(doc["user_id"]),
            "username": str(doc["username"]),
            "email": str(doc["email"]),
            "role": str(doc.get("role", "researcher")),
            "created_at": created_str,
        }

    async def register_user(self, *, username: str, email: str, password: str) -> Dict[str, Any]:
        clean_username = username.strip()
        clean_email = email.strip().lower()
        user_id = f"usr_{uuid.uuid4().hex[:16]}"
        now = datetime.now(timezone.utc)
        doc = {
            "user_id": user_id,
            "username": clean_username,
            "username_lower": clean_username.lower(),
            "email": clean_email,
            "password_hash": hash_password(password),
            "role": "researcher",
            "created_at": now,
        }

        try:
            users_col = self._mongo.get_users_collection()
            await users_col.insert_one(dict(doc))
            logger.info("Registered new researcher account user_id=%s", user_id)
        except DuplicateKeyError as exc:
            raise ConflictError("Username or email is already registered.") from exc
        except DatabaseUnavailableError:
            raise
        except PyMongoError as exc:
            logger.error("User registration database error: %s", type(exc).__name__)
            raise DatabaseUnavailableError("Failed to register account in MongoDB.") from exc

        token, expires_in = create_access_token(
            user_id=user_id,
            username=clean_username,
            role="researcher",
            secret_key=self._settings.jwt_secret_key,
            expire_minutes=self._settings.jwt_expire_minutes,
        )
        return {
            "status": "success",
            "access_token": token,
            "token_type": "bearer",
            "expires_in_seconds": expires_in,
            "user": self._to_public_profile(doc),
        }

    async def authenticate_user(self, *, identifier: str, password: str) -> Dict[str, Any]:
        clean_id = identifier.strip().lower()
        try:
            users_col = self._mongo.get_users_collection()
            doc = await users_col.find_one(
                {"$or": [{"email": clean_id}, {"username_lower": clean_id}]},
                {"_id": 0},
            )
        except DatabaseUnavailableError:
            raise
        except PyMongoError as exc:
            logger.error("Login database query failure: %s", type(exc).__name__)
            raise DatabaseUnavailableError("Failed to verify credentials against MongoDB.") from exc

        if doc is None:
            # Perform dummy scrypt verification to mitigate user-enumeration timing side-channels
            verify_password(password, "scrypt$16384$8$1$AAAAAAAAAAAAAAAAAAAAAA==$AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=")
            logger.warning("Failed login attempt.")
            raise AuthenticationError("Invalid username/email or password.")

        if not verify_password(password, str(doc.get("password_hash", ""))):
            logger.warning("Failed login attempt.")
            raise AuthenticationError("Invalid username/email or password.")

        user_id = str(doc["user_id"])
        token, expires_in = create_access_token(
            user_id=user_id,
            username=str(doc["username"]),
            role=str(doc.get("role", "researcher")),
            secret_key=self._settings.jwt_secret_key,
            expire_minutes=self._settings.jwt_expire_minutes,
        )
        return {
            "status": "success",
            "access_token": token,
            "token_type": "bearer",
            "expires_in_seconds": expires_in,
            "user": self._to_public_profile(doc),
        }

    async def resolve_bearer_header(
        self,
        authorization_header: Optional[str],
        *,
        require_auth: Optional[bool] = None,
    ) -> AuthenticatedUser:
        """
        Resolve Authorization: Bearer <token>.
        When auth is required (AUTH_REQUIRED=true or explicit require_auth=True), fail closed with HTTP 401.
        When auth is optional (local dev/legacy test suite), invalid provided tokens STILL fail with 401,
        while absent headers fall back to unauthenticated anonymous local research mode.
        """
        must_auth = self._settings.auth_required if require_auth is None else require_auth
        if not authorization_header or not authorization_header.strip():
            if must_auth:
                raise AuthenticationError("Authentication required. Please sign in and retry.")
            return AuthenticatedUser(
                user_id=None,
                username="anonymous_local",
                email="",
                role="researcher",
                is_authenticated=False,
            )

        parts = authorization_header.strip().split(" ", 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            raise AuthenticationError("Authorization header must use 'Bearer <token>' format.")

        payload = decode_access_token(parts[1].strip(), self._settings.jwt_secret_key)
        user_id = str(payload["sub"])
        try:
            users_col = self._mongo.get_users_collection()
            doc = await users_col.find_one({"user_id": user_id}, {"_id": 0, "password_hash": 0})
        except DatabaseUnavailableError:
            raise
        except PyMongoError as exc:
            logger.error("User lookup failed: %s", type(exc).__name__)
            raise DatabaseUnavailableError("Failed to verify session user.") from exc

        if doc is None:
            raise AuthenticationError("Authenticated user account no longer exists.")

        prof = self._to_public_profile(doc)
        return AuthenticatedUser(
            user_id=prof["user_id"],
            username=prof["username"],
            email=prof["email"],
            role=prof["role"],
            is_authenticated=True,
            created_at=prof["created_at"],
        )
