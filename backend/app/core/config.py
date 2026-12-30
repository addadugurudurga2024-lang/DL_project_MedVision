"""
MedVision AI — Phase 8: Centralized Backend Configuration
Location: backend/app/core/config.py

Centralizes application settings, safe root-relative path resolution,
Phase 2 canonical preprocessing constants, CORS origins, upload ceilings,
and MongoDB connection parameters via pydantic-settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import List, Set
import sys

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve repository root reliably (D:\DL Project_Medical)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Settings(BaseSettings):
    """Centralized backend configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application metadata
    app_name: str = "MedVision AI - Backend API"
    app_description: str = (
        "Explainable Chest X-ray Analysis Platform API "
        "(Educational & Research Prototype — Not Clinically Validated)"
    )
    app_version: str = "0.8.0"
    environment: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    # CORS configuration (explicit origins; no wildcard when credentials enabled)
    cors_origins: str = (
        "http://localhost:5173,"
        "http://127.0.0.1:5173,"
        "http://localhost:3000,"
        "http://127.0.0.1:3000"
    )

    # DenseNet-121 baseline model configuration (Phase 3)
    model_name: str = "DenseNet-121"
    model_version: str = "baseline_epoch1"
    model_architecture: str = "DenseNet-121 (weights=None, 4-label multi-label head)"
    model_checkpoint_rel_path: str = "artifacts/models/densenet121/baseline_epoch1/best_model.pth"
    expected_checkpoint_sha256: str = (
        "4f7fa8bbba4e9fc9c5928ef89992095c4d6311404f9af365f7a2f63b4e47062f"
    )
    target_classes: List[str] = Field(
        default_factory=lambda: ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]
    )
    gradcam_target_layer: str = "model.features.norm5"
    pytorch_cpu_threads: int = Field(default=4, ge=1, le=32)

    # Bounded inference concurrency & queue protection (CPU workstation safety)
    max_concurrent_inference: int = Field(default=1, ge=1, le=8)
    max_inference_queue_waiters: int = Field(default=4, ge=0, le=32)
    inference_acquire_timeout_seconds: float = Field(default=15.0, ge=0.1, le=120.0)

    # Canonical Phase 2 preprocessing contract
    input_size: int = 224
    preprocessing_spec_id: str = "phase2_train_norm_rgb_224_v1"
    phase2_norm_mean: List[float] = Field(default_factory=lambda: [0.50591, 0.50591, 0.50591])
    phase2_norm_std: List[float] = Field(default_factory=lambda: [0.25116, 0.25116, 0.25116])

    # Phase 7 validation config path, research raster policy & upload limits
    validation_config_rel_path: str = "configs/image_validation_config.yaml"
    max_upload_bytes: int = Field(default=52_428_800, ge=1024)  # 50 MB matching DICOM max
    allow_experimental_raster_inference: bool = True

    # Bounded server-side temporary result store for explicit Save-to-History
    temp_result_ttl_seconds: int = Field(default=1800, ge=30, le=86400)
    temp_result_max_entries: int = Field(default=100, ge=5, le=2000)

    # MongoDB persistence configuration (exclusive persistent database)
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_database: str = "medvision_ai"
    mongodb_collection_history: str = "analysis_history"
    mongodb_collection_users: str = "users"
    mongodb_max_pool_size: int = Field(default=10, ge=1, le=100)
    mongodb_server_selection_timeout_ms: int = Field(default=3000, ge=500, le=30000)

    # M3 Security, Authentication & Rate Limiting
    # Fail-closed by default; local solo/test fixtures must opt out explicitly in development/test only.
    auth_required: bool = Field(default=True, alias="AUTH_REQUIRED")
    jwt_secret_key: str = Field(
        default="dev-only-insecure-change-in-production-medvision-key",
        alias="JWT_SECRET_KEY",
    )
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    jwt_expire_minutes: int = Field(default=60, ge=5, le=1440, alias="JWT_EXPIRE_MINUTES")
    metrics_allowed_roles: str = Field(default="operator,admin", alias="METRICS_ALLOWED_ROLES")

    rate_limit_enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    rate_limit_inference_per_minute: int = Field(default=30, ge=1, le=600, alias="RATE_LIMIT_INFERENCE_PER_MINUTE")
    rate_limit_auth_per_minute: int = Field(default=20, ge=1, le=600, alias="RATE_LIMIT_AUTH_PER_MINUTE")
    rate_limit_default_per_minute: int = Field(default=120, ge=10, le=5000, alias="RATE_LIMIT_DEFAULT_PER_MINUTE")

    enable_hsts: bool = Field(default=False, alias="ENABLE_HSTS")
    trust_proxy_headers: bool = Field(default=False, alias="TRUST_PROXY_HEADERS")

    @field_validator("cors_origins")
    @classmethod
    def _reject_wildcard_cors(cls, v: str) -> str:
        origins = [o.strip() for o in v.split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("Wildcard '*' CORS origin is prohibited when credentials are allowed.")
        return v

    @model_validator(mode="after")
    def _validate_production_security(self) -> "Settings":
        env = self.environment.strip().lower()
        if env not in {"development", "test", "staging", "production"}:
            raise ValueError("ENVIRONMENT must be one of: development, test, staging, production.")
        self.environment = env

        if env in {"production", "staging"}:
            if not self.auth_required:
                raise ValueError(f"{env.capitalize()} mode requires AUTH_REQUIRED=true.")
            secret = (self.jwt_secret_key or "").strip()
            secret_lower = secret.lower()
            if (
                not secret
                or len(secret) < 32
                or secret_lower.startswith("dev-only-")
                or secret_lower.startswith("replace_with_")
                or "change-in-production" in secret_lower
                or "insecure" in secret_lower
                or "changeme" in secret_lower
            ):
                raise ValueError(f"{env.capitalize()} mode requires a strong non-default JWT_SECRET_KEY (>= 32 chars).")
            if not self.rate_limit_enabled:
                raise ValueError(f"{env.capitalize()} mode requires RATE_LIMIT_ENABLED=true.")
            if not self.cors_origin_list:
                raise ValueError(f"{env.capitalize()} mode requires explicit non-empty CORS_ORIGINS.")
        return self

    @property
    def metrics_allowed_role_set(self) -> Set[str]:
        return {r.strip().lower() for r in self.metrics_allowed_roles.split(",") if r.strip()}

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @property
    def checkpoint_path(self) -> Path:
        return (PROJECT_ROOT / self.model_checkpoint_rel_path).resolve()

    @property
    def validation_config_path(self) -> Path:
        return (PROJECT_ROOT / self.validation_config_rel_path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
