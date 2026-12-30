"""
MedVision AI — Phase 7: Stage 7.17 Configuration Schema & Numerical Bounds Hardening
Location: src/validation/config_schema.py

Defines a strict, immutable, typed Pydantic configuration schema:
1. Rejects unknown/unexpected configuration keys (extra='forbid').
2. Rejects NaN, Infinity, negative values, and disabled limits.
3. Rejects booleans passed as integers/floats (strict=True).
4. Validates relational bounds (min < max).
5. Enforces runtime immutability (frozen=True).
"""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)


class BaseHardenedConfig(BaseModel):
    """Base configuration model with extra='forbid' and frozen=True."""
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_assignment=True,
    )


class FileLimitsConfig(BaseHardenedConfig):
    """File size and header reading thresholds."""
    max_raster_size_bytes: StrictInt = Field(default=31457280, ge=1024, le=104857600)  # 1 KB to 100 MB
    max_dicom_size_bytes: StrictInt = Field(default=52428800, ge=1024, le=209715200)   # 1 KB to 200 MB
    header_read_bytes: StrictInt = Field(default=256, ge=16, le=4096)
    min_file_size_bytes: StrictInt = Field(default=1, ge=1, le=1024)

    @model_validator(mode="after")
    def validate_file_size_relationships(self) -> "FileLimitsConfig":
        if self.min_file_size_bytes >= self.max_raster_size_bytes:
            raise ValueError(
                f"min_file_size_bytes ({self.min_file_size_bytes}) must be strictly less than "
                f"max_raster_size_bytes ({self.max_raster_size_bytes})."
            )
        if self.min_file_size_bytes >= self.max_dicom_size_bytes:
            raise ValueError(
                f"min_file_size_bytes ({self.min_file_size_bytes}) must be strictly less than "
                f"max_dicom_size_bytes ({self.max_dicom_size_bytes})."
            )
        return self


class DimensionLimitsConfig(BaseHardenedConfig):
    """Image spatial resolution and aspect ratio thresholds."""
    min_width: StrictInt = Field(default=64, ge=16, le=2048)
    min_height: StrictInt = Field(default=64, ge=16, le=2048)
    max_width: StrictInt = Field(default=4096, ge=64, le=8192)
    max_height: StrictInt = Field(default=4096, ge=64, le=8192)
    min_aspect_ratio: Union[StrictFloat, StrictInt] = Field(default=0.33, ge=0.05, le=1.0)
    max_aspect_ratio: Union[StrictFloat, StrictInt] = Field(default=3.0, ge=1.0, le=10.0)
    max_image_pixels: StrictInt = Field(default=17000000, ge=1000, le=35000000)
    target_canonical_mode: StrictStr = Field(default="RGB")

    @field_validator("min_aspect_ratio", "max_aspect_ratio")
    @classmethod
    def validate_finite_floats(cls, v: Union[float, int]) -> float:
        val = float(v)
        if not math.isfinite(val):
            raise ValueError("Aspect ratio limits must be finite numbers (no NaN or Inf).")
        return val

    @field_validator("target_canonical_mode")
    @classmethod
    def validate_canonical_mode(cls, v: str) -> str:
        if v.upper() != "RGB":
            raise ValueError("target_canonical_mode must be 'RGB' for model inference bridge.")
        return "RGB"

    @model_validator(mode="after")
    def validate_dimension_relationships(self) -> "DimensionLimitsConfig":
        if self.min_width > self.max_width:
            raise ValueError(f"min_width ({self.min_width}) cannot exceed max_width ({self.max_width}).")
        if self.min_height > self.max_height:
            raise ValueError(f"min_height ({self.min_height}) cannot exceed max_height ({self.max_height}).")
        if float(self.min_aspect_ratio) > float(self.max_aspect_ratio):
            raise ValueError(
                f"min_aspect_ratio ({self.min_aspect_ratio}) cannot exceed max_aspect_ratio ({self.max_aspect_ratio})."
            )
        return self


class FormatSpecification(BaseHardenedConfig):
    """Specification for a permitted container format."""
    enabled: StrictBool = True
    canonical_name: StrictStr
    mime_types: List[StrictStr] = Field(default_factory=list)
    permitted_extensions: List[StrictStr] = Field(default_factory=list)
    magic_bytes_hex: List[StrictStr] = Field(default_factory=list)
    offset: StrictInt = Field(default=0, ge=0, le=4096)
    preamble_length: Optional[StrictInt] = Field(default=None, ge=0, le=4096)


class ContentScreeningConfig(BaseHardenedConfig):
    """Clinical heuristic dynamic range and metadata screening rules."""
    min_intensity_std: Union[StrictFloat, StrictInt] = Field(default=1.0, ge=0.01, le=50.0)
    min_unique_intensities: StrictInt = Field(default=5, ge=2, le=256)
    allowed_modalities: List[StrictStr] = Field(default=["CR", "DX", "RG"])
    rejected_modalities: List[StrictStr] = Field(default_factory=list)
    allowed_body_parts: List[StrictStr] = Field(default=["CHEST", "THORAX"])
    rejected_body_parts: List[StrictStr] = Field(default_factory=list)
    allowed_view_positions: List[StrictStr] = Field(default=["PA", "AP"])
    rejected_view_positions: List[StrictStr] = Field(default=["LATERAL", "LAT", "LL", "RL"])

    @field_validator("min_intensity_std")
    @classmethod
    def validate_std_finite(cls, v: Union[float, int]) -> float:
        val = float(v)
        if not math.isfinite(val):
            raise ValueError("min_intensity_std must be a finite positive number.")
        return val


class SecurityConfig(BaseHardenedConfig):
    """Defensive security flags."""
    enforce_signature_verification: StrictBool = True
    reject_spoofed_extensions: StrictBool = True
    allow_extensionless_rasters: StrictBool = True
    strip_dicom_phi_tags: StrictBool = True
    allow_indeterminate_to_inference: StrictBool = False
    log_internal_paths: StrictBool = False


class ValidationConfig(BaseHardenedConfig):
    """Root configuration model representing the entire validation configuration schema."""
    version: StrictStr = "1.0.0"
    description: Optional[StrictStr] = None
    file_limits: FileLimitsConfig = Field(default_factory=FileLimitsConfig)
    dimension_limits: DimensionLimitsConfig = Field(default_factory=DimensionLimitsConfig)
    formats: Dict[StrictStr, FormatSpecification] = Field(default_factory=dict)
    content_screening: ContentScreeningConfig = Field(default_factory=ContentScreeningConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)


def validate_and_load_config(config_data_or_path: Optional[Union[Dict[str, Any], str, Path]] = None) -> ValidationConfig:
    """
    Safely validate and instantiate a hardened immutable ValidationConfig instance.

    Args:
        config_data_or_path: Dictionary, file path to YAML, or None (loads default config).

    Returns:
        Validated immutable ValidationConfig instance.

    Raises:
        ValueError: If YAML is malformed, required bounds fail, unknown keys exist, or schema is violated.
    """
    raw_dict: Dict[str, Any]
    if config_data_or_path is None or isinstance(config_data_or_path, (str, Path)):
        p = Path(config_data_or_path) if config_data_or_path else Path(__file__).resolve().parent.parent.parent / "configs/image_validation_config.yaml"
        if not p.exists():
            raise FileNotFoundError(f"Configuration file not found at: {p}")
        try:
            with open(p, "r", encoding="utf-8") as f:
                content = yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to parse YAML configuration: {str(e)}") from e

        if not isinstance(content, dict):
            raise ValueError("Configuration YAML root must be a mapping dictionary.")
        raw_dict = content.get("validation", content)
    elif isinstance(config_data_or_path, dict):
        raw_dict = config_data_or_path.get("validation", config_data_or_path)
    else:
        raise ValueError(f"Unsupported configuration source type: {type(config_data_or_path).__name__}")

    return ValidationConfig.model_validate(raw_dict)

