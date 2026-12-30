"""
Model metadata and preprocessing specification schemas.
Location: backend/app/schemas/model.py
"""

from typing import List, Optional
from pydantic import BaseModel


class PreprocessingSpecSchema(BaseModel):
    spec_id: str
    color_mode: str
    resize: List[int]
    interpolation: str
    scaling: str
    normalization_mean: List[float]
    normalization_std: List[float]
    normalization_source: str
    applied_once: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    model_version: str
    checkpoint_path: str
    checkpoint_verified: bool
    checkpoint_sha256: Optional[str] = None
    checkpoint_epoch: Optional[int] = None
    parameter_count: int
    device: str
    torch_num_threads: int
    input_channels: int
    input_size: List[int]
    num_classes: int
    label_order: List[str]
    model_ready: bool
    load_time_ms: Optional[float] = None
    explainability_available: bool
    gradcam_target_layer: str
    preprocessing: PreprocessingSpecSchema
    clinical_notice: str
