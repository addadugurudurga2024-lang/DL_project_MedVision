"""
MedVision AI — Phase 8: Grad-CAM Explainability Service
Location: backend/app/services/explainability_service.py

Integrates src/explainability/gradcam.py (DenseNetGradCAM targeting model.features.norm5)
with strict Phase 7 fail-closed validation, canonical Phase 2 preprocessing,
thread-safe locking around shared model hook registration, and clean memory disposal.
"""

import base64
import io
import math
import threading
import time
from typing import Any, Dict, Tuple

import anyio
from PIL import Image

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.services.preprocessing import convert_validated_to_model_tensor
from backend.app.services.validation_service import (
    ValidationService,
    sanitize_validation_summary,
)
from backend.app.utils.errors import ExplainabilityError
from ml.models.densenet121_model import TARGET_CLASSES
from src.explainability.gradcam import DenseNetGradCAM

logger = get_logger("services.explainability")


class ExplainabilityService:
    """Thread-safe service wrapping DenseNetGradCAM for API requests."""

    def __init__(
        self,
        settings: Settings,
        model_manager: DenseNetModelManager,
        validation_service: ValidationService,
    ):
        self._settings = settings
        self._model_manager = model_manager
        self._validation_service = validation_service
        self._gradcam_lock = threading.Lock()

    @staticmethod
    def resolve_target_class(target_class: str) -> str:
        """Validate target_class strictly against the 4 DenseNet-121 outputs."""
        if not isinstance(target_class, str) or not target_class.strip():
            raise ExplainabilityError(
                f"Target class is required. Valid options: {TARGET_CLASSES}",
                error_code="INVALID_TARGET_CLASS",
            )
        clean = target_class.strip().lower()
        for c in TARGET_CLASSES:
            if c.lower() == clean:
                return c
        raise ExplainabilityError(
            f"Unsupported target class '{target_class}'. Valid options: {TARGET_CLASSES}",
            error_code="INVALID_TARGET_CLASS",
        )

    @classmethod
    def validate_parameters(cls, target_class: str, alpha: Any) -> Tuple[str, float]:
        """Validate target_class and finite alpha in [0.05, 0.95] before buffering uploads."""
        canonical_class = cls.resolve_target_class(target_class)

        if isinstance(alpha, bool):
            raise ExplainabilityError(
                "Overlay blend factor 'alpha' must be a finite number between 0.05 and 0.95.",
                error_code="INVALID_EXPLAIN_PARAMETER",
            )
        try:
            alpha_val = float(alpha)
        except (TypeError, ValueError) as exc:
            raise ExplainabilityError(
                "Overlay blend factor 'alpha' must be a finite numeric value between 0.05 and 0.95.",
                error_code="INVALID_EXPLAIN_PARAMETER",
            ) from exc

        if not math.isfinite(alpha_val) or not (0.05 <= alpha_val <= 0.95):
            raise ExplainabilityError(
                "Overlay blend factor 'alpha' must be a finite number between 0.05 and 0.95.",
                error_code="INVALID_EXPLAIN_PARAMETER",
            )

        return canonical_class, alpha_val

    def ensure_model_ready(self) -> None:
        """Raise ModelNotReadyError early if DenseNet-121 baseline model is unloaded."""
        _ = self._model_manager.model

    @staticmethod
    def _encode_rgb_array_to_png_base64(rgb_array: Any) -> str:
        """Encode uint8 [H, W, 3] numpy array as PNG base64 string without touching disk."""
        pil_img = Image.fromarray(rgb_array, mode="RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def _run_gradcam_sync(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
        canonical_class: str,
        alpha: float,
    ) -> Dict[str, Any]:
        """Execute validation, preprocessing, and locked Grad-CAM computation in worker thread."""
        t0 = time.perf_counter()

        allow_raster = bool(getattr(self._settings, "allow_experimental_raster_inference", True))

        # 1. Phase 7 validation & gating (DICOM strict + research raster mode)
        val_result = self._validation_service.validate_and_gate(
            raw_bytes=raw_bytes,
            filename_hint=filename_hint,
            client_mime=client_mime,
            allow_experimental_raster=allow_raster,
        )

        # 2. Explicit Phase 2 preprocessing applied once
        model_tensor = convert_validated_to_model_tensor(
            pipeline=self._validation_service.pipeline,
            validation_result=val_result,
            settings=self._settings,
            allow_experimental_raster=allow_raster,
        )

        model = self._model_manager.model
        original_pil = val_result.canonical_image
        val_summary = sanitize_validation_summary(val_result)

        # Serialize Grad-CAM forward/backward hook execution on the shared model instance
        with self._gradcam_lock:
            try:
                engine = DenseNetGradCAM(
                    model=model,
                    target_layer_name=self._settings.gradcam_target_layer,
                    device="cpu",
                )
                cam_result = engine.generate_cam(
                    input_tensor=model_tensor,
                    target_class=canonical_class,
                    original_image=original_pil,
                    alpha=alpha,
                )
            except Exception as exc:
                logger.exception("Grad-CAM execution failed for class %s", canonical_class)
                raise ExplainabilityError(
                    f"Grad-CAM explanation generation failed ({type(exc).__name__}).",
                    error_code="EXPLAINABILITY_FAILURE",
                    status_code=500,
                ) from exc
            finally:
                # Ensure frozen evaluation state and zero dangling gradients
                model.zero_grad(set_to_none=True)
                model.eval()
                model.requires_grad_(False)

        overlay_b64 = self._encode_rgb_array_to_png_base64(cam_result.overlay_image)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Cleanup large intermediates
        del model_tensor
        val_result.canonical_image = None
        val_result.canonical_array = None

        return {
            "status": "success",
            "target_class": cam_result.target_class_name,
            "target_class_index": cam_result.target_class_idx,
            "target_layer": cam_result.target_layer_name,
            "raw_logit": round(float(cam_result.raw_logit), 6),
            "model_score": round(float(cam_result.raw_probability), 6),
            "overlay_image_format": "image/png;base64",
            "overlay_image_base64": overlay_b64,
            "image_dimensions": {
                "width": int(cam_result.original_size[0]),
                "height": int(cam_result.original_size[1]),
            },
            "cam_statistics": {
                "cam_min": round(float(cam_result.cam_min), 6),
                "cam_max": round(float(cam_result.cam_max), 6),
                "cam_mean": round(float(cam_result.cam_mean), 6),
                "non_zero_spatial_fraction": round(float(cam_result.non_zero_spatial_fraction), 6),
                "alpha_blend_factor": float(alpha),
            },
            "validation_summary": val_summary,
            "processing_duration_ms": elapsed_ms,
            "disclaimer": (
                "Visual Attribution Notice: Grad-CAM highlights spatial regions at "
                "model.features.norm5 contributing positively to the target class logit. "
                "Heatmaps are NOT confirmed anatomical pathology regions or pixel-level diagnoses."
            ),
        }

    async def explain_upload(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
        target_class: str,
        alpha: float = 0.40,
    ) -> Dict[str, Any]:
        """Validate parameters, ensure model ready, and generate Grad-CAM overlay."""
        self.ensure_model_ready()
        canonical_class, alpha_val = self.validate_parameters(target_class, alpha)

        return await anyio.to_thread.run_sync(
            self._run_gradcam_sync,
            raw_bytes,
            filename_hint,
            client_mime,
            canonical_class,
            alpha_val,
        )
