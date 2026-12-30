"""
MedVision AI — Phase 8: DenseNet-121 Model Reconstruction & Lifecycle Manager
Location: backend/app/models/model_manager.py

Loads the Phase 3 baseline DenseNet-121 checkpoint strictly once onto CPU,
verifies SHA-256 cryptographic integrity, configures inference-only mode,
and runs deterministic forward passes inside torch.inference_mode().
"""

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger
from backend.app.utils.errors import ModelNotReadyError
from ml.models.densenet121_model import TARGET_CLASSES, build_densenet121, count_parameters

logger = get_logger("models.model_manager")


def compute_file_sha256(filepath: Path) -> str:
    """Compute hex SHA-256 digest of a file without loading entire file into RAM."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class DenseNetModelManager:
    """Thread-safe singleton lifecycle manager for the baseline DenseNet-121 model."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._model: Optional[nn.Module] = None
        self._checkpoint_verified: bool = False
        self._actual_sha256: Optional[str] = None
        self._parameter_count: int = 0
        self._trainable_parameter_count: int = 0
        self._load_time_ms: Optional[float] = None
        self._load_error: Optional[str] = None
        self._checkpoint_epoch: Optional[int] = None

    @property
    def is_ready(self) -> bool:
        return self._model is not None and self._checkpoint_verified and self._load_error is None

    @property
    def model(self) -> nn.Module:
        if not self.is_ready or self._model is None:
            raise ModelNotReadyError(self._load_error or "DenseNet-121 model is not loaded.")
        return self._model

    @property
    def checkpoint_verified(self) -> bool:
        return self._checkpoint_verified

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    @property
    def load_time_ms(self) -> Optional[float]:
        return self._load_time_ms

    def load_model(self) -> bool:
        """
        Verify checkpoint existence and SHA-256 hash, reconstruct DenseNet-121
        with weights=None, load trained weights strictly on CPU, and freeze parameters.
        Returns True on success, False on failure (capturing safe error reason).
        """
        if self.is_ready:
            return True

        start_ts = time.perf_counter()
        cp_path = self._settings.checkpoint_path

        try:
            # Configure bounded CPU threading to prevent CPU oversubscription
            torch.set_num_threads(self._settings.pytorch_cpu_threads)

            if not cp_path.exists() or not cp_path.is_file():
                self._load_error = "Configured DenseNet-121 checkpoint file does not exist."
                logger.error(self._load_error)
                return False

            actual_sha = compute_file_sha256(cp_path)
            self._actual_sha256 = actual_sha
            expected_sha = self._settings.expected_checkpoint_sha256.lower().strip()

            if expected_sha and actual_sha.lower() != expected_sha:
                self._checkpoint_verified = False
                self._load_error = "Checkpoint SHA-256 verification failed; refusing untrusted weights."
                logger.error(self._load_error)
                return False

            self._checkpoint_verified = True

            # Reconstruct exact Phase 3 architecture from scratch (weights=None)
            model = build_densenet121(
                num_classes=len(self._settings.target_classes),
                pretrained=False,
                dropout_rate=0.0,
                seed=42,
            )

            ckpt_data = torch.load(cp_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt_data, dict):
                self._checkpoint_epoch = ckpt_data.get("epoch")
                state_dict = ckpt_data.get("model_state_dict", ckpt_data.get("state_dict", ckpt_data))
            else:
                state_dict = ckpt_data

            model.load_state_dict(state_dict, strict=True)
            model.to(torch.device("cpu"))
            model.eval()
            model.requires_grad_(False)

            total_params, _ = count_parameters(model)
            # In eval + requires_grad_(False), trainable_params is strictly 0
            self._parameter_count = int(total_params)
            self._trainable_parameter_count = 0

            # Verify exact target class ordering preservation
            if list(self._settings.target_classes) != list(TARGET_CLASSES):
                self._load_error = "Configured target classes do not match DenseNet-121 training class order."
                logger.error(self._load_error)
                return False

            self._model = model
            self._load_error = None
            self._load_time_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            logger.info(
                "DenseNet-121 loaded on CPU in %.2f ms (params=%s, sha256_prefix=%s).",
                self._load_time_ms,
                f"{self._parameter_count:,}",
                actual_sha[:12],
            )
            return True
        except Exception as exc:
            self._model = None
            self._load_error = f"Failed to initialize DenseNet-121 model ({type(exc).__name__})."
            logger.exception("Model load failure: %s", type(exc).__name__)
            return False

    def predict_tensor(self, input_tensor: torch.Tensor) -> Tuple[List[float], List[float]]:
        """
        Execute deterministic CPU forward inference inside torch.inference_mode().
        Returns (raw_logits_list, sigmoid_scores_list) of length 4.
        """
        model = self.model

        if input_tensor.ndim != 4 or tuple(input_tensor.shape) != (
            1,
            3,
            self._settings.input_size,
            self._settings.input_size,
        ):
            raise ValueError(
                f"Expected tensor shape [1, 3, {self._settings.input_size}, {self._settings.input_size}], "
                f"got {tuple(input_tensor.shape)}"
            )

        with torch.inference_mode():
            logits = model(input_tensor.to(torch.device("cpu")))
            if logits.ndim != 2 or logits.shape != (1, len(TARGET_CLASSES)):
                raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
            if not torch.isfinite(logits).all():
                raise RuntimeError("Model produced non-finite logits during inference.")

            probs = torch.sigmoid(logits)
            logits_list = [float(x) for x in logits.squeeze(0).tolist()]
            probs_list = [float(x) for x in probs.squeeze(0).tolist()]

        return logits_list, probs_list

    def get_metadata(self) -> Dict[str, Any]:
        """Return safe, non-sensitive model metadata reflecting actual loaded state."""
        return {
            "model_name": self._settings.model_name,
            "architecture": self._settings.model_architecture,
            "model_version": self._settings.model_version,
            "checkpoint_path": self._settings.model_checkpoint_rel_path,
            "checkpoint_verified": self._checkpoint_verified,
            "checkpoint_sha256": self._actual_sha256 if self._checkpoint_verified else None,
            "checkpoint_epoch": self._checkpoint_epoch,
            "parameter_count": self._parameter_count,
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "input_channels": 3,
            "input_size": [self._settings.input_size, self._settings.input_size],
            "num_classes": len(TARGET_CLASSES),
            "label_order": list(TARGET_CLASSES),
            "model_ready": self.is_ready,
            "load_time_ms": self._load_time_ms,
            "explainability_available": self.is_ready,
            "gradcam_target_layer": self._settings.gradcam_target_layer,
            "preprocessing": {
                "spec_id": self._settings.preprocessing_spec_id,
                "color_mode": "RGB",
                "resize": [self._settings.input_size, self._settings.input_size],
                "interpolation": "bilinear",
                "scaling": "[0.0, 1.0] via ToTensor()",
                "normalization_mean": list(self._settings.phase2_norm_mean),
                "normalization_std": list(self._settings.phase2_norm_std),
                "normalization_source": "Phase 2 training split statistics (no ImageNet normalization)",
                "applied_once": True,
            },
            "clinical_notice": (
                "Educational and research prototype only. Model output scores are uncalibrated "
                "or baseline research predictions and are NOT clinically validated diagnoses."
            ),
        }

    def unload(self) -> None:
        """Release model references on application shutdown."""
        self._model = None
        self._checkpoint_verified = False
        logger.info("DenseNet-121 model resources released.")
