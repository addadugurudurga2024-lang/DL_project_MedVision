"""
MedVision AI — Phase 6: Stage 6.3 Reusable Grad-CAM Engine Implementation
Location: src/explainability/gradcam.py

Implements Gradient-weighted Class Activation Mapping (Grad-CAM) for DenseNet-121.
Mathematical Formulation (Selvaraju et al., ICCV 2017):
    alpha_k^c = (1 / Z) * sum_i sum_j (d y^c / d A_ij^k)
    L_Grad-CAM^c = ReLU(sum_k alpha_k^c * A^k)

Key Features:
- Frozen model parameters (requires_grad=False) with input-driven autograd activation tracking.
- Target layer: model.densenet.features.norm5 (all 1024 channels at 7x7 spatial resolution).
- Safe tensor-level backward hook to prevent inplace ReLU conflicts.
- Raw logit class scoring (no uncalibrated sigmoid or post-hoc Platt scaling before gradients).
- Defensive normalization handling: zero-valued heatmaps, NaNs, Infs, and constant maps.
- Bilinear upsampling to match original image dimensions.
- High-quality OpenCV Jet / Viridis colormap blending with original radiograph.
- Memory leak prevention: explicit hook cleanup and tensor detachment in finally blocks.
"""

import sys
import hashlib
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, Tuple, Optional, Union, List

import cv2
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure ml package importable
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from ml.models.densenet121_model import build_densenet121, TARGET_CLASSES, NUM_CLASSES
from ml.data.transforms import safe_load_image, get_eval_transforms

EXPECTED_CHECKPOINT_SHA256 = "4f7fa8bbba4e9fc9c5928ef89992095c4d6311404f9af365f7a2f63b4e47062f"
DEFAULT_MEAN = [0.50591, 0.50591, 0.50591]
DEFAULT_STD = [0.25116, 0.25116, 0.25116]

@dataclass
class GradCAMResult:
    """
    Structured container for Grad-CAM outputs and diagnostic metadata.
    """
    target_class_name: str
    target_class_idx: int
    raw_logit: float
    raw_probability: float
    raw_cam: np.ndarray             # [7, 7] before resizing
    normalized_cam: np.ndarray      # [H, W] in [0.0, 1.0]
    overlay_image: np.ndarray       # [H, W, 3] RGB uint8 [0, 255]
    original_image: np.ndarray      # [H, W, 3] RGB uint8 [0, 255]
    target_layer_name: str
    original_size: Tuple[int, int]  # (width, height)
    cam_min: float
    cam_max: float
    cam_mean: float
    non_zero_spatial_fraction: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Returns JSON-serializable dictionary representation."""
        return {
            "target_class_name": self.target_class_name,
            "target_class_idx": self.target_class_idx,
            "raw_logit": round(float(self.raw_logit), 6),
            "raw_probability": round(float(self.raw_probability), 6),
            "target_layer_name": self.target_layer_name,
            "original_size": list(self.original_size),
            "cam_min": round(float(self.cam_min), 6),
            "cam_max": round(float(self.cam_max), 6),
            "cam_mean": round(float(self.cam_mean), 6),
            "non_zero_spatial_fraction": round(float(self.non_zero_spatial_fraction), 6),
            "metadata": self.metadata
        }

def compute_sha256(filepath: Path | str) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def load_frozen_densenet_for_gradcam(
    checkpoint_path: Path | str,
    device: str = "cpu",
    expected_sha256: Optional[str] = EXPECTED_CHECKPOINT_SHA256
) -> nn.Module:
    """
    Loads and validates the frozen DenseNet-121 model strictly on CPU.
    Validates SHA-256 checksum and sets model.requires_grad_(False).
    """
    cp_path = Path(checkpoint_path)
    if not cp_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {cp_path}")
    
    if expected_sha256:
        actual_sha = compute_sha256(cp_path)
        if actual_sha != expected_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch! Found {actual_sha}, expected {expected_sha256}."
            )

    model = build_densenet121(num_classes=4, pretrained=False, seed=42)
    cp_data = torch.load(cp_path, map_location=device, weights_only=False)
    state_dict = cp_data.get("model_state_dict", cp_data)
    model.load_state_dict(state_dict, strict=True)
    
    # Freeze model parameters to prevent unintentional gradient accumulation
    model.eval()
    model.requires_grad_(False)
    
    return model

class DenseNetGradCAM:
    """
    Production-grade Grad-CAM engine for DenseNet-121 architecture.
    """
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        target_layer_name: str = "model.features.norm5",
        device: str = "cpu"
    ):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()
        
        # Ensure model weights remain strictly frozen
        self.model.requires_grad_(False)

        # Default to norm5 (verified final 1024-channel representation)
        if target_layer is None:
            if hasattr(model, "densenet") and hasattr(model.densenet, "features"):
                self.target_layer = model.densenet.features.norm5
                self.target_layer_name = "model.features.norm5"
            else:
                raise AttributeError("Could not locate features.norm5 on the provided model.")
        else:
            self.target_layer = target_layer
            self.target_layer_name = target_layer_name

    def _resolve_class_index(self, target_class: Union[int, str]) -> Tuple[int, str]:
        """Maps class index or class name to validated (index, name) tuple."""
        if isinstance(target_class, int):
            if not 0 <= target_class < NUM_CLASSES:
                raise ValueError(f"Target class index {target_class} out of bounds [0, {NUM_CLASSES - 1}].")
            return target_class, TARGET_CLASSES[target_class]
        elif isinstance(target_class, str):
            c_clean = target_class.strip()
            # Case-insensitive match
            matches = [i for i, c in enumerate(TARGET_CLASSES) if c.lower() == c_clean.lower()]
            if not matches:
                raise ValueError(f"Target class '{target_class}' not in recognized classes: {TARGET_CLASSES}")
            idx = matches[0]
            return idx, TARGET_CLASSES[idx]
        else:
            raise TypeError(f"Target class must be int or str, got {type(target_class)}")

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Union[int, str],
        original_image: Optional[Union[np.ndarray, Image.Image]] = None,
        alpha: float = 0.40,
        colormap: int = cv2.COLORMAP_JET
    ) -> GradCAMResult:
        """
        Generates class-specific Grad-CAM heatmap and blended overlay.

        Args:
            input_tensor: 4D preprocessed input tensor [1, 3, 224, 224] or 3D [3, 224, 224].
            target_class: Class index (0-3) or class name string.
            original_image: Optional RGB image for overlay (PIL Image or numpy uint8 [H, W, 3]).
            alpha: Transparency factor for heatmap overlay blending [0.0, 1.0].
            colormap: OpenCV colormap constant (default: cv2.COLORMAP_JET).

        Returns:
            GradCAMResult containing raw activations, normalized heatmaps, and overlay image.
        """
        class_idx, class_name = self._resolve_class_index(target_class)

        # Ensure 4D tensor [1, 3, 224, 224]
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        elif input_tensor.dim() != 4 or input_tensor.shape[0] != 1:
            raise ValueError(f"Expected single input tensor with shape [1, 3, H, W], got {list(input_tensor.shape)}")

        input_tensor = input_tensor.to(self.device)

        # Enable autograd for input tensor so intermediate activations track gradients
        input_var = input_tensor.clone().detach().requires_grad_(True)

        activations = []
        gradients = []

        def forward_hook(module, inp, out):
            activations.append(out)
            # Register backward hook on the activation tensor
            out.register_hook(lambda grad: gradients.append(grad))

        hook_handle = self.target_layer.register_forward_hook(forward_hook)

        try:
            with torch.enable_grad():
                # Forward pass
                logits = self.model(input_var)
                
                if logits.dim() != 2 or logits.shape[1] != NUM_CLASSES:
                    raise RuntimeError(f"Model output shape unexpected: {list(logits.shape)}")
                
                raw_logit_val = float(logits[0, class_idx].item())
                raw_prob_val = float(torch.sigmoid(logits[0, class_idx]).item())
                
                # Zero existing gradients
                self.model.zero_grad(set_to_none=True)
                
                # Target class score for backward pass
                score = logits[0, class_idx]
                score.backward(retain_graph=False)

        finally:
            # Guarantee hook removal
            hook_handle.remove()

        if not activations or not gradients:
            raise RuntimeError("Failed to capture activations or gradients during Grad-CAM execution.")

        act = activations[0].detach()   # [1, C, H_feat, W_feat]
        grad = gradients[0].detach()    # [1, C, H_feat, W_feat]

        # Global Average Pooling of gradients to compute channel importance weights alpha_k^c
        # alpha_k^c = (1 / Z) * sum_i sum_j (d y^c / d A_ij^k)
        alpha_weights = grad.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of forward activation maps
        weighted_combination = (alpha_weights * act).sum(dim=1, keepdim=True)  # [1, 1, H_feat, W_feat]

        # Apply Rectified Linear Unit (ReLU) to isolate positive contributions
        cam_tensor = F.relu(weighted_combination)  # [1, 1, H_feat, W_feat]
        raw_cam_2d = cam_tensor.squeeze().cpu().numpy()  # [H_feat, W_feat] (e.g. 7x7)

        # Determine target resolution for final visualization
        if original_image is not None:
            if isinstance(original_image, Image.Image):
                orig_w, orig_h = original_image.size
                orig_np = np.array(original_image.convert("RGB"), dtype=np.uint8)
            elif isinstance(original_image, np.ndarray):
                orig_h, orig_w = original_image.shape[:2]
                orig_np = original_image.copy()
                if orig_np.dtype != np.uint8:
                    orig_np = np.clip(orig_np, 0, 255).astype(np.uint8)
            else:
                orig_w, orig_h = 224, 224
                orig_np = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            orig_w, orig_h = 224, 224
            # Reconstruct un-normalized image from input tensor for display
            unnorm_img = input_tensor.squeeze().cpu().permute(1, 2, 0).numpy()
            unnorm_img = (unnorm_img * np.array(DEFAULT_STD)) + np.array(DEFAULT_MEAN)
            orig_np = np.clip(unnorm_img * 255.0, 0, 255).astype(np.uint8)

        # Safe Normalization
        cam_min = float(raw_cam_2d.min())
        cam_max = float(raw_cam_2d.max())
        cam_mean = float(raw_cam_2d.mean())
        non_zero_ratio = float(np.count_nonzero(raw_cam_2d > 0) / raw_cam_2d.size)

        # Handle edge cases: all-zeros, NaN, Inf, or constant map
        if np.isnan(raw_cam_2d).any() or np.isinf(raw_cam_2d).any():
            norm_cam_2d = np.zeros_like(raw_cam_2d)
        elif cam_max <= 0.0 or (cam_max - cam_min) < 1e-8:
            norm_cam_2d = np.zeros_like(raw_cam_2d)
        else:
            norm_cam_2d = (raw_cam_2d - cam_min) / (cam_max - cam_min + 1e-8)
            norm_cam_2d = np.clip(norm_cam_2d, 0.0, 1.0)

        # Bilinear upsampling to original image dimensions
        # Use cv2.INTER_LINEAR for smooth continuous spatial interpolation
        upsampled_cam = cv2.resize(
            norm_cam_2d.astype(np.float32),
            (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR
        )
        upsampled_cam = np.clip(upsampled_cam, 0.0, 1.0)

        # Apply Colormap
        heatmap_uint8 = np.uint8(255 * upsampled_cam)
        heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Alpha Blending with original radiograph
        # If heatmap is entirely zero, suppress colored overlay to show pure original scan
        if cam_max <= 0.0 or np.all(heatmap_uint8 == 0):
            overlay = orig_np.copy()
        else:
            overlay = cv2.addWeighted(heatmap_rgb, alpha, orig_np, 1.0 - alpha, 0)

        return GradCAMResult(
            target_class_name=class_name,
            target_class_idx=class_idx,
            raw_logit=raw_logit_val,
            raw_probability=raw_prob_val,
            raw_cam=raw_cam_2d,
            normalized_cam=upsampled_cam,
            overlay_image=overlay,
            original_image=orig_np,
            target_layer_name=self.target_layer_name,
            original_size=(orig_w, orig_h),
            cam_min=cam_min,
            cam_max=cam_max,
            cam_mean=cam_mean,
            non_zero_spatial_fraction=non_zero_ratio,
            metadata={
                "activation_shape": list(act.shape),
                "gradient_shape": list(grad.shape),
                "alpha_blend_factor": alpha,
                "colormap": "COLORMAP_JET",
                "device": str(self.device)
            }
        )

    def generate_cam_for_image(
        self,
        image_path_or_pil: Union[Path, str, Image.Image],
        target_class: Union[int, str],
        transform: Optional[Any] = None,
        alpha: float = 0.40
    ) -> GradCAMResult:
        """
        Convenience method to generate Grad-CAM directly from an image path or PIL Image.
        """
        if isinstance(image_path_or_pil, (Path, str)):
            pil_img = safe_load_image(image_path_or_pil)
        elif isinstance(image_path_or_pil, Image.Image):
            pil_img = image_path_or_pil.convert("RGB")
        else:
            raise TypeError(f"Expected image path or PIL.Image, got {type(image_path_or_pil)}")

        if transform is None:
            transform = get_eval_transforms(img_size=224, mean=DEFAULT_MEAN, std=DEFAULT_STD)

        input_tensor = transform(pil_img)
        return self.generate_cam(
            input_tensor=input_tensor,
            target_class=target_class,
            original_image=pil_img,
            alpha=alpha
        )

    def generate_multiclass_cam(
        self,
        input_tensor: torch.Tensor,
        original_image: Optional[Union[np.ndarray, Image.Image]] = None,
        alpha: float = 0.40
    ) -> Dict[str, GradCAMResult]:
        """
        Generates separate Grad-CAM visualizations for all 4 target pathologies.
        """
        results = {}
        for idx, c_name in enumerate(TARGET_CLASSES):
            results[c_name] = self.generate_cam(
                input_tensor=input_tensor,
                target_class=idx,
                original_image=original_image,
                alpha=alpha
            )
        return results

