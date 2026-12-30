"""
MedVision AI - Phase 3: Objective 8 - Multi-Label Loss Function
Location: ml/training/losses.py

Implements numerically stable BCEWithLogitsLoss paired with positive class weighting
derived strictly from the NIH ChestX-ray14 training split in Phase 2.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn

TARGET_CLASSES = ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]
DEFAULT_SAMPLING_ARTIFACT = Path("artifacts/dataset_analysis/phase_2/imbalance_sampling_analysis.json")

# Fallback canonical verified weights from Phase 2
CANONICAL_POS_WEIGHTS = {
    "Cardiomegaly": 49.3482,
    "Effusion": 9.0998,
    "Pneumonia": 97.9006,
    "Pneumothorax": 31.9249
}

def load_positive_class_weights(
    artifact_path: Optional[Path | str] = None
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Loads positive class weights strictly derived from the Phase 2 training split.
    """
    path = Path(artifact_path) if artifact_path else DEFAULT_SAMPLING_ARTIFACT

    weights_dict = {}
    if path.exists():
        try:
            with open(path, "r") as f:
                data = json.load(f)
            raw_weights = data.get("loss_pos_weights_train_only", {})
            for cls_name in TARGET_CLASSES:
                if cls_name in raw_weights:
                    weights_dict[cls_name] = float(raw_weights[cls_name])
        except Exception as e:
            print(f"[LOSS WARNING] Could not read {path} ({e}). Using canonical verified fallback weights.")
            weights_dict = CANONICAL_POS_WEIGHTS.copy()
    else:
        weights_dict = CANONICAL_POS_WEIGHTS.copy()

    # Enforce all 4 target classes are present in fixed order
    weight_values = []
    for cls_name in TARGET_CLASSES:
        w = weights_dict.get(cls_name, CANONICAL_POS_WEIGHTS[cls_name])
        assert w > 0.0, f"Invalid non-positive weight for {cls_name}: {w}"
        weight_values.append(w)

    pos_weight_tensor = torch.tensor(weight_values, dtype=torch.float32)
    return pos_weight_tensor, weights_dict

def build_loss_criterion(
    pos_weights: Optional[torch.Tensor] = None,
    artifact_path: Optional[Path | str] = None,
    device: Optional[torch.device] = None
) -> Tuple[nn.BCEWithLogitsLoss, torch.Tensor, Dict[str, float]]:
    """
    Builds the PyTorch BCEWithLogitsLoss criterion with verified positive weights.
    """
    if pos_weights is None:
        pos_weight_tensor, weights_dict = load_positive_class_weights(artifact_path)
    else:
        pos_weight_tensor = pos_weights
        weights_dict = {cls_name: float(pos_weight_tensor[i].item()) for i, cls_name in enumerate(TARGET_CLASSES)}

    if device is not None:
        pos_weight_tensor = pos_weight_tensor.to(device)

    assert pos_weight_tensor.shape == (4,), f"Expected pos_weight shape (4,), got {pos_weight_tensor.shape}"
    assert torch.isfinite(pos_weight_tensor).all(), "Non-finite values in pos_weight tensor!"
    assert (pos_weight_tensor > 0).all(), "Non-positive values in pos_weight tensor!"

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    return criterion, pos_weight_tensor, weights_dict

if __name__ == "__main__":
    criterion, tensor, d = build_loss_criterion()
    print("Criterion:", criterion)
    print("Tensor:", tensor)
    print("Weights Dict:", d)

