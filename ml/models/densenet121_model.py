"""
MedVision AI - Phase 3: Objective 2 - DenseNet-121 Multi-Label Model Architecture
Location: ml/models/densenet121_model.py

Implements DenseNet-121 initialized strictly from scratch (weights=None) for
4-class multi-label thoracic pathology classification:
1. Cardiomegaly
2. Effusion
3. Pneumonia
4. Pneumothorax

Mandatory rules:
- No ImageNet pretrained weights.
- No pretrained checkpoints.
- Linear head: Linear(1024, 4) producing raw unnormalized logits.
- Zero Sigmoid activation in forward pass (BCEWithLogitsLoss numerical stability).
"""

import sys
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torchvision.models as models

TARGET_CLASSES = ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]
NUM_CLASSES = 4

class DenseNet121MultiLabel(nn.Module):
    """
    DenseNet-121 architecture adapted for multi-label thoracic disease classification.
    Constructed strictly from scratch without ImageNet pretraining.
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = False,
        dropout_rate: float = 0.0,
        seed: Optional[int] = 42
    ):
        super().__init__()

        if pretrained:
            raise ValueError(
                "MANDATORY RULE VIOLATION: Pretrained weights are strictly forbidden in Phase 3. "
                "DenseNet-121 must be trained from scratch (weights=None)."
            )

        if seed is not None:
            torch.manual_seed(seed)

        # 1. Instantiate torchvision DenseNet-121 with randomly initialized weights
        self.densenet = models.densenet121(weights=None)

        # 2. Extract feature dimension
        in_features = self.densenet.classifier.in_features  # 1024

        # 3. Replace classifier with custom 4-output classification head
        if dropout_rate > 0.0:
            self.densenet.classifier = nn.Sequential(
                nn.Dropout(p=dropout_rate),
                nn.Linear(in_features, num_classes)
            )
            # Initialize the linear layer
            nn.init.kaiming_normal_(self.densenet.classifier[1].weight, mode="fan_out", nonlinearity="relu")
            nn.init.constant_(self.densenet.classifier[1].bias, 0.0)
        else:
            self.densenet.classifier = nn.Linear(in_features, num_classes)
            # Standard Kaiming initialization for linear layer
            nn.init.kaiming_normal_(self.densenet.classifier.weight, mode="fan_out", nonlinearity="relu")
            nn.init.constant_(self.densenet.classifier.bias, 0.0)

        self.num_classes = num_classes
        self.target_classes = TARGET_CLASSES[:num_classes]
        self.dropout_rate = dropout_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape [batch_size, 3, 224, 224]
        Returns:
            Raw unnormalized logits of shape [batch_size, num_classes]
            (No Sigmoid applied here; use BCEWithLogitsLoss during training).
        """
        return self.densenet(x)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts convolutional feature maps before global pooling (used in Phase 6 Grad-CAM).
        """
        features = self.densenet.features(x)
        out = nn.functional.relu(features, inplace=True)
        return out

def build_densenet121(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    dropout_rate: float = 0.0,
    seed: Optional[int] = 42
) -> DenseNet121MultiLabel:
    """
    Factory function to construct the MedVision DenseNet-121 model.
    """
    return DenseNet121MultiLabel(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
        seed=seed
    )

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Returns (total_parameters, trainable_parameters).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def verify_model_architecture(model: nn.Module, batch_size: int = 2) -> Dict[str, Any]:
    """
    Executes dummy forward and backward passes to verify structural and gradient integrity.
    """
    device = next(model.parameters()).device
    dummy_input = torch.randn(batch_size, 3, 224, 224, device=device)
    dummy_targets = torch.randint(0, 2, (batch_size, NUM_CLASSES), dtype=torch.float32, device=device)

    model.train()
    # Forward pass
    outputs = model(dummy_input)
    assert outputs.shape == (batch_size, NUM_CLASSES), f"Shape mismatch: {outputs.shape}"

    # Loss computation & backward pass
    criterion = nn.BCEWithLogitsLoss()
    loss = criterion(outputs, dummy_targets)
    assert torch.isfinite(loss), "Non-finite loss encountered!"

    loss.backward()

    # Verify gradients
    has_gradients = all(p.grad is not None for p in model.parameters() if p.requires_grad)
    finite_gradients = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad and p.grad is not None)

    total_params, trainable_params = count_parameters(model)

    return {
        "status": "PASS" if (has_gradients and finite_gradients) else "FAIL",
        "input_shape": list(dummy_input.shape),
        "output_shape": list(outputs.shape),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "loss_value": float(loss.item()),
        "has_gradients": bool(has_gradients),
        "finite_gradients": bool(finite_gradients)
    }

if __name__ == "__main__":
    print("Testing DenseNet-121 from scratch construction...")
    model = build_densenet121(num_classes=4, pretrained=False, seed=42)
    tot, trn = count_parameters(model)
    print(f"Total Parameters: {tot:,} | Trainable: {trn:,}")
    verif = verify_model_architecture(model, batch_size=2)
    print("Verification results:", verif)

