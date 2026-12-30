"""
MedVision AI - Phase 3: Objective 9 - Optimizer Factory
Location: ml/training/optimizer.py

Constructs the baseline AdamW optimizer with configurable learning rate and weight decay.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim

def build_optimizer(
    model: nn.Module,
    optimizer_name: str = "AdamW",
    lr: float = 0.0001,
    weight_decay: float = 0.0001,
    betas: tuple = (0.9, 0.999),
    eps: float = 1e-8
) -> optim.Optimizer:
    """
    Constructs the optimizer for DenseNet-121 training.
    """
    params = [p for p in model.parameters() if p.requires_grad]

    if optimizer_name.lower() == "adamw":
        optimizer = optim.AdamW(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps
        )
    elif optimizer_name.lower() == "adam":
        optimizer = optim.Adam(
            params,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps
        )
    elif optimizer_name.lower() == "sgd":
        optimizer = optim.SGD(
            params,
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
            nesterov=True
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    return optimizer

def get_optimizer_config(optimizer: optim.Optimizer) -> Dict[str, Any]:
    """
    Returns summary parameters of the configured optimizer.
    """
    param_group = optimizer.param_groups[0]
    return {
        "optimizer_type": type(optimizer).__name__,
        "learning_rate": param_group["lr"],
        "weight_decay": param_group.get("weight_decay", 0.0),
        "total_param_groups": len(optimizer.param_groups)
    }

if __name__ == "__main__":
    dummy_model = nn.Linear(10, 4)
    opt = build_optimizer(dummy_model, lr=1e-4)
    print("Optimizer config:", get_optimizer_config(opt))

