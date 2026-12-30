"""
MedVision AI - Phase 3: Objective 9 - Learning Rate Scheduler
Location: ml/training/scheduler.py

Constructs the ReduceLROnPlateau scheduler to decay learning rate when validation loss plateaus.
"""

from typing import Dict, Any, Optional
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR, StepLR

def build_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = "ReduceLROnPlateau",
    mode: str = "min",
    factor: float = 0.5,
    patience: int = 2,
    min_lr: float = 1e-6,
    verbose: bool = True
) -> Optional[object]:
    """
    Constructs the learning rate scheduler.
    """
    name_lower = scheduler_name.lower()

    if name_lower == "reducelronplateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            min_lr=min_lr
        )
    elif name_lower == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=10, eta_min=min_lr)
    elif name_lower == "none":
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    return scheduler

def step_scheduler(scheduler: Optional[object], metric_value: Optional[float] = None) -> float:
    """
    Steps the scheduler safely based on its type and returns the current learning rate.
    """
    if scheduler is None:
        return 0.0

    if isinstance(scheduler, ReduceLROnPlateau):
        if metric_value is None:
            raise ValueError("ReduceLROnPlateau requires validation metric value to step.")
        scheduler.step(metric_value)
    else:
        scheduler.step()

    current_lr = scheduler.optimizer.param_groups[0]["lr"]
    return current_lr

if __name__ == "__main__":
    dummy_opt = optim.AdamW([torch.nn.Parameter(torch.randn(2, 2))], lr=1e-4)
    sched = build_scheduler(dummy_opt, patience=1)
    print("Scheduler built:", sched)
    lr1 = step_scheduler(sched, 1.0)
    print("Stepped LR:", lr1)

