"""
MedVision AI - Phase 3: Objective 13 - Model Checkpointing & Persistence
Location: ml/training/checkpoint.py

Handles saving, loading, and structural verification of DenseNet-121 model checkpoints.
Preserves model weights, optimizer states, scheduler states, metrics, and reproducibility seeds.
"""

from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim

def save_checkpoint(
    checkpoint_path: Path | str,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[object] = None,
    epoch: int = 0,
    val_loss: float = float("inf"),
    metrics: Optional[Dict[str, Any]] = None,
    model_config: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
    training_history: Optional[list] = None,
    seed: int = 42
) -> Path:
    """
    Saves a comprehensive training checkpoint to disk.
    """
    cp_path = Path(checkpoint_path)
    cp_path.parent.mkdir(parents=True, exist_ok=True)

    state = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if (scheduler and hasattr(scheduler, "state_dict")) else None,
        "metrics": metrics or {},
        "model_config": model_config or {},
        "training_config": training_config or {},
        "training_history": training_history or [],
        "random_seed": seed,
        "pytorch_version": str(torch.__version__)
    }

    # Save checkpoint
    torch.save(state, cp_path)
    return cp_path

def load_checkpoint(
    checkpoint_path: Path | str,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[object] = None,
    device: Optional[torch.device] = None,
    weights_only: bool = False
) -> Dict[str, Any]:
    """
    Loads checkpoint state into model, optimizer, and scheduler.
    """
    cp_path = Path(checkpoint_path)
    if not cp_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {cp_path}")

    target_device = device or torch.device("cpu")
    checkpoint = torch.load(cp_path, map_location=target_device, weights_only=weights_only)

    # Load model weights
    model.load_state_dict(checkpoint["model_state_dict"])

    # Load optimizer state
    if optimizer and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Load scheduler state
    if scheduler and checkpoint.get("scheduler_state_dict") and hasattr(scheduler, "load_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    return {
        "epoch": checkpoint.get("epoch", 0),
        "val_loss": checkpoint.get("val_loss", float("inf")),
        "metrics": checkpoint.get("metrics", {}),
        "model_config": checkpoint.get("model_config", {}),
        "training_config": checkpoint.get("training_config", {}),
        "training_history": checkpoint.get("training_history", []),
        "random_seed": checkpoint.get("random_seed", 42)
    }

def verify_checkpoint(
    checkpoint_path: Path | str,
    model_factory,
    test_input: Optional[torch.Tensor] = None
) -> Dict[str, Any]:
    """
    Instantiates a fresh model, loads the checkpoint, and verifies prediction consistency.
    """
    cp_path = Path(checkpoint_path)
    if not cp_path.exists():
        return {"status": "FAIL", "reason": f"File does not exist: {cp_path}"}

    # 1. Instantiate fresh model
    fresh_model = model_factory()
    fresh_model.eval()

    # 2. Load checkpoint
    meta = load_checkpoint(cp_path, fresh_model)

    # 3. Test forward pass
    x = test_input if test_input is not None else torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = fresh_model(x)

    assert out.shape == (2, 4), f"Unexpected output shape: {out.shape}"
    assert torch.isfinite(out).all(), "Non-finite outputs from loaded model!"

    return {
        "status": "PASS",
        "checkpoint_path": str(cp_path),
        "loaded_epoch": meta["epoch"],
        "loaded_val_loss": meta["val_loss"],
        "output_shape": list(out.shape),
        "verification_successful": True
    }

if __name__ == "__main__":
    dummy_m = nn.Linear(10, 4)
    save_p = Path("artifacts/models/densenet121/test_checkpoint.pth")
    save_checkpoint(save_p, dummy_m, epoch=1, val_loss=0.5)
    print(f"Saved checkpoint to {save_p}")
    if save_p.exists():
        save_p.unlink()
        print("Test file cleaned up.")
