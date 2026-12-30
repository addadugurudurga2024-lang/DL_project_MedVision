"""
MedVision AI - Phase 3: Objective 14 - Early Stopping
Location: ml/training/early_stopping.py

Monitors validation loss to halt training when performance stops improving,
preventing overfitting and conserving CPU compute.
"""

from typing import Optional

class EarlyStopping:
    """
    Early stopping handler monitoring a validation metric (typically validation loss).
    """
    def __init__(
        self,
        patience: int = 3,
        min_delta: float = 0.0001,
        mode: str = "min",
        verbose: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        self.best_loss = float("inf") if mode == "min" else float("-inf")

    def step(self, current_metric: float) -> bool:
        """
        Updates early stopping state with the current metric.
        Returns True if the current metric is an improvement, False otherwise.
        """
        if self.mode == "min":
            score = -current_metric
            improved = (self.best_score is None) or (score > self.best_score + self.min_delta)
        else:
            score = current_metric
            improved = (self.best_score is None) or (score > self.best_score + self.min_delta)

        if improved:
            self.best_score = score
            self.best_loss = current_metric
            self.counter = 0
            return True
        else:
            self.counter += 1
            if self.verbose:
                print(f"[EARLY STOPPING] No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.early_stop = True
            return False

    def state_dict(self) -> dict:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "counter": self.counter,
            "best_score": self.best_score,
            "best_loss": self.best_loss,
            "early_stop": self.early_stop
        }

    def load_state_dict(self, state: dict):
        self.patience = state["patience"]
        self.min_delta = state["min_delta"]
        self.mode = state["mode"]
        self.counter = state["counter"]
        self.best_score = state["best_score"]
        self.best_loss = state["best_loss"]
        self.early_stop = state["early_stop"]

if __name__ == "__main__":
    es = EarlyStopping(patience=2, min_delta=0.01)
    print("Epoch 1 (loss 1.0):", es.step(1.0))
    print("Epoch 2 (loss 0.95):", es.step(0.95))
    print("Epoch 3 (loss 0.955):", es.step(0.955))
    print("Epoch 4 (loss 0.96):", es.step(0.96), "Stop triggered:", es.early_stop)

