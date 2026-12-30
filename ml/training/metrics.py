"""
MedVision AI - Phase 3: Objective 12 - Multi-Label Evaluation Metrics
Location: ml/training/metrics.py

Calculates publication-standard multi-label clinical metrics:
- Per-class AUROC (Area Under ROC Curve)
- Per-class AUPRC (Area Under Precision-Recall Curve)
- Macro AUROC & Macro AUPRC
- Per-class Precision, Recall, and F1 Score at decision threshold 0.5
- Confusion Matrix components: TP, FP, TN, FN
"""

from typing import Dict, Any, List, Optional
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

TARGET_CLASSES = ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]

class MultiLabelMetricsCalculator:
    """
    Accumulator and evaluator for multi-label binary predictions.
    """
    def __init__(self, target_classes: Optional[List[str]] = None, threshold: float = 0.5):
        self.target_classes = target_classes or TARGET_CLASSES
        self.num_classes = len(self.target_classes)
        self.threshold = threshold
        self.reset()

    def reset(self):
        """Clears accumulated predictions and targets."""
        self.all_logits = []
        self.all_targets = []

    def update(self, logits: torch.Tensor, targets: torch.Tensor):
        """
        Accumulates batch logits and binary ground truth targets.
        Args:
            logits: Tensor of shape [B, num_classes] (raw unnormalized logits)
            targets: Tensor of shape [B, num_classes] (binary 0 or 1)
        """
        # Detach and move to CPU numpy
        logits_np = logits.detach().cpu().to(torch.float32).numpy()
        targets_np = targets.detach().cpu().to(torch.float32).numpy()

        self.all_logits.append(logits_np)
        self.all_targets.append(targets_np)

    def compute(self) -> Dict[str, Any]:
        """
        Computes all multi-label metrics over all accumulated samples.
        """
        if not self.all_logits:
            return {"error": "No samples accumulated."}

        logits_arr = np.vstack(self.all_logits)
        targets_arr = np.vstack(self.all_targets)

        # Convert raw logits to probabilities via Sigmoid
        probs_arr = 1.0 / (1.0 + np.exp(-np.clip(logits_arr, -50.0, 50.0)))
        preds_binary = (probs_arr >= self.threshold).astype(int)

        metrics = {
            "num_evaluated_samples": int(len(targets_arr)),
            "decision_threshold": self.threshold,
            "classes": {}
        }

        valid_aurocs = []
        valid_auprcs = []

        for i, cls_name in enumerate(self.target_classes):
            y_true = targets_arr[:, i]
            y_score = probs_arr[:, i]
            y_pred = preds_binary[:, i]

            pos_count = int(np.sum(y_true == 1))
            neg_count = int(np.sum(y_true == 0))
            prevalence_pct = round((pos_count / len(y_true)) * 100, 2)

            # AUROC computation
            if len(np.unique(y_true)) < 2:
                # Only one class present in evaluated subset
                auroc = None
                auroc_str = "undefined (only one class present)"
            else:
                try:
                    auroc_val = roc_auc_score(y_true, y_score)
                    auroc = round(float(auroc_val), 4)
                    auroc_str = f"{auroc:.4f}"
                    valid_aurocs.append(auroc_val)
                except Exception as e:
                    auroc = None
                    auroc_str = f"error ({e})"

            # AUPRC computation
            if pos_count == 0:
                auprc = None
                auprc_str = "undefined (0 positive cases)"
            else:
                try:
                    auprc_val = average_precision_score(y_true, y_score)
                    auprc = round(float(auprc_val), 4)
                    auprc_str = f"{auprc:.4f}"
                    valid_auprcs.append(auprc_val)
                except Exception as e:
                    auprc = None
                    auprc_str = f"error ({e})"

            # Precision, Recall, F1 @ threshold
            tp = int(np.sum((y_true == 1) & (y_pred == 1)))
            fp = int(np.sum((y_true == 0) & (y_pred == 1)))
            fn = int(np.sum((y_true == 1) & (y_pred == 0)))
            tn = int(np.sum((y_true == 0) & (y_pred == 0)))

            prec, rec, f1, _ = precision_recall_fscore_support(
                y_true, y_pred, average="binary", zero_division=0
            )

            # Sensitivity = TP / (TP + FN) = Recall
            # Specificity = TN / (TN + FP)
            sensitivity = float(rec)
            specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

            metrics["classes"][cls_name] = {
                "positive_count": pos_count,
                "negative_count": neg_count,
                "prevalence_pct": prevalence_pct,
                "auroc": auroc,
                "auroc_str": auroc_str,
                "auprc": auprc,
                "auprc_str": auprc_str,
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "sensitivity": round(sensitivity, 4),
                "specificity": round(specificity, 4),
                "f1_score": round(float(f1), 4),
                "confusion_matrix": {
                    "tp": tp, "fp": fp, "fn": fn, "tn": tn
                }
            }

        # Macro averages
        macro_auroc = round(float(np.mean(valid_aurocs)), 4) if valid_aurocs else None
        macro_auprc = round(float(np.mean(valid_auprcs)), 4) if valid_auprcs else None
        macro_sens = round(float(np.mean([m["sensitivity"] for m in metrics["classes"].values()])), 4)
        macro_spec = round(float(np.mean([m["specificity"] for m in metrics["classes"].values()])), 4)

        metrics["macro_auroc"] = macro_auroc
        metrics["macro_auprc"] = macro_auprc
        metrics["macro_sensitivity"] = macro_sens
        metrics["macro_specificity"] = macro_spec

        metrics["macro_auroc"] = macro_auroc
        metrics["macro_auprc"] = macro_auprc

        return metrics

if __name__ == "__main__":
    calc = MultiLabelMetricsCalculator()
    # Dummy batch
    dummy_logits = torch.randn(20, 4)
    dummy_targets = torch.randint(0, 2, (20, 4), dtype=torch.float32)
    calc.update(dummy_logits, dummy_targets)
    m = calc.compute()
    print("Computed Metrics:", m)

