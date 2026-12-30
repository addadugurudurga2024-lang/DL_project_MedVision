"""
MedVision AI - Phase 2: Objective 7 - Multi-Label Imbalance Analysis & Sampling Strategies
Location: ml/data/sampling.py

Analyzes multi-label class imbalance across train, validation, and test sets,
and evaluates strategies to handle class imbalance:
1. Standard Shuffled Sampling (Default Baseline).
2. Per-Class Positive Weighting (pos_weight for BCEWithLogitsLoss).
3. Multi-Label Sample Weighting for WeightedRandomSampler (Optional Experiment).
4. Strictly computed from TRAINING DATA ONLY (Zero leakage into Val/Test).
5. Exports comprehensive analysis to artifacts/dataset_analysis/phase_2/imbalance_sampling_analysis.json.
"""

import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

TARGET_DISEASES = ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]
OUTPUT_JSON = Path("artifacts/dataset_analysis/phase_2/imbalance_sampling_analysis.json")

def compute_positive_class_weights(train_df_or_path: Path | str | pd.DataFrame) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes per-class positive weights (pos_weight) for BCEWithLogitsLoss strictly from training data:
    pos_weight[c] = (num_negative_samples[c]) / (num_positive_samples[c])

    When used in BCEWithLogitsLoss(pos_weight=weights), this scales positive errors
    to counterbalance low class prevalence during gradient updates.
    """
    if isinstance(train_df_or_path, (str, Path)):
        df_train = pd.read_csv(train_df_or_path)
    else:
        df_train = train_df_or_path

    total_samples = len(df_train)
    weights_dict = {}
    weights_list = []

    for disease in TARGET_DISEASES:
        pos_count = int(df_train[disease].sum())
        neg_count = total_samples - pos_count
        if pos_count == 0:
            raise ValueError(f"Zero positive instances of {disease} in training set!")
        weight = float(neg_count / pos_count)
        weights_dict[disease] = round(weight, 4)
        weights_list.append(weight)

    pos_weights_tensor = torch.tensor(weights_list, dtype=torch.float32)
    return pos_weights_tensor, weights_dict

def compute_sample_weights_for_sampler(
    train_df_or_path: Path | str | pd.DataFrame,
    no_finding_weight: float = 0.25
) -> Tuple[torch.Tensor, WeightedRandomSampler]:
    """
    Computes per-sample weights strictly from training data for PyTorch WeightedRandomSampler.

    In multi-label chest radiography, an image can exhibit multiple pathologies or none.
    The sample weight is computed as the maximum inverse class frequency among its positive findings:
    W_i = max_{c in positive findings} (N_total / N_pos_c)
    If an image has no target findings, it receives a smaller baseline weight (no_finding_weight).

    Returns:
        (sample_weights_tensor, weighted_random_sampler)
    """
    if isinstance(train_df_or_path, (str, Path)):
        df_train = pd.read_csv(train_df_or_path)
    else:
        df_train = train_df_or_path

    total_samples = len(df_train)
    # Calculate inverse frequency per class
    inv_freq = {}
    for disease in TARGET_DISEASES:
        pos_count = df_train[disease].sum()
        inv_freq[disease] = total_samples / (pos_count if pos_count > 0 else 1)

    sample_weights = np.zeros(total_samples, dtype=np.float32)

    for idx, row in df_train.iterrows():
        pos_diseases = [d for d in TARGET_DISEASES if row[d] == 1]
        if pos_diseases:
            # Assign weight of the rarest disease present in the radiograph
            sample_weights[idx] = max(inv_freq[d] for d in pos_diseases)
        else:
            # Baseline weight for non-target/healthy scans to prevent total dominance
            sample_weights[idx] = no_finding_weight

    # Normalize weights so mean is 1.0
    sample_weights /= np.mean(sample_weights)
    weights_tensor = torch.from_numpy(sample_weights).to(torch.double)

    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=len(weights_tensor),
        replacement=True
    )

    return weights_tensor, sampler

def analyze_and_export_imbalance_report(
    train_csv: Path | str,
    val_csv: Path | str,
    test_csv: Path | str,
    output_path: Path | str = OUTPUT_JSON
) -> Dict[str, Any]:
    """
    Full analysis across train, val, test splits with loss weights and sampler recommendations.
    """
    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)
    df_test = pd.read_csv(test_csv)

    print("=" * 80)
    print("MEDVISION AI: MULTI-LABEL CLASS IMBALANCE & SAMPLING STRATEGY ANALYSIS")
    print("=" * 80)

    # 1. Multi-label Class Imbalance Ratios
    imbalance_ratios = {}
    for disease in TARGET_DISEASES:
        tr_pos = int(df_train[disease].sum())
        tr_total = len(df_train)
        ratio = round((tr_total - tr_pos) / tr_pos, 2)
        imbalance_ratios[disease] = {
            "train_positive_count": tr_pos,
            "train_prevalence_pct": round((tr_pos / tr_total) * 100, 2),
            "negative_to_positive_ratio": f"{ratio} : 1",
            "val_positive_count": int(df_val[disease].sum()),
            "val_prevalence_pct": round((int(df_val[disease].sum()) / len(df_val)) * 100, 2),
            "test_positive_count": int(df_test[disease].sum()),
            "test_prevalence_pct": round((int(df_test[disease].sum()) / len(df_test)) * 100, 2)
        }
        print(f"  - {disease:<15}: Neg/Pos Ratio = {ratio:>6.1f}:1 | Train: {imbalance_ratios[disease]['train_prevalence_pct']}% | Val: {imbalance_ratios[disease]['val_prevalence_pct']}% | Test: {imbalance_ratios[disease]['test_prevalence_pct']}%")

    # 2. Compute Loss Function Positive Weights (Training Data ONLY)
    pos_weights_tensor, pos_weights_dict = compute_positive_class_weights(df_train)
    print("\nRecommended Loss Function Weights (for BCEWithLogitsLoss strictly on Train Split):")
    for d, w in pos_weights_dict.items():
        print(f"  - pos_weight[{d:<15}]: {w:.4f}")

    # 3. Compute WeightedRandomSampler Sample Weights (Training Data ONLY)
    sample_weights_tensor, _ = compute_sample_weights_for_sampler(df_train)
    min_w = float(sample_weights_tensor.min())
    max_w = float(sample_weights_tensor.max())
    mean_w = float(sample_weights_tensor.mean())
    print(f"\nWeightedRandomSampler Weights (Train Split Only):")
    print(f"  - Min Weight: {min_w:.4f} | Max Weight: {max_w:.4f} | Mean Weight: {mean_w:.4f}")

    # 4. Strategy Documentation & Trade-offs
    strategy_evaluation = {
        "strategy_1_standard_shuffle": {
            "name": "Standard Shuffled DataLoader (Default)",
            "is_default": True,
            "description": "Each training epoch traverses every training image exactly once in random order.",
            "advantages": [
                "Zero risk of repeatedly overfitting on rare patient samples.",
                "Maintains true empirical data distribution.",
                "Stable loss convergence when combined with loss function positive class weighting."
            ],
            "limitations": [
                "Batches may occasionally contain zero positive samples of very rare classes (Pneumonia ~1.0%)."
            ]
        },
        "strategy_2_loss_positive_weighting": {
            "name": "BCEWithLogitsLoss with pos_weight",
            "is_default": True,
            "description": "Scales the positive term in binary cross entropy by pos_weight = N_neg / N_pos.",
            "calculated_weights": pos_weights_dict,
            "advantages": [
                "Directly penalizes false negatives on rare conditions without resampling images.",
                "Mathematically well-founded for multi-label binary tasks.",
                "Does not duplicate image I/O or increase epoch duration."
            ],
            "limitations": [
                "Requires tuning if model predicts high false positive rates."
            ]
        },
        "strategy_3_weighted_random_sampler": {
            "name": "WeightedRandomSampler (Optional Experiment)",
            "is_default": False,
            "description": "Samples training radiographs with replacement proportional to inverse class rarity.",
            "advantages": [
                "Ensures rare pathologies (Pneumonia, Cardiomegaly) appear frequently in every mini-batch."
            ],
            "limitations": [
                "Repeatedly samples the exact same rare scans, risking severe overfitting on individual patient anatomy.",
                "Distorts empirical multi-label co-occurrence relationships.",
                "Not recommended as initial default; reserved for ablation studies."
            ]
        }
    }

    report = {
        "summary": "Multi-label class imbalance analysis and sampling strategies strictly derived from training split.",
        "target_diseases": TARGET_DISEASES,
        "class_imbalance_metrics": imbalance_ratios,
        "loss_pos_weights_train_only": pos_weights_dict,
        "sample_weight_statistics": {
            "min": round(min_w, 4),
            "max": round(max_w, 4),
            "mean": round(mean_w, 4)
        },
        "strategies_evaluated": strategy_evaluation
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n[SAVED] Imbalance Analysis JSON: {out_p}")
    print("=" * 80)
    print("OBJECTIVE 7: MULTI-LABEL IMBALANCE & SAMPLING STRATEGY COMPLETED!")
    print("=" * 80)

    return report

if __name__ == "__main__":
    train_csv = Path("artifacts/splits/train.csv")
    val_csv = Path("artifacts/splits/validation.csv")
    test_csv = Path("artifacts/splits/test.csv")

    if train_csv.exists() and val_csv.exists() and test_csv.exists():
        analyze_and_export_imbalance_report(train_csv, val_csv, test_csv)
    else:
        print("Please run create_splits.py first.")
