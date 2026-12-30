"""
MedVision AI - Phase 2: Objective 3 - Patient-Level Train / Validation / Test Splitting
Location: ml/data/create_splits.py

Executes patient-level multi-label stratified splitting:
1. Preserves official NIH test set (25,596 images from 2,797 patients).
2. Aggregates multi-label target profiles across patients in the official train/val pool (28,008 patients).
3. Applies MultilabelStratifiedShuffleSplit (90% train / 10% validation patients, seed 42).
4. Assigns complete patients (and all their respective images) to exactly one split.
5. Performs rigorous automated leakage checks (zero patient and zero image leakage).
6. Exports split CSVs, patient assignment mappings, and comprehensive split_summary.json.
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

PROCESSED_META_CSV = Path("artifacts/dataset_analysis/phase_2/processed_metadata.csv")
OUTPUT_SPLITS_DIR = Path("artifacts/splits")

TARGET_DISEASES = ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]
ALL_14_DISEASES = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Effusion",
    "Emphysema", "Fibrosis", "Hernia", "Infiltration", "Mass",
    "Nodule", "Pleural_Thickening", "Pneumonia", "Pneumothorax"
]

RANDOM_SEED = 42

def create_patient_level_splits():
    print("=" * 80)
    print("MEDVISION AI: PATIENT-LEVEL MULTI-LABEL STRATIFIED SPLITTING")
    print(f"Target Pathologies: {TARGET_DISEASES}")
    print(f"Random Seed:        {RANDOM_SEED}")
    print("=" * 80)

    OUTPUT_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if not PROCESSED_META_CSV.exists():
        raise FileNotFoundError(f"Processed metadata not found: {PROCESSED_META_CSV}. Run metadata_processor.py first.")

    print(f"Loading processed metadata from {PROCESSED_META_CSV}...")
    df_all = pd.read_csv(PROCESSED_META_CSV)
    print(f"Loaded {len(df_all):,} records.")

    # -------------------------------------------------------------
    # 1. Separate Official Test Set
    # -------------------------------------------------------------
    print("\n[STEP 1] Preserving Official Test Set (test_list.txt)...")
    df_test = df_all[df_all["official_split"] == "TEST"].copy().reset_index(drop=True)
    df_train_val = df_all[df_all["official_split"] == "TRAIN_VAL"].copy().reset_index(drop=True)

    test_images_count = len(df_test)
    test_patients = set(df_test["patient_id"].unique())
    train_val_patients = set(df_train_val["patient_id"].unique())

    print(f"  - Official Test images     : {test_images_count:,}")
    print(f"  - Official Test patients   : {len(test_patients):,}")
    print(f"  - Official Train/Val images: {len(df_train_val):,}")
    print(f"  - Official Train/Val patients: {len(train_val_patients):,}")

    # Official Test Leakage Pre-check
    test_leak = test_patients.intersection(train_val_patients)
    if len(test_leak) > 0:
        raise RuntimeError(f"FATAL: Official test set has {len(test_leak)} overlapping patients with train/val pool!")
    print("  - Official Test Patient Isolation: 100% verified (0 patient overlap).")

    # -------------------------------------------------------------
    # 2. Patient-Level Multi-Label Stratification for Train/Val
    # -------------------------------------------------------------
    print("\n[STEP 2] Aggregating Patient-Level Multi-Label Profiles...")
    # Group train/val by patient_id and aggregate max of each target disease
    # If a patient has even one positive scan for a disease, the patient is flagged as positive
    patient_df = df_train_val.groupby("patient_id")[TARGET_DISEASES].max().reset_index()
    
    # Also add a 'No_Target' binary indicator to balance non-diseased patients
    patient_df["No_Target"] = (patient_df[TARGET_DISEASES].sum(axis=1) == 0).astype(int)

    strat_cols = TARGET_DISEASES + ["No_Target"]
    X_patients = patient_df["patient_id"].values
    Y_patients = patient_df[strat_cols].values

    print(f"  - Train/Val patient count for stratification: {len(patient_df):,}")
    print(f"  - Patient-level positive targets in pool:")
    for col in TARGET_DISEASES:
        print(f"    * {col:<15}: {patient_df[col].sum():>5,} patients ({patient_df[col].sum()/len(patient_df)*100:.2f}%)")
    print(f"    * No Target Diseases: {patient_df['No_Target'].sum():>5,} patients ({patient_df['No_Target'].sum()/len(patient_df)*100:.2f}%)")

    print("\n[STEP 3] Executing Iterative Multi-Label Stratification (90% Train / 10% Val)...")
    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_SEED)
    train_idx, val_idx = next(msss.split(X_patients, Y_patients))

    train_patients_set = set(X_patients[train_idx])
    val_patients_set = set(X_patients[val_idx])

    print(f"  - Assigned Training Patients  : {len(train_patients_set):,} ({len(train_patients_set)/len(patient_df)*100:.2f}%)")
    print(f"  - Assigned Validation Patients: {len(val_patients_set):,} ({len(val_patients_set)/len(patient_df)*100:.2f}%)")

    # -------------------------------------------------------------
    # 3. Map Patient Assignments Back to Images
    # -------------------------------------------------------------
    print("\n[STEP 4] Mapping Patient Assignments to Image Splits...")
    df_train = df_train_val[df_train_val["patient_id"].isin(train_patients_set)].copy().reset_index(drop=True)
    df_val = df_train_val[df_train_val["patient_id"].isin(val_patients_set)].copy().reset_index(drop=True)

    df_train["split"] = "train"
    df_val["split"] = "validation"
    df_test["split"] = "test"

    print(f"  - Training Images   : {len(df_train):,} ({len(df_train)/len(df_all)*100:.2f}%)")
    print(f"  - Validation Images : {len(df_val):,} ({len(df_val)/len(df_all)*100:.2f}%)")
    print(f"  - Testing Images    : {len(df_test):,} ({len(df_test)/len(df_all)*100:.2f}%)")
    print(f"  - Total Split Sum   : {len(df_train) + len(df_val) + len(df_test):,}")

    # -------------------------------------------------------------
    # 4. Rigorous Leakage & Integrity Validation (ASSERTIONS)
    # -------------------------------------------------------------
    print("\n[STEP 5] Performing Comprehensive Leakage & Integrity Verification...")
    train_pts = set(df_train["patient_id"].unique())
    val_pts = set(df_val["patient_id"].unique())
    test_pts = set(df_test["patient_id"].unique())

    train_imgs = set(df_train["image_filename"])
    val_imgs = set(df_val["image_filename"])
    test_imgs = set(df_test["image_filename"])

    # 1. Patient exclusivity
    leak_train_val_pt = train_pts.intersection(val_pts)
    leak_train_test_pt = train_pts.intersection(test_pts)
    leak_val_test_pt = val_pts.intersection(test_pts)

    assert len(leak_train_val_pt) == 0, f"LEAKAGE DETECTED: {len(leak_train_val_pt)} patients overlap between train and val!"
    assert len(leak_train_test_pt) == 0, f"LEAKAGE DETECTED: {len(leak_train_test_pt)} patients overlap between train and test!"
    assert len(leak_val_test_pt) == 0, f"LEAKAGE DETECTED: {len(leak_val_test_pt)} patients overlap between val and test!"

    # 2. Image exclusivity
    leak_train_val_img = train_imgs.intersection(val_imgs)
    leak_train_test_img = train_imgs.intersection(test_imgs)
    leak_val_test_img = val_imgs.intersection(test_imgs)

    assert len(leak_train_val_img) == 0, f"DUPLICATE IMAGES: {len(leak_train_val_img)} images overlap between train and val!"
    assert len(leak_train_test_img) == 0, f"DUPLICATE IMAGES: {len(leak_train_test_img)} images overlap between train and test!"
    assert len(leak_val_test_img) == 0, f"DUPLICATE IMAGES: {len(leak_val_test_img)} images overlap between val and test!"

    # 3. Exact 112,120 completeness
    total_assigned_imgs = len(train_imgs) + len(val_imgs) + len(test_imgs)
    assert total_assigned_imgs == 112120, f"MISMATCH: Total assigned images ({total_assigned_imgs}) != 112,120!"

    total_assigned_pts = len(train_pts) + len(val_pts) + len(test_pts)
    assert total_assigned_pts == 30805, f"MISMATCH: Total assigned patients ({total_assigned_pts}) != 30,805!"

    # 4. Test set preservation
    assert len(df_test) == 25596, f"TEST SET ALTERED: Expected 25,596 test images, found {len(df_test)}!"
    assert len(test_pts) == 2797, f"TEST SET ALTERED: Expected 2,797 test patients, found {len(test_pts)}!"

    print("  [PASS] Assertion 1: Patient exclusivity across all 3 splits verified (0 patient overlap).")
    print("  [PASS] Assertion 2: Image exclusivity across all 3 splits verified (0 image overlap).")
    print("  [PASS] Assertion 3: Exactly 112,120 images assigned across 30,805 patients.")
    print("  [PASS] Assertion 4: Official Test Set 100% preserved (25,596 images from 2,797 patients).")

    # -------------------------------------------------------------
    # 5. Calculate Comprehensive Split Statistics
    # -------------------------------------------------------------
    print("\n[STEP 6] Calculating Multi-Label Disease Statistics Across Splits...")

    def get_split_stats(df_split, split_name):
        n_imgs = len(df_split)
        n_pts = df_split["patient_id"].nunique()
        stats = {
            "image_count": n_imgs,
            "image_percentage": round((n_imgs / len(df_all)) * 100, 2),
            "patient_count": n_pts,
            "patient_percentage": round((n_pts / len(patient_df.patient_id.unique() if split_name != 'test' else test_pts)) * 100, 2),
            "average_images_per_patient": round(n_imgs / n_pts, 2),
            "target_disease_stats": {},
            "no_target_count": int((df_split["target_count"] == 0).sum()),
            "no_target_pct": round((df_split["target_count"] == 0).sum() / n_imgs * 100, 2),
            "single_target_count": int((df_split["target_count"] == 1).sum()),
            "single_target_pct": round((df_split["target_count"] == 1).sum() / n_imgs * 100, 2),
            "multi_target_count": int((df_split["target_count"] >= 2).sum()),
            "multi_target_pct": round((df_split["target_count"] >= 2).sum() / n_imgs * 100, 2),
            "all_14_pathologies_counts": {d: int(df_split[d].sum()) for d in ALL_14_DISEASES}
        }
        for d in TARGET_DISEASES:
            c = int(df_split[d].sum())
            pt_c = int(df_split[df_split[d] == 1]["patient_id"].nunique())
            stats["target_disease_stats"][d] = {
                "positive_scans": c,
                "scan_percentage": round((c / n_imgs) * 100, 2),
                "positive_patients": pt_c,
                "patient_percentage": round((pt_c / n_pts) * 100, 2)
            }
        return stats

    train_stats = get_split_stats(df_train, "train")
    val_stats = get_split_stats(df_val, "val")
    test_stats = get_split_stats(df_test, "test")

    print("\nTarget Class Prevalence Comparison (Train vs Val vs Test):")
    print(f"{'Disease':<16} | {'Train Scans (%)':<18} | {'Val Scans (%)':<18} | {'Test Scans (%)':<18}")
    print("-" * 75)
    for d in TARGET_DISEASES:
        tr_s = f"{train_stats['target_disease_stats'][d]['positive_scans']:,} ({train_stats['target_disease_stats'][d]['scan_percentage']}%)"
        va_s = f"{val_stats['target_disease_stats'][d]['positive_scans']:,} ({val_stats['target_disease_stats'][d]['scan_percentage']}%)"
        te_s = f"{test_stats['target_disease_stats'][d]['positive_scans']:,} ({test_stats['target_disease_stats'][d]['scan_percentage']}%)"
        print(f"{d:<16} | {tr_s:<18} | {va_s:<18} | {te_s:<18}")

    # -------------------------------------------------------------
    # 6. Export Split CSVs, Patient Mapping & Summary JSON
    # -------------------------------------------------------------
    print("\n[STEP 7] Exporting Split Artifacts...")

    train_csv_path = OUTPUT_SPLITS_DIR / "train.csv"
    val_csv_path = OUTPUT_SPLITS_DIR / "validation.csv"
    test_csv_path = OUTPUT_SPLITS_DIR / "test.csv"
    patient_map_path = OUTPUT_SPLITS_DIR / "patient_assignments.csv"
    summary_json_path = OUTPUT_SPLITS_DIR / "split_summary.json"

    df_train.to_csv(train_csv_path, index=False)
    df_val.to_csv(val_csv_path, index=False)
    df_test.to_csv(test_csv_path, index=False)

    # Patient assignments table (vectorized count)
    train_counts = df_train["patient_id"].value_counts().to_dict()
    val_counts = df_val["patient_id"].value_counts().to_dict()
    test_counts = df_test["patient_id"].value_counts().to_dict()

    patient_assignments = []
    for pt in train_pts:
        patient_assignments.append({"patient_id": pt, "assigned_split": "train", "image_count": train_counts.get(pt, 0)})
    for pt in val_pts:
        patient_assignments.append({"patient_id": pt, "assigned_split": "validation", "image_count": val_counts.get(pt, 0)})
    for pt in test_pts:
        patient_assignments.append({"patient_id": pt, "assigned_split": "test", "image_count": test_counts.get(pt, 0)})

    df_patient_assignments = pd.DataFrame(patient_assignments).sort_values("patient_id").reset_index(drop=True)
    df_patient_assignments.to_csv(patient_map_path, index=False)

    # Summary JSON
    split_summary = {
        "metadata": {
            "total_images": 112120,
            "total_patients": 30805,
            "target_diseases": TARGET_DISEASES,
            "random_seed": RANDOM_SEED,
            "stratification_method": "MultilabelStratifiedShuffleSplit (Patient-Level)"
        },
        "leakage_audit": {
            "patient_overlap_train_val": len(leak_train_val_pt),
            "patient_overlap_train_test": len(leak_train_test_pt),
            "patient_overlap_val_test": len(leak_val_test_pt),
            "image_overlap_train_val": len(leak_train_val_img),
            "image_overlap_train_test": len(leak_train_test_img),
            "image_overlap_val_test": len(leak_val_test_img),
            "leakage_detected": False,
            "audit_verdict": "PASS"
        },
        "splits": {
            "train": train_stats,
            "validation": val_stats,
            "test": test_stats
        }
    }

    with open(summary_json_path, "w") as f:
        json.dump(split_summary, f, indent=2)

    print(f"  [SAVED] {train_csv_path} ({len(df_train):,} rows)")
    print(f"  [SAVED] {val_csv_path} ({len(df_val):,} rows)")
    print(f"  [SAVED] {test_csv_path} ({len(df_test):,} rows)")
    print(f"  [SAVED] {patient_map_path} ({len(df_patient_assignments):,} patients)")
    print(f"  [SAVED] {summary_json_path}")

    print("=" * 80)
    print("OBJECTIVE 3: PATIENT-LEVEL STRATIFIED SPLITS CREATED SUCCESSFULLY!")
    print("=" * 80)

    return split_summary

if __name__ == "__main__":
    create_patient_level_splits()
