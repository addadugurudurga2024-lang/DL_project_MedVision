# Model Evaluation & Scientific Findings — MedVision AI

**Primary Reference Checkpoints & Splits:** Protected `baseline_epoch1` evaluated on held-out NIH ChestX-ray14 `validation.csv` (`N = 8,887`, `2,791` patients) and an exploratory `42`-patient non-NIH CC-licensed cohort. The official NIH `test.csv` (`25,596` images) remains untouched.

---

## 1. Protected Baseline Validation (`N = 8,887` / `2,791` Unique Patients)

| Pathology Class | Validation Positives | Prevalence | AUROC | AUROC 95% CI | Average Precision | Recall @ 0.50 | Specificity @ 0.50 |
|---|---:|---:|---:|---|---:|---:|---:|
| **Cardiomegaly** | 165 | 1.86% | `0.5864` | `0.5450–0.6340` | `0.0251` | `0.5879` | `0.5656` |
| **Effusion** | 972 | 10.94% | `0.6561` | `0.6292–0.6823` | `0.1683` | `0.7500` | `0.4763` |
| **Pneumonia** | 91 | 1.02% | `0.5810` | `0.5255–0.6347` | `0.0124` | `0.4725` | `0.5936` |
| **Pneumothorax** | 279 | 3.14% | `0.6215` | `0.5685–0.6702` | `0.0490` | `0.3548` | `0.7915` |
| **Macro Average** | — | — | **`0.6113`** | `0.5898–0.6339` | **`0.0637`** | **`0.5413`** | **`0.6067`** |

*(AUROC/AP per-class CIs from Phase 5.3 patient-clustered bootstrap evaluation; Macro AUROC CI `[0.5898, 0.6339]` verified via 1,000 patient-clustered bootstrap replicates, `seed = 42`.)*

---

## 2. Out-of-Fold Probability Calibration (`5`-Fold Patient `GroupKFold`, `N = 8,887`)

Calibration methods were fitted out-of-fold strictly within validation patients (`0` patient overlap across folds):

| Method | Macro Brier | Macro Log Loss | Macro ECE-10 | Macro OOF AUROC | Pneumonia Brier / ECE-10 |
|---|---:|---:|---:|---:|---:|
| Raw Sigmoid (Uncalibrated) | `0.2373` | `0.6717` | `0.4322` | `0.6113` | `0.2316 / 0.4577` |
| Platt Scaling (OOF Logits) | `0.0387` | `0.1557` | `0.0035` | `0.5925` | `0.0101 / 0.0000` |
| Temperature Scaling (OOF) | `0.2228` | `0.6359` | `0.4037` | `0.6108` | `0.2316 / 0.4519` |
| Isotonic Regression (OOF) | `0.0385` | `0.1565` | `0.0023` | `0.5791` | `0.0101 / 0.0000` |

**Interpretation:** Raw sigmoids are heavily uncalibrated (`ECE = 0.4322`), inflating baseline scores toward `0.35–0.55`. Post-hoc Platt/Isotonic recalibration embeds NIH validation class prevalence (`1.02%–10.94%`) and exhibits small-sample quantization on rare `Pneumonia` (`n = 91` total; `39` Isotonic levels). External multi-site calibration transfer is not established, so runtime API outputs remain explicit uncalibrated sigmoid scores.

---

## 3. Controlled Generalization & Preprocessing Findings

### ImageNet Normalization Alignment vs. External Collapse
Controlled experiments trained strictly on patient-disjoint NIH training subsets (`p10_train_dev`: `3,200` scans / `498` patients; `p10_train_mon`: `800` scans / `105` patients; `0` val/test overlap) evaluated the effect of aligning ImageNet RGB stats (`[0.485, 0.456, 0.406]`) with frozen `IMAGENET1K_V1` features:

| Model Variant | NIH Val Macro AUROC `[95% CI]` | Delta AUROC vs Base `[95% CI]` | `P(Cand > Base)` | NIH Pneumonia AUROC (`Delta`) | External PA AUROC (`N=42`, All Controls) | External vs `No Finding` (`N=34`) |
|---|---|---|---|---|---|---|
| **`baseline_epoch1`** *(Retained)* | `0.6113` `[0.5898, 0.6339]` | — | — | `0.5810` | **`0.6047`** `[0.4188, 0.7812]` | **`0.7333`** `[0.5530, 0.8974]` |
| `p10_b1_imgnet_unweighted` | `0.6887` `[0.6669, 0.7074]` | `+0.0774` `[0.0507, 0.1018]` | `1.000` | `0.6033` (`+0.0223`) | `0.3906` `[0.2244, 0.5601]` | `0.3956` `[0.1923, 0.6083]` |
| `p10_b1_imgnet_sqrt_pw` | `0.6928` `[0.6716, 0.7113]` | `+0.0815` `[0.0549, 0.1062]` | `1.000` | `0.5994` (`+0.0184`) | `0.3859` `[0.2172, 0.5531]` | `0.3778` `[0.1779, 0.5788]` |
| `p10_b1_imgnet_emp_pw` | `0.6937` `[0.6728, 0.7128]` | `+0.0824` `[0.0566, 0.1072]` | `1.000` | `0.5970` (`+0.0160`) | `0.3718` `[0.2091, 0.5409]` | `0.3644` `[0.1644, 0.5708]` |
| `p10_b2_imgnet_partial_ft_sqrt` | `0.5856` `[0.5630, 0.6100]` | `-0.0257` `[-0.0577, +0.0090]` | `0.077` | `0.5663` (`-0.0148`) | `0.4753` `[0.2980, 0.6593]` | `0.5378` `[0.3016, 0.7655]` |

*Note on `P(Cand > Base)`: `1.000` indicates 1,000 of 1,000 bootstrap replicates favored the candidate (one-sided bootstrap $p < 0.001$), NOT a null-hypothesis $p$-value indicating no difference.*

### Why `baseline_epoch1` Was Retained
1. **No Significant NIH `Pneumonia` Improvement:** Across all three `B1` probes, `Pneumonia` 95% delta CIs crossed zero (`[-0.0495, +0.0819]`, `P(Cand > Base) = 0.646–0.712`). Partial fine-tuning (`p10_b2`, `969` fine-tune rows) degraded overall discrimination (`0.5856`).
2. **Paired External Generalization Loss:** On the 42-patient exploratory external PA cohort (`25` non-COVID Pneumonia, `9 No Finding`, `8 Tuberculosis` from `ieee8023` open-licensed records), `baseline_epoch1` outperformed chance against `No Finding` controls (`0.7333`, Mann-Whitney `p = 0.0424`), while paired patient-bootstrap comparisons showed all three `B1` probes were significantly worse than `baseline_epoch1` on `No Finding` controls (`-0.3378` to `-0.3689`, two-sided `p = 0.010–0.020`) and `emp_pw` was significantly worse across all `42` patients (`-0.2329`, `p = 0.0290`).

*(Methodological caveat: NIH report-mined multi-label tags and literature-curated external pathogen labels are not taxonomically equivalent, and the `42`-patient sample has wide CIs.)*
