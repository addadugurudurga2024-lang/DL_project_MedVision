# Research Integrity, Protection Controls & Audit Trail

MedVision AI enforces strict anti-leakage and scientific-honesty controls across data, models, evaluation, and UI messaging:

1. **Protected Baseline & Split Quarantine:**
   - Protected checkpoint: `artifacts/models/densenet121/baseline_epoch1/best_model.pth` (`SHA-256: 4F7FA8BBBA4E9FC9C5928EF89992095C4D6311404F9AF365F7A2F63B4E47062F`)
   - Official test split (`artifacts/splits/test.csv`, `25,596` images / `2,797` patients, `SHA-256: 0B8536950C484500C8EE449A8FA26C2BDBBAC60D316A306C0B38D6348DC88AE2`) was strictly isolated and never used for model training, early stopping, calibration fitting, threshold selection, or candidate comparison.
   - All `30,805` NIH patients are strictly disjoint across `train` (`25,217`), `validation` (`2,791`), and `test` (`2,797`).
2. **External Benchmark Isolation:** The qualitative Radiopaedia pneumonia sample (`pneumococcal-pneumonia-day0.jpg`) and `42`-patient Stage 7 `ieee8023` cohort were excluded from all model training, checkpoint selection, and hyperparameter tuning.
3. **Preservation of Negative & Null Findings:** Failed or non-significant candidate runs (`p10_b2_imgnet_partial_ft_sqrt` regression to `0.5856`; non-significant NIH Pneumonia linear-probe deltas; paired external inferiority of ImageNet linear probes vs `baseline_epoch1`) were documented fully and directly drove the decision to **retain `baseline_epoch1`** rather than chasing an internal NIH validation leaderboard number (`0.6937`).
4. **Statistical Reporting Discipline:** Phase 10 bootstrap field `p_cand_gt_baseline` (`1.000`) denotes empirical replicate win proportion $P(\Delta_{\text{AUROC}} > 0)$, distinct from two-sided null tests; small-sample `N = 42` external point estimates `< 0.50` were verified not individually below `0.50` (`Mann-Whitney p >= 0.166`) while paired diffs vs `baseline_epoch1` on `No Finding` (`N = 34`) reached `p = 0.010–0.020`.
5. **UI Scientific Guardrails:** Frontend logic tests (`frontend/tests/frontendLogic.test.ts`) enforce that raw sigmoids remain labeled as uncalibrated research outputs, Grad-CAM never claims diagnosis or anatomical segmentation, and historical MongoDB records without in-memory image bytes display `"Original image unavailable"`.
6. **Evidence Grounding:** Verification statements distinguish executed local unit/API/E2E browser tests (**PASS**) from container runtime and live proxy topology checks (**NOT VERIFIED** on host without Docker CLI).
