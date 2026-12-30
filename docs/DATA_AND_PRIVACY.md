# Data Governance, Validation Pipeline & Privacy Architecture

**Validation Config:** [configs/image_validation_config.yaml](../configs/image_validation_config.yaml)  
**Validation Subsystem:** [src/validation/](../src/validation/)  
**MongoDB Sanitization:** [backend/app/db/repository.py](../backend/app/db/repository.py)

---

## 1. NIH ChestX-ray14 Partitioning & Integrity

- **Source Corpus:** `112,120` frontal chest radiographs across `30,805` unique patients (`artifacts/dataset_analysis/` locally; excluded from repository).
- **Patient-Grouped Splits (`0` Patient Overlap Across Any Pair):**
  - `train`: `77,637` images (`25,217` unique patients; `785` Pneumonia positives)
  - `validation`: `8,887` images (`2,791` unique patients; `91` Pneumonia positives)
  - `test`: `25,596` images (`2,797` unique patients; `555` Pneumonia positives — strictly held out / untouched)
- **Full-Corpus Verification:** Automated Phase 10 audit decoded all `112,120 / 112,120` disk PNGs (`0` missing, `0` unreadable) and confirmed exact 1-to-1 file and patient alignment.
- **Perceptual Duplicate Audit Bounds:** Cross-checking the sealed Radiopaedia `pneumococcal-pneumonia-day0.jpg` sample (`2828x2320`) across all `112,120` NIH files found `0` SHA-256 hits and `min dHash = 5` (`Pearson r <= 0.791`). Note that 64-bit `dHash` detects recompression/resizing/contrast shifts reliably (`hd <= 7`), while crops `>= 5%`, rotations `>= 5 deg`, flips, and intensity inversions evade the `hd <= 8` gate. The `42`-patient Stage 7 cohort was filename-checked across all `112,120` NIH records (`0` hits) and SHA/dHash-checked across `1,431` `Pneumonia == 1` NIH images (`0` SHA hits; closest `dHash = 1` pairs verified visually distinct at `224x224 MAE >= 24.23`).

---

## 2. Four-Tier Fail-Closed Input Validation

1. **Tier 1 (`file_validator.py`):** Verifies byte bounds (`>= 1` byte, `<= 30 MB` PNG/JPEG, `<= 50 MB` DICOM), magic-byte headers (`PNG`, `JPEG SOI`, `DICM` at offset `128`), and rejects spoofed MIME/polyglot payloads.
2. **Tier 2 (`image_decoder.py` & `dicom_validator.py`):**
   - Bounded dimensions (`64..4096 px`), aspect ratios (`0.33..3.0`), pixel ceiling (`17,000,000`), decompression bomb rejection.
   - Single-frame DICOM decoding with `PixelRepresentation` handling, Modality Rescale Slope/Intercept, VOI LUT windowing, and `MONOCHROME1` grayscale inversion.
3. **Tier 3 (`content_screening.py`):** Rejects flat/synthetic/degenerate images (`min_intensity_std = 1.0`, `min_unique_intensities = 5` over full-frame grid) while preserving dark collimation borders (`test_16`, `test_17`). Rejects incompatible DICOM modalities (`CT`, `MR`, `US`, etc.), non-chest anatomy (`HEAD`, `BRAIN`, etc.), and lateral views.
4. **Tier 4 Policy Split:**
   - **Eligible Single-Frame DICOM (`CR`/`DX`/`RG`, `CHEST`/`THORAX`, `PA`/`AP`):** `ACCEPT`, `semantic_eligibility = VERIFIED_DICOM_METADATA`.
   - **Valid PNG/JPEG Raster Uploads:** Pass technical checks with `screening_decision = INDETERMINATE` and run under explicit experimental research-mode warnings (`semantic_eligibility = UNVERIFIED`).

---

## 3. Privacy & Non-PHI Persistence Guarantees

- **Zero Image Persistence:** Neither raw uploaded files, pixel arrays, DICOM buffers, nor Grad-CAM PNG overlays are written to MongoDB or permanent disk.
- **Explicit Save Architecture:** Inference populates a TTL-bounded server-side `TemporaryResultStore`; users explicitly choose whether to save metadata/scores to `analysis_history`.
- **Recursive Nested Sanitization:** Before insertion (`AnalysisHistoryRepository._sanitize_nested_value`), keys at every dictionary/list depth normalizing to `FORBIDDEN_PERSISTENCE_KEYS` (`raw_bytes`, `pixel_array`, `overlay_image_base64`, `patient_name`, `patient_id`, `patient_birth_date`, `institution_name`, `accession_number`, `study_instance_uid`, etc.) and raw binary objects are stripped recursively.
- **Strict Ownership Isolation:** When `AUTH_REQUIRED=true`, every history list, view, and delete query filters explicitly by `owner_id == current_user.user_id`.
