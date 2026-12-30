# Explainability Investigation & Interpretation Bounds — Grad-CAM

**Implementation:** [src/explainability/gradcam.py](../src/explainability/gradcam.py)  
**Backend Integration:** [backend/app/services/explainability_service.py](../backend/app/services/explainability_service.py)  
**Frontend Guardrails:** [frontend/src/utils/gradCamState.ts](../frontend/src/utils/gradCamState.ts)

---

## 1. Grad-CAM Pipeline

1. Parameters `target_class` and `alpha` (`[0.05, 0.95]`) are validated **before** buffering uploaded image bytes (`POST /api/v1/explain`).
2. The validated upload is transformed into the canonical `224 x 224` RGB tensor (`mean=0.50591, std=0.25116`).
3. `DenseNetGradCAM` hooks `model.features.norm5` (the final `7 x 7` DenseNet feature block immediately before post-ReLU global pooling).
4. Forward activations $A^k \in \mathbb{R}^{7\times 7}$ and gradients $\frac{\partial z_c}{\partial A^k}$ with respect to target logit $z_c$ are computed cleanly in `eval()` mode.
5. Channel weights $\alpha_k = \frac{1}{49}\sum_{i,j}\frac{\partial z_c}{\partial A^k_{i,j}}$ yield $\text{ReLU}(\sum_k \alpha_k A^k)$, min-max normalized per image to `[0, 1]`, bilinearly upsampled (`cv2.INTER_LINEAR`) to input dimensions, blended with `cv2.COLORMAP_JET`, and returned as a base64 PNG alongside `cam_min`, `cam_max`, `cam_mean`, and `non_zero_spatial_fraction`.

---

## 2. Quantitative Audit Findings: Grad-CAM vs. Occlusion Sensitivity

During Phase 10, controlled border-masking and `7x7` sliding-window occlusion sensitivity (`32x32` normalized mean-fill patches) were evaluated on `N=16` stratified NIH validation scans, NIH reference `00000384_000.png`, and the qualitative external benchmark image:

| Target Scope | Grad-CAM Outer-Ring Mass | Occlusion Outer-Ring Mass | 7x7 Pearson `r` | Top-10 Cell Jaccard |
|---|---:|---:|---:|---:|
| **NIH Validation (`N=16`, Pneumonia)** | `94.23%` | `50.49%` | `0.3784` | `0.2433` |
| **NIH `00000384_000.png` (Pneumothorax)** | `71.54%` | `95.17%` | `0.4009` | `0.2500` |
| **External Qualitative Sample (Pneumonia)** | `100.00%` | `35.42%` | `0.2940` | `0.1765` |

### Key Technical Conclusions
- **Area-Imbalance Context:** The 1-cell border of a `7 x 7` grid contains `24 / 49` (`48.98%`) of grid cells. Therefore, `50.49%` NIH occlusion outer-ring mass is near uniform (`1.03x`), and `35.42%` external occlusion indicates majority interior (`5 x 5` central region = `64.58%`) sensitivity. Conversely, Grad-CAM concentrates disproportionately (`94.23%` / `100.0%`, `~1.9x–2.0x` area) in the perimeter ring.
- **Border Sensitivity & Scaling Amplification:** Neutral-gray (`129`) masking of the outer `5%` perimeter across `N=16` NIH scans shifted Pneumonia scores by `mean |delta| = 0.1032` and flipped `7 / 16` (`43.8%`) Top-1 rankings. Combined with low raw CAM maxima (`cam_max ~ 0.04–0.06`), per-image `[0, 1]` min-max normalization visually amplifies small edge gradient differences into bright red overlays.

---

## 3. UI & Scientific Safeguards

1. **No Auto-Generation:** Switching target class never fires an automatic CPU explain pass; users must explicitly click **Generate Grad-CAM**.
2. **Stale-Class Guardrail:** `gradCamState.ts` tracks `displayedClassLabel` independently from `selectedClass`, showing mismatch banners rather than mislabeling a previous heatmap.
3. **Historical Image Integrity:** Saved MongoDB records do not store pixels or overlays. Reopening history triggers `"Original image unavailable"`, blocking replacement images from generating misleading overlays.
4. **Non-Localization Policy:** Heatmaps visualize model gradient attribution only and **never** confirm anatomical pathology, lesion boundaries, disease probability, or clinical severity.
