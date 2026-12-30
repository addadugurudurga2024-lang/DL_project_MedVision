# System & Research Limitations — MedVision AI

MedVision AI is strictly an educational and experimental engineering research prototype. All reviewers and operators should account for the following verified scientific and operational boundaries:

1. **Not Clinically Validated:** No regulatory clearance (FDA/CE/etc.) or prospective multi-center clinical study exists. Outputs must never guide patient diagnosis, screening, triage, or therapy.
2. **Modest Model Discrimination:** Protected baseline `baseline_epoch1` (1 epoch, scratch `weights=None`) achieves `0.6113` Macro AUROC and `0.5810` Pneumonia AUROC on NIH validation (`N = 8,887`), reflecting early-stage training limits and severe class imbalance (`1.02%` Pneumonia prevalence).
3. **Uncalibrated Network Outputs:** Raw element-wise sigmoids have high calibration error (`Macro ECE-10 = 0.4322`). Validation-fitted Platt scaling (`0.0035`) embeds NIH prevalence and has no demonstrated multi-site external calibration transfer.
4. **External Generalization & Label Mismatch:** Stage 7 exploratory external testing (`N = 42` PA patients) has small statistical power (`baseline_epoch1 AUROC 0.6047 [0.4188, 0.7812]`). Furthermore, NIH ChestX-ray14 NLP report-mined labels are not equivalent to curated clinical teaching labels (`ieee8023` / Radiopaedia).
5. **No Semantic Radiograph Classifier for PNG/JPEG:** Ordinary raster uploads undergo technical structural validation (`size`, magic bytes, decode, degenerate checks), **not** automated chest-radiograph domain classification (`semantic_eligibility = UNVERIFIED`).
6. **Peripheral Grad-CAM Concentration & Non-Localization:** Controlled occlusion perturbations confirmed strong peripheral sensitivity (`94.23%` Grad-CAM outer-ring mass on NIH scans; `5%` border masking flipped `7/16` Top-1 predictions). Grad-CAM overlays do not localize abnormalities or prove disease cause.
7. **Deployment & Runtime Readiness Boundaries:**
   - Docker container builds and live Nginx reverse-proxy tests were **not executed** on the local Windows workstation (`Docker CLI unavailable` -> `NOT VERIFIED`).
   - Rate limiting and temporary analysis caching use in-process memory only (not distributed Redis across multiple workers).
   - Logout is stateless without a server-side JWT `jti` revocation blocklist.
   - Nginx TLS `:443` termination and explicit `TRUSTED_PROXY_IPS` CIDR checks remain deployment prerequisites before any non-local exposure.
