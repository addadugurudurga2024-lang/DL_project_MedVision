# MedVision AI (RADiX) — Specialized thoracic imaging and intelligent classification.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](backend/requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet--121-EE4C2C?logo=pytorch&logoColor=white)](ml/models/densenet121_model.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)](backend/app/main.py)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](frontend/package.json)
[![MongoDB](https://img.shields.io/badge/MongoDB-Sanitized%20Metadata-47A248?logo=mongodb&logoColor=white)](backend/app/db/repository.py)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **RADiX** (*Radiographic Intelligence & Explainable Chest X-ray Analysis Platform*), built as the **MedVision AI** research workspace, is an end-to-end educational deep learning prototype combining CPU-only DenseNet-121 multi-label inference, 4-tier defensive input validation, on-demand Grad-CAM visual attribution, and a React + FastAPI + MongoDB research interface.
>
> **Clinical Notice:** MedVision AI is strictly an educational and experimental research prototype. It is **NOT** a clinically validated medical device and must **NOT** be used for medical diagnosis, screening, triage, or patient care.

---

## 1. Project Overview

Chest radiography is a high-volume diagnostic modality where deep learning prototypes often suffer from three engineering and methodological gaps: silent patient-level data leakage, brittle handling of arbitrary/corrupt medical image uploads, and uncalibrated black-box predictions presented without validation context or visual grounding.

MedVision AI addresses these challenges across a cohesive full-stack architecture predicting four thoracic research labels:

1. **Cardiomegaly**
2. **Effusion**
3. **Pneumonia**
4. **Pneumothorax**

Why multi-label classification: thoracic findings frequently co-occur on the same radiograph, so the network outputs four independent unnormalized logits converted via element-wise sigmoid activation (`score_type: sigmoid_model_output`) rather than mutually exclusive softmax classes.

<p align="center">
  <img src="assets/screenshots/dashboard.png" alt="MedVision AI Research Workspace Dashboard" width="90%" />
</p>

---

## 2. Implemented Features

- **4-Tier Fail-Closed Input Validation (`src/validation/`):** Magic-byte inspection, format/MIME spoofing rejection, bounded upload streaming (`30 MB` PNG/JPEG, `50 MB` single-frame DICOM), decompression-bomb defense, 16-bit signed/VOI-LUT DICOM decoding with `MONOCHROME1` inversion, degenerate/quantized pattern screening, and DICOM metadata/PHI stripping.
- **Explicit Research Raster Policy (`POST /api/v1/validate`, `/analyze`):** Separates *technical validity* from *semantic chest radiograph screening*. Single-frame frontal DICOMs (`CR`/`DX`/`RG`, `PA`/`AP`, `CHEST`/`THORAX`) can establish screening eligibility, while ordinary PNG/JPEG uploads pass technical validation with `semantic_eligibility = UNVERIFIED` and run explicitly labeled as experimental research inference.
- **CPU-Safe DenseNet-121 Inference (`backend/app/models/model_manager.py`):** Loads the protected `baseline_epoch1` checkpoint (`weights=None`, `6,957,956` parameters) once on startup, verifies its SHA-256 checksum, enforces bounded async concurrency (`MAX_CONCURRENT_INFERENCE=1`, `MAX_INFERENCE_QUEUE_WAITERS=4`), and applies canonical Phase 2 preprocessing (`Resize(224x224)`, `mean=0.50591`, `std=0.25116`).
- **On-Demand Grad-CAM Visual Evidence (`src/explainability/gradcam.py`):** Computes gradient-weighted class activation maps from `model.features.norm5` (`7x7` post-ReLU bilinear upsampled with `INTER_LINEAR` + `COLORMAP_JET`) via `POST /api/v1/explain`, rendered in Overlay, Side-by-Side, and Comparison Slider modes with alpha blending and zoom controls.
- **Scientifically Grounded React Workspace (`frontend/`):** Displays raw sigmoid scores alongside held-out Phase 5.3 validation AUROC/AP/CIs, deterministic non-diagnostic summaries, stale-class heatmap guards, and explicit **Save to History** persistence (`TemporaryResultStore` -> MongoDB without auto-saving or storing image binaries/PHI).
- **Authentication, Ownership Isolation & Rate Limiting:** Fail-closed production configuration, `scrypt` password hashing, `HS256` JWT authentication, per-`owner_id` MongoDB history scoping, role-gated `/api/v1/metrics`, sliding-window rate limits, and OWASP security headers.

<p align="center">
  <img src="assets/screenshots/analysis_results.png" alt="Analysis Results Workspace" width="48%" />
  <img src="assets/screenshots/gradcam_workspace.png" alt="Grad-CAM Explainability Workspace" width="48%" />
</p>

---

## 3. System Architecture

For detailed layer-by-layer specifications and additional sequence diagrams, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### High-Level Architecture

```mermaid
flowchart TB
    User["Researcher Browser (React 18 + TypeScript + Vite)"]
    API["FastAPI Backend (REST API + SecurityHeadersMiddleware + SlidingWindowRateLimiter)"]
    Auth["AuthService (scrypt + HS256 JWT)"]
    Val["ValidationService (4-Tier Defensive Pipeline + PHI Stripping)"]
    Prep["Canonical Phase 2 Preprocessing (224x224 RGB, mean=0.50591, std=0.25116)"]
    Inf["InferenceService (Bounded Async Semaphore -> CPU DenseNet-121)"]
    XAI["ExplainabilityService (DenseNetGradCAM @ model.features.norm5)"]
    Temp["TemporaryResultStore (In-Memory Bounded TTL + save_token)"]
    DB["MongoDB (users + sanitized analysis_history records; zero images/PHI)"]

    User -->|HTTPS / REST + Bearer JWT| API
    API --> Auth
    API --> Val
    Val --> Prep
    Prep --> Inf
    Prep --> XAI
    Inf -->|Temp Result + save_token| Temp
    User -->|Explicit Save to History| API
    API --> Temp
    Temp -->|Nested Key/Bytes Sanitization| DB
```

### Inference & Validation Pipeline

```mermaid
flowchart LR
    Up["Upload (PNG/JPEG <= 30MB, DICOM <= 50MB)"] --> Slot["Acquire Async Semaphore Slot"]
    Slot --> Tier1["Tier 1: Magic Bytes & Size Bounds"]
    Tier1 --> Tier2["Tier 2: Safe Decode / DICOM VOI-LUT + PHI Strip"]
    Tier2 --> Tier3["Tier 3: Degenerate & Metadata Screening"]
    Tier3 --> Tier4["Tier 4: Inference Eligibility Gate"]
    Tier4 --> Pre["Phase 2 Transform (Resize 224x224, Norm)"]
    Pre --> Net["DenseNet-121 Forward (torch.inference_mode)"]
    Net --> Out["Logits + Sigmoid Scores -> Temp Store"]
```

---

## 4. Technology Stack

| Layer | Technology | Responsibility |
|---|---|---|
| **Frontend** | React 18, TypeScript, Vite, Recharts, Framer Motion, Lucide | Interactive upload workspace, ranked score charts, Phase 5.3 validation context, Grad-CAM viewer, history explorer |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, PyMongo | Async REST endpoints, schema validation, JWT RBAC, bounded inference concurrency, middleware security |
| **ML & Preprocessing** | PyTorch (CPU), Torchvision, NumPy, Pillow, OpenCV, PyDICOM | DenseNet-121 (`weights=None`), canonical 224x224 preprocessing, multi-label sigmoid scoring, Grad-CAM generation |
| **Input Validation** | PyYAML + Custom 4-Tier Pipeline (`src/validation/`) | Magic-signature checks, decompression bomb prevention, DICOM tag validation, PHI scrubbing |
| **Persistence** | MongoDB | Researcher accounts (`users`) and sanitized explicit-save analysis records (`analysis_history`) |
| **Reverse Proxy (Template)** | Nginx + Docker Compose | Single-origin SPA serving, header sanitization, internal backend network isolation (`expose: 8000`) |

---

## 5. Model Methodology

Detailed architectural notes live in [docs/MODEL_METHODOLOGY.md](docs/MODEL_METHODOLOGY.md).

- **Backbone:** Torchvision `densenet121(weights=None)` trained from scratch on NIH ChestX-ray14 (`77,637` training images, `25,217` patients) with `Linear(1024, 4)` classification head (`6,957,956` parameters).
- **Class Order:** Fixed canonical index order `[Cardiomegaly, Effusion, Pneumonia, Pneumothorax]`.
- **Canonical Preprocessing:** Decoded RGB -> bilinear resize to `(224, 224)` -> `[0.0, 1.0]` tensor scaling -> Phase 2 training-derived normalization (`mean=[0.50591, 0.50591, 0.50591]`, `std=[0.25116, 0.25116, 0.25116]`).
- **Outputs:** Model produces raw unnormalized logits transformed via element-wise `sigmoid(logit)`. Raw scores are **not** calibrated medical probabilities.
- **Model Checkpoint Availability:** The `80.5 MB` baseline checkpoint (`artifacts/models/densenet121/baseline_epoch1/best_model.pth`, expected SHA-256: `4f7fa8bbba4e9fc9c5928ef89992095c4d6311404f9af365f7a2f63b4e47062f`) is excluded from GitHub due to file size and upstream NIH dataset terms. At startup, `DenseNetModelManager` verifies its SHA-256 digest before enabling inference. Reproduce locally via `ml/` + `configs/training_config.yaml` or place the verified local checkpoint at `MODEL_CHECKPOINT_REL_PATH`.

---

## 6. Explainable AI (Grad-CAM)

Further analysis appears in [docs/EXPLAINABILITY.md](docs/EXPLAINABILITY.md).

- **Implementation (`src/explainability/gradcam.py`):** Hooks forward activations and backward gradients on `model.features.norm5` (followed by post-ReLU `7x7` spatial features), computes channel-wise global-average gradient weights, sums rectified `ReLU` feature activations, min-max normalizes within `[0, 1]`, upsamples bilinearly to input resolution, and blends with `COLORMAP_JET`.
- **Scientific Audit Findings:** Controlled occlusion sensitivity testing (`32x32` patches over `N=16` NIH validation scans) showed `94.23%` of Grad-CAM mass in the outer 1-cell ring of the `7x7` grid vs `50.49%` for occlusion (`24/49 = 48.98%` uniform cell area; `Pearson r = 0.3784`). Border masking (`5%`) shifted Pneumonia scores by `mean |delta| = 0.1032` and flipped `7/16` Top-1 predictions.
- **Restrictions:** Heatmaps reflect coarse gradient sensitivity coupled with per-image min-max scaling over modest raw amplitudes (`~0.04–0.06`). They **never** prove lesion localization, severity, or clinical causality. Reopened MongoDB history records display `"Original image unavailable"` and prevent generating heatmaps on unverified replacement uploads.

---

## 7. Model Evaluation Summary

Complete metrics, paired confidence intervals, calibration tables, and model selection rationale are documented in [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md).

### Internal Held-Out Validation (`baseline_epoch1`, `N = 8,887` images / `2,791` patients)

| Label | Validation Positives (Prevalence) | AUROC | AUROC 95% CI | Average Precision | Recall @ 0.50 | Specificity @ 0.50 |
|---|---:|---:|---|---:|---:|---:|
| **Cardiomegaly** | 165 (1.86%) | `0.5864` | `0.5450–0.6340` | `0.0251` | `0.5879` | `0.5656` |
| **Effusion** | 972 (10.94%) | `0.6561` | `0.6292–0.6823` | `0.1683` | `0.7500` | `0.4763` |
| **Pneumonia** | 91 (1.02%) | `0.5810` | `0.5255–0.6347` | `0.0124` | `0.4725` | `0.5936` |
| **Pneumothorax** | 279 (3.14%) | `0.6215` | `0.5685–0.6702` | `0.0490` | `0.3548` | `0.7915` |
| **Macro Average** | — | **`0.6113`** | **`0.5898–0.6339`** | **`0.0637`** | **`0.5413`** | **`0.6067`** |

<p align="center">
  <img src="assets/evaluation/roc_curves.png" alt="DenseNet-121 Validation ROC Curves" width="48%" />
  <img src="assets/evaluation/disease_distribution.png" alt="NIH ChestX-ray14 Disease Distribution" width="48%" />
</p>

### Exploratory External Evaluation & Baseline Retention (`N = 42` Patients)

In Phase 10 comparative research, aligning ImageNet RGB normalization allowed frozen `IMAGENET1K_V1` linear probes (`3,200` training scans) to reach `0.6937` NIH internal Macro AUROC (`+0.0824` over baseline). **However, `baseline_epoch1` was retained** because:
1. Internal NIH `Pneumonia` gain (`+0.0160` to `+0.0223`) was **not statistically significant** (`P(Cand > Base) = 0.646–0.712`, CI spanning `0`), and partial fine-tuning (`p10_b2`) regressed (`0.5856`).
2. On an exploratory **42-patient non-NIH PA cohort** (`25` non-COVID Pneumonia, `9 No Finding`, `8 Tuberculosis`; `ieee8023` open-licensed cases), `baseline_epoch1` achieved **`0.6047` (`95% CI [0.4188, 0.7812]`)** across all controls (`0.7333 [0.5530, 0.8974]`, Mann-Whitney `p = 0.0424` vs `No Finding` only), whereas all three ImageNet probes dropped sharply (`0.3718–0.3906` overall; paired difference `-0.3378` to `-0.3689`, `p = 0.010–0.020` vs `baseline_epoch1` on `No Finding` controls).
3. *Context caveat:* `42` patients is a small literature-curated cohort with non-equivalent pathogen/control labels compared to NIH NLP report mining. The official `25,596`-image NIH test split remains untouched.

---

## 8. Repository Structure

```text
DL_project_MedVision/
├── README.md                    # Project overview, methodology, evaluation, setup & API guide
├── LICENSE                      # MIT software license & non-clinical research notice
├── CONTRIBUTING.md              # Scientific & security contribution guidelines
├── .env.example                 # Template configuration (placeholder secrets only)
├── .gitignore                   # Excludes datasets, .env, *.pth weights, logs, caches, artifacts
├── docker-compose.yml           # Compose template (MongoDB + Backend + Nginx Frontend)
├── deploy/mongo-init.js         # Least-privilege MongoDB initialization script template
├── nginx/nginx.conf             # Reverse-proxy & CSP security-header configuration template
├── configs/                     # Validation boundaries, DenseNet model, and training YAML specs
├── docs/                        # 8 curated architecture, methodology, API, privacy, & evaluation docs
├── assets/                      # Verified non-PHI UI screenshots and aggregate evaluation plots
├── backend/                     # FastAPI server, Pydantic schemas, bounded inference, auth & Mongo repo
├── frontend/                    # React + TypeScript + Vite research UI & logic tests
├── ml/                          # DenseNet-121 model, canonical transforms, dataset & training loop
├── src/                         # DenseNetGradCAM engine & 4-tier fail-closed validation subsystem
└── tests/                       # Curated backend unit, validation, security, and API regression tests
```

---

## 9. Installation & Execution (Windows 11 / Local Workstation)

### Prerequisites
- Python `3.12+`
- Node.js `18+` and `npm`
- Local MongoDB instance (e.g., `mongodb://127.0.0.1:27017`)
- Baseline checkpoint at `artifacts/models/densenet121/baseline_epoch1/best_model.pth` (SHA-256 verified by `DenseNetModelManager`; without it `/health` stays up while `/health/ready`, `/analyze`, and `/explain` report model not ready).

### 1. Environment Configuration

```powershell
Copy-Item .env.example .env
# Generate a strong >=32-character JWT_SECRET_KEY (required when AUTH_REQUIRED=true or staging/production):
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

For quick local prototyping without accounts only, set `ENVIRONMENT=development` and `AUTH_REQUIRED=false` in `.env` (never use in staging/production; startup fails closed if misconfigured).

### 2. Backend Setup & Launch

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
# Optional for training/split scripts under ml/:
# .\.venv\Scripts\python.exe -m pip install -r ml/requirements.txt

.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 3. Frontend Setup & Launch

```powershell
Copy-Item frontend\.env.example frontend\.env
npm --prefix frontend install
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

### Local URLs
- **Frontend Workspace:** `http://127.0.0.1:5173`
- **Backend API Base:** `http://127.0.0.1:8000/api/v1`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

### Running Verification Tests

```powershell
# Standalone backend architecture, validation & security unit tests (no checkpoint or MongoDB required):
.\.venv\Scripts\python.exe -m unittest tests/test_densenet121_model.py tests/test_content_screening.py tests/test_dicom_privacy.py tests/test_dicom_validator.py tests/test_file_validator_security.py tests/test_image_decoder_security.py tests/test_validation_config_schema.py tests/test_validation_pipeline.py tests/test_validation_security.py tests/test_validation_status_model.py -v

# Full integration tests (requires local baseline_epoch1 checkpoint + running MongoDB):
# .\.venv\Scripts\python.exe -m unittest tests/test_gradcam_engine.py tests/test_phase8_unit_and_preprocessing.py tests/test_phase8_api_and_security.py tests/test_phase8_2_hardening.py tests/test_phase9_validate_endpoint.py tests/test_phase9_workflow_save.py tests/test_m3_security_and_production.py -v

# Frontend TypeScript check, pure logic tests & build:
npm --prefix frontend run typecheck
node --test frontend/tests/frontendLogic.test.ts
npm --prefix frontend run build
```

---

## 10. API Overview

Full request/response schemas are documented in [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md).

| Method | Endpoint | Auth Required | Description |
|---|---|---|---|
| `GET` | `/health` | No | Process liveness probe |
| `GET` | `/health/ready` | No | DenseNet-121 SHA-256 & MongoDB ping readiness check (`503` if degraded) |
| `GET` | `/api/v1/model/info` | No | Loaded checkpoint metadata, label order, and Phase 2 normalization spec |
| `GET` | `/api/v1/auth/status` | Optional Bearer | Auth enforcement mode and current authenticated profile |
| `POST` | `/api/v1/auth/register` | No | Register researcher account (`scrypt` hashed password + JWT) |
| `POST` | `/api/v1/auth/login` | No | Authenticate via username/email and issue Bearer JWT |
| `POST` | `/api/v1/validate` | When `AUTH_REQUIRED=true` | Run 4-tier Phase 7 validation & screening without inference |
| `POST` | `/api/v1/analyze` | When `AUTH_REQUIRED=true` | Validate, preprocess, run bounded CPU inference, return temporary `result_id` + `save_token` |
| `POST` | `/api/v1/explain` | When `AUTH_REQUIRED=true` | Compute on-demand Grad-CAM (`model.features.norm5`) PNG overlay |
| `POST` | `/api/v1/history/save` | When `AUTH_REQUIRED=true` | Explicitly persist a verified temporary result to MongoDB (idempotent) |
| `GET` | `/api/v1/history` | When `AUTH_REQUIRED=true` | List owner-scoped paginated analysis records |
| `GET` / `DELETE` | `/api/v1/history/{analysis_id}` | When `AUTH_REQUIRED=true` | Retrieve or delete an owner-scoped persisted record |
| `GET` | `/api/v1/metrics` | Operator/Admin Role | Aggregate non-PHI request and concurrency telemetry (`403` for `researcher`) |

---

## 11. Security & Privacy Summary

See [docs/DATA_AND_PRIVACY.md](docs/DATA_AND_PRIVACY.md) and [docs/RESEARCH_INTEGRITY.md](docs/RESEARCH_INTEGRITY.md).

- **Verified in Source & Local Tests:** Fail-closed production validation (`ENVIRONMENT=production/staging` enforces `AUTH_REQUIRED=true`, `>=32`-char non-placeholder `JWT_SECRET_KEY`, explicit CORS, rate limits); recursive dictionary + byte scrubbing (`FORBIDDEN_PERSISTENCE_KEYS`) preventing raw images or DICOM PHI from ever entering MongoDB; strict per-`owner_id` query filtering; parameter validation before buffering uploads on `/explain`; `_resolve_client_ip` preferring Nginx-overwritten `X-Real-IP` / rightmost `X-Forwarded-For` (`test_03`).
- **Deployment Boundaries (Unverified Live):** Docker container builds and live Nginx reverse-proxy topologies were not executed on the Windows development host (`container runtime NOT VERIFIED`). Production deployments must add distributed Redis rate-limit/temp-store backing, JWT `jti` revocation, active TLS termination, and explicit `TRUSTED_PROXY_IPS` CIDR validation.

---

## 12. Research Limitations

- Educational/experimental research prototype; **not** cleared or suitable for diagnosis, screening, triage, or clinical decisions.
- Single-epoch baseline (`baseline_epoch1`) exhibits modest discrimination (`Macro AUROC 0.6113`, `Pneumonia AUROC 0.5810`), low positive-class prevalence (`1.02%` Pneumonia in validation), and uncalibrated raw sigmoids (`raw ECE-10 = 0.4322`).
- External calibration transfer (`Stage 6`) is not established, and Stage 7 external testing covers a modest `42`-patient literature cohort whose curated labels differ semantically from NIH NLP report mining.
- Grad-CAM highlights coarse spatial gradient sensitivity (including perimeter responses) and does **not** prove lesion localization.
- Public production readiness is **NOT READY**.

---

## 13. Future Work

- Multi-GPU full-corpus training with domain augmentation and regularizers to mitigate border sensitivity without overfitting small subsets.
- Prospective multi-center external cohorts paired with validated chest-radiograph domain/projection classifiers for PNG/JPEG inputs.
- Redis-backed rate limiting, JWT revocation (`jti`) store, `TRUSTED_PROXY_IPS` CIDR enforcement, and CI container build/runtime verification.

---

## 14. Project Information

Maintained by **Abhishek** (`MedVision AI / RADiX` Research Project, 2026). Software released under the [MIT License](LICENSE).
