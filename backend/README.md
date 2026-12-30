# MedVision AI — Phase 8 FastAPI Backend & MongoDB Service

> **Clinical & Regulatory Notice:**  
> MedVision AI is an educational and research prototype only. It is **NOT** a clinically validated diagnostic tool and must **NOT** be used for primary diagnosis or patient care decisions.

---

## 1. Purpose & Overview

The MedVision AI backend exposes a CPU-compatible FastAPI REST API integrating:
- **Phase 7 Defensive Image Validation & Screening (`src/validation/`):** 4-tier fail-closed validation (binary magic byte sniffing, Pillow raster canonicalization, 16-bit DICOM processing & selected PHI metadata stripping, and chest X-ray suitability screening).
- **Canonical Phase 2 Preprocessing (`backend/app/services/preprocessing.py`):** Deterministic RGB conversion, bilinear resize to `224×224`, `[0.0, 1.0]` scaling, and dataset-specific normalization (`mean=[0.50591, 0.50591, 0.50591]`, `std=[0.25116, 0.25116, 0.25116]`) applied **strictly once** (no ImageNet normalization).
- **DenseNet-121 Baseline Inference (`backend/app/models/model_manager.py`):** Single-load lifecycle management onto CPU (`weights=None`, 4-label output order: `Cardiomegaly`, `Effusion`, `Pneumonia`, `Pneumothorax`), verified against expected checkpoint SHA-256.
- **Grad-CAM Explainability (`backend/app/services/explainability_service.py`):** Class-specific gradient attribution using `src/explainability/gradcam.py` targeting `model.features.norm5`.
- **MongoDB Persistence (`backend/app/db/`):** Exclusive persistent storage for structured analysis metadata and scores (`analysis_history` collection via `pymongo.AsyncMongoClient`).

---

## 2. Folder Structure

```text
D:\DL Project_Medical\
  .env.example                  # Repository-root environment variable template (copy to .env)
  backend/
    Dockerfile
    README.md                   # This backend documentation
    requirements.txt
    app/
      __init__.py
      main.py                   # FastAPI factory, lifespan lifecycle, CORS, exception handlers
      core/
        config.py               # Pydantic-settings config & safe path resolution
        dependencies.py         # Typed Request.app.state dependency accessors
        logging_config.py       # Structured privacy-aware logger
      db/
        mongodb.py              # AsyncMongoClient pool, live ping, index initialization
        repository.py           # AnalysisHistoryRepository CRUD & PHI/image exclusion
      models/
        model_manager.py        # DenseNet-121 load-once CPU manager & SHA-256 verification
      schemas/
        common.py               # Root, Health, Readiness, Error schemas
        model.py                # ModelInfoResponse & PreprocessingSpecSchema
        analysis.py             # AnalysisResponse & History CRUD schemas
        explain.py              # ExplainResponse & GradCAMStatisticsSchema
      services/
        preprocessing.py        # Canonical Phase 2 deterministic transform wrapper
        validation_service.py   # Bounded upload reader & fail-closed Phase 7 gate
        inference_service.py    # Inference orchestration & mandatory MongoDB persistence
        explainability_service.py # Thread-safe Grad-CAM attribution & PNG base64 encoding
      routes/
        health.py               # /, /health, /health/ready
        model.py                # /api/v1/model/info
        analyze.py              # /api/v1/analyze
        explain.py              # /api/v1/explain
        history.py              # /api/v1/history, /api/v1/history/{analysis_id}
      utils/
        errors.py               # Centralized exception classes & sanitized HTTP JSON handlers
```

---

## 3. Environment Setup & MongoDB Startup

### Install Dependencies (from repository root)
```powershell
& "D:\DL Project_Medical\.venv\Scripts\python.exe" -m pip install -r backend\requirements.txt
```

### Configure Environment Variables
Copy `.env.example` to `.env` (`.gitignore` excludes `.env`) and adjust as needed:
- `MONGODB_URI`: Local MongoDB (`mongodb://127.0.0.1:27017`) or MongoDB Atlas (`mongodb+srv://...`).
- `MONGODB_DATABASE`: Database name (default `medvision_ai`).
- `MONGODB_COLLECTION_HISTORY`: Collection name (default `analysis_history`).
- `MONGODB_MAX_POOL_SIZE`: Connection pool size (default `10`).
- `CORS_ORIGINS`: Comma-separated explicit origins (default includes `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:3000`, `http://127.0.0.1:3000`). Wildcards are rejected when credentials are enabled.
- `PYTORCH_CPU_THREADS`: CPU intra-op threads (default `4`).
- `MAX_CONCURRENT_INFERENCE`: Bounded simultaneous `/api/v1/analyze` execution slots (default `1`).
- `MAX_INFERENCE_QUEUE_WAITERS`: Maximum waiting requests before failing fast with HTTP `503 SERVICE_BUSY` (default `4`).
- `INFERENCE_ACQUIRE_TIMEOUT_SECONDS`: Bounded wait timeout for an inference capacity slot (default `15.0`).

### Verify Local MongoDB Is Running (Windows)
```powershell
Get-Service -Name "MongoDB"
```

### Start the Backend Server (from repository root)
```powershell
& "D:\DL Project_Medical\.venv\Scripts\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
- Swagger / OpenAPI Docs: `http://127.0.0.1:8000/docs`
- OpenAPI JSON Schema: `http://127.0.0.1:8000/openapi.json`

---

## 3A. Local-Only Security & Deployment Warning

> **IMPORTANT — LOCAL PROTOTYPE ONLY (DO NOT EXPOSE PUBLICLY):**
> - This backend is strictly intended for **local single-user development** (`HOST=127.0.0.1`).
> - It does **NOT** implement API authentication or authorization.
> - It does **NOT** implement request rate limiting.
> - It **MUST NOT** be exposed publicly on the internet or to untrusted LANs/networks.
> - Keep `HOST=127.0.0.1` for local development.
> - `CORS_ORIGINS` is a browser enforcement policy, **NOT** an authentication or access-control substitute.
> - Any public or multi-user deployment requires a dedicated security-hardening phase (authentication, RBAC, TLS termination, rate limiting, and authenticated MongoDB over TLS).

---

## 4. API Endpoints Overview

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service banner & `/docs` URL |
| `GET` | `/health` | Basic liveness check (does not require model/DB) |
| `GET` | `/health/ready` | Deep readiness check verifying model SHA-256 + live MongoDB ping (`200` or `503`) |
| `GET` | `/api/v1/model/info` | Loaded model metadata, label order, Grad-CAM layer, Phase 2 preprocessing spec |
| `POST` | `/api/v1/analyze` | Validate upload (fail-closed) -> Phase 2 preprocess -> DenseNet-121 scores -> persist in MongoDB |
| `POST` | `/api/v1/explain` | Validate upload (fail-closed) -> Grad-CAM (`model.features.norm5`) -> PNG base64 overlay |
| `GET` | `/api/v1/history` | Paginated MongoDB analysis history (`limit`, `offset`, newest first) |
| `GET` | `/api/v1/history/{analysis_id}` | Single persisted analysis record (`404` if missing) |
| `DELETE` | `/api/v1/history/{analysis_id}` | Delete single persisted analysis record |

---

## 5. MongoDB Storage & Privacy Policy

- **Stored in MongoDB (`analysis_history`):** `analysis_id` (unique index), `created_at` (UTC, descending index), `model_name`, `model_version`, `prediction_labels`, 4 `predictions` scores (`raw_logit`, `score`), `validation_status`, `screening_decision`, `inference_eligible`, `preprocessing_spec`, `execution_status`, `processing_duration_ms`, and sanitized non-identifying acquisition metadata.
- **Strictly Excluded from MongoDB:** Original X-ray images, raw bytes, DICOM files, base64 image overlays, and patient PHI (`PatientName`, `PatientID`, etc.).

---

## 6. Test Commands

Run Phase 8 unit, MongoDB, API, and security tests:
```powershell
& "D:\DL Project_Medical\.venv\Scripts\python.exe" -m unittest tests/test_phase8_unit_and_preprocessing.py tests/test_phase8_mongodb.py tests/test_phase8_api_and_security.py -v
```
