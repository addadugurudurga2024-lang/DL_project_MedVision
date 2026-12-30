# System Architecture — MedVision AI (RADiX)

This document describes the 7-layer architecture implemented across `frontend/`, `backend/`, `ml/`, `src/`, `nginx/`, and MongoDB. All components, symbols, and flows below map directly to existing repository code.

---

## 1. High-Level System Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1: Frontend (React 18 + TypeScript + Vite)"]
        UI["AppShell, Pages & Components"]
        Client["apiClient.ts (Bearer JWT + Session Storage + Structured Error Mapper)"]
    end

    subgraph L2["Layer 2: FastAPI API & Security Middleware"]
        MW["SecurityHeadersAndObservabilityMiddleware + SlidingWindowRateLimiter"]
        Routes["Routes: health, model, auth, validate, analyze, explain, history, metrics"]
    end

    subgraph L3["Layer 3: Application Services"]
        ValSvc["ValidationService (read_bounded_upload + PHI scrubbing)"]
        InfSvc["InferenceService (Bounded Async Semaphore + Timing Telemetry)"]
        ExpSvc["ExplainabilityService (Param Pre-Check + Grad-CAM Invocation)"]
        AuthSvc["AuthService (scrypt + HS256 JWT + RBAC)"]
        TmpStore["TemporaryResultStore (Bounded In-Memory TTL + save_token)"]
    end

    subgraph L4["Layer 4: ML Inference Core"]
        Prep["Phase 2 Preprocessing (224x224 RGB, mean=0.50591, std=0.25116)"]
        Mgr["DenseNetModelManager (CPU Singleton + SHA-256 Verification)"]
    end

    subgraph L5["Layer 5: Explainability & Validation Engines"]
        V4["4-Tier Validation Pipeline (src/validation/)"]
        CAM["DenseNetGradCAM (src/explainability/gradcam.py @ model.features.norm5)"]
    end

    subgraph L6["Layer 6: Persistence (MongoDB)"]
        Repo["AnalysisHistoryRepository (Nested Sanitization + owner_id Filter)"]
        ColUsers["Collection: users"]
        ColHist["Collection: analysis_history (Sanitized Scores & Metadata Only)"]
    end

    UI --> Client
    Client -->|HTTP REST JSON / Multipart| MW
    MW --> Routes
    Routes --> AuthSvc
    Routes --> ValSvc
    Routes --> InfSvc
    Routes --> ExpSvc
    Routes --> TmpStore
    ValSvc --> V4
    InfSvc --> ValSvc
    InfSvc --> Prep
    InfSvc --> Mgr
    InfSvc --> TmpStore
    ExpSvc --> ValSvc
    ExpSvc --> Prep
    ExpSvc --> Mgr
    ExpSvc --> CAM
    Routes --> Repo
    AuthSvc --> ColUsers
    Repo --> ColHist
```

---

## 2. Detailed Layer Breakdown

### Layer 1: Frontend (`frontend/src/`)
- **Routing (`app/router.tsx`):** Provides pages for `DashboardPage`, `NewAnalysisPage`, `AnalysisResultPage`, `HistoryPage`, `ModelLabPage`, `ProjectJourneyPage`, `SystemPage`, and `AboutPage`.
- **State Providers:** `AuthContext.tsx` manages session JWT state (`sessionStorage`), while `BackendStatusContext.tsx` polls `/health`, `/health/ready`, and `/api/v1/model/info` cleanly to reflect Connecting, Warming Up, Ready, or Offline states without duplicating browser latency vs server timings.
- **Scientific Guardrails:** `validationPerformance.ts` joins live scores against Phase 5.3 validation context; `researchSummary.ts` renders deterministic non-diagnostic summaries; `gradCamState.ts` decouples displayed heatmap class from selected class and displays `"Original image unavailable"` when reopening MongoDB records without an attached local file.

### Layer 2: API Layer (`backend/app/main.py`, `routes/`)
- **Lifespan Management:** Instantiates `DenseNetModelManager`, `MongoDBManager`, `ValidationService`, `AuthService`, `TemporaryResultStore`, `InferenceService`, and `ExplainabilityService` once at startup and cleanly releases resources on shutdown.
- **Middleware (`core/security_middleware.py`):** Attaches `X-Request-ID`, OWASP response headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `X-XSS-Protection`, `Cache-Control: no-store` on `/api/`), non-PHI `ObservabilityMetrics`, and in-memory `SlidingWindowRateLimiter` keyed by `_resolve_client_ip()`.

### Layer 3: Application Services (`backend/app/services/`)
- **Upload Protection (`read_bounded_upload`):** Streams `UploadFile` in chunks against `max_upload_bytes` (`52,428,800` bytes ceiling) before passing bytes into CPU processing.
- **Concurrency Control (`InferenceService.acquire_inference_slot`):** Uses a per-event-loop `asyncio.Semaphore(max_concurrent_inference=1)` and `max_inference_queue_waiters=4` (`ServiceBusyError` -> HTTP `503`) before buffering upload bytes in `/api/v1/analyze`. Guarantees semaphore release in `finally` across success, exception, timeout, and cancellation.
- **Explicit Save Separation:** `/api/v1/analyze` stores completed sanitized results exclusively in `TemporaryResultStore` with a short-lived `result_id` + `save_token`. Only explicit calls to `POST /api/v1/history/save` persist records to MongoDB.

### Layer 4: ML Inference (`backend/app/models/model_manager.py`, `ml/`)
- Reconstructs `DenseNet121MultiLabel(num_classes=4, pretrained=False, dropout_rate=0.0)` (`weights=None`, `6,957,956` parameters).
- Computes SHA-256 of `MODEL_CHECKPOINT_REL_PATH` and fails readiness unless it matches `EXPECTED_CHECKPOINT_SHA256`.
- Runs CPU forward inference inside `torch.inference_mode()` (`requires_grad=False`) returning 4 raw logits and element-wise sigmoids in exact class order `["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"]`.

### Layer 5: Explainability & Validation (`src/explainability/`, `src/validation/`)
- **Validation Pipeline:** Executes Tier 1 magic-byte/MIME validation (`file_validator.py`), Tier 2 raster/DICOM safe decoding + VOI-LUT windowing + PHI scrubbing (`image_decoder.py`, `dicom_validator.py`), and Tier 3 content screening (`content_screening.py`).
- **Grad-CAM (`DenseNetGradCAM`):** Registers forward/backward hooks on `model.features.norm5`, temporarily enables gradient computation strictly for the explain pass inside a lock-free `eval()` tensor pass, computes channel weights via global average gradients, applies `ReLU`, normalizes `[0, 1]`, resizes bilinearly (`INTER_LINEAR`), blends with `COLORMAP_JET`, and base64-encodes a PNG overlay.

### Layer 6: Persistence (`backend/app/db/`)
- **`users` collection:** Stores `user_id`, `username`, `email`, salted `scrypt$16384$8$1$` password hash, `role`, and UTC timestamps.
- **`analysis_history` collection:** Recursively strips any key normalizing to `FORBIDDEN_PERSISTENCE_KEYS` (raw bytes, base64 overlays, patient identifiers, accession numbers, study/series UIDs) and drops `bytes`/`bytearray`/`memoryview` values at any nesting depth before `insert_one()`.

### Layer 7: Security & Privacy Boundaries
- Production/staging mode (`config.py`) fails closed at startup unless `AUTH_REQUIRED=true`, strong `JWT_SECRET_KEY` (`>=32` chars, non-placeholder), `RATE_LIMIT_ENABLED=true`, and explicit non-wildcard `CORS_ORIGINS` are configured.
- `/api/v1/metrics` enforces operator/admin DB role via `require_operator_user`.

---

## 3. End-to-End Prediction & Explicit Save Sequence

```mermaid
sequenceDiagram
    autonumber
    participant UI as React Frontend
    participant API as FastAPI /analyze & /history/save
    participant Val as Validation & Content Screening
    participant ML as Preprocessing + DenseNet-121
    participant Store as TemporaryResultStore
    participant DB as MongoDB

    UI->>API: POST /api/v1/validate (File)
    API->>Val: Tier 1-3 Validation (No inference)
    Val-->>UI: technical_status, semantic_eligibility, privacy_notice

    UI->>API: POST /api/v1/analyze (File + Bearer JWT)
    API->>API: acquire_inference_slot() [Semaphore=1, MaxWait=4]
    API->>Val: read_bounded_upload() + validate & strip PHI
    Val->>ML: Canonical 224x224 RGB tensor (mean=0.50591, std=0.25116)
    ML-->>API: 4 logits + 4 sigmoid scores + timings_ms
    API->>Store: Store sanitized record (result_id, save_token, owner_id)
    API-->>UI: 200 OK (persisted_in_database=false)

    Note over UI,DB: Explicit user action required before DB write
    UI->>API: POST /api/v1/history/save {result_id, save_token}
    API->>Store: Verify owner_id + save_token
    API->>DB: insert_analysis() after recursive PHI sanitization
    DB-->>API: Persisted document
    API-->>UI: 200 OK (analysis_id, saved=true, already_saved idempotency)
```

---

## 4. On-Demand Grad-CAM Sequence

```mermaid
sequenceDiagram
    autonumber
    participant UI as GradCamWorkspace.tsx
    participant API as POST /api/v1/explain
    participant Exp as ExplainabilityService
    participant CAM as DenseNetGradCAM (norm5)

    Note over UI: Explicit click only; switching target class never auto-runs CPU pass
    UI->>API: Form(file, target_class, alpha) + Bearer JWT
    API->>Exp: validate_parameters(target_class, alpha) BEFORE buffering upload
    Exp-->>API: canonical_class, validated alpha in [0.05, 0.95]
    API->>API: read_bounded_upload(max_bytes)
    API->>Exp: explain_upload()
    Exp->>Exp: Phase 7 validation + Phase 2 preprocessing tensor
    Exp->>CAM: generate_cam(tensor, target_class, original_image, alpha)
    CAM-->>Exp: base64 PNG overlay + raw_logit + model_score + cam_statistics
    Exp-->>UI: 200 OK ExplainResponse (disclaimer + stats + overlay)
```
