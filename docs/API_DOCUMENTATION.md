# API Documentation — MedVision AI (FastAPI)

**Base URL (Local Default):** `http://127.0.0.1:8000`  
**Interactive OpenAPI Docs:** `GET /docs`  
**Versioned Prefix:** `/api/v1`

---

## 1. Operational Health & Model Metadata

### `GET /`
Returns service banner, version (`0.8.0`), Swagger path (`/docs`), and non-clinical scope notice.

### `GET /health`
Always returns `200 OK` if the ASGI server is alive (`status`, `python_version`, `platform`, `device_target: "cpu"`).

### `GET /health/ready`
Verifies both `DenseNetModelManager.is_ready` (SHA-256 verified) and live `MongoDBManager.ping()`. Returns `200 OK` (`status: "ready"`) or `503 Service Unavailable` (`status: "not_ready"` with non-sensitive failure details).

### `GET /api/v1/model/info`
Returns loaded checkpoint metadata (`DenseNet-121`, `baseline_epoch1`, `6,957,956` parameters), SHA-256, `label_order`, `gradcam_target_layer` (`model.features.norm5`), and the exact `preprocessing` contract (`224x224`, `mean=[0.50591]*3`, `std=[0.25116]*3`).

---

## 2. Authentication & Session Routes

When `AUTH_REQUIRED=true` (fail-closed default; enforced in `staging`/`production`), protected endpoints require header `Authorization: Bearer <token>`.

### `POST /api/v1/auth/register` -> `201 Created`
JSON body: `{ "username": "...", "email": "...", "password": "..." }` (`password >= 8 chars`). Returns `AuthTokenResponse` (`access_token`, `expires_in_seconds`, `user`).

### `POST /api/v1/auth/login` -> `200 OK`
JSON body: `{ "identifier": "<username_or_email>", "password": "..." }`. Verifies salted `scrypt` password and issues HMAC-SHA256 JWT.

### `GET /api/v1/auth/status` & `GET /api/v1/auth/me`
Inspect session authentication enforcement and authenticated `UserProfileSchema`.

### `POST /api/v1/auth/logout`
Stateless client guidance endpoint instructing clients to discard their local Bearer token. *(No server-side `jti` token blocklist is currently implemented.)*

---

## 3. Radiograph Validation, Inference & Grad-CAM

### `POST /api/v1/validate`
**Content-Type:** `multipart/form-data` (`file`)  
Runs Phase 7 validation and screening without inference or database writes. Returns `ValidateUploadResponse` with `inference_available`, `eligibility_status`, `semantic_eligibility` (`UNVERIFIED` for PNG/JPEG), `inference_mode`, `validation_summary` (sanitized), and `privacy_notice`.

### `POST /api/v1/analyze`
**Content-Type:** `multipart/form-data` (`file`)  
1. Checks model readiness and acquires bounded async concurrency slot (`max_concurrent_inference=1`).
2. Streams up to `max_upload_bytes`, validates & strips PHI, preprocesses (`224x224`), runs DenseNet-121 CPU inference.
3. Caches result temporarily in `TemporaryResultStore` (`persisted_in_database: false`) returning `result_id`, `save_token`, `predictions` (`raw_logit`, `score`, `score_type: "sigmoid_model_output"`), `timings_ms` (`validation_ms`, `preprocessing_ms`, `inference_ms`, `total_pipeline_ms`), and disclaimer.

### `POST /api/v1/explain`
**Content-Type:** `multipart/form-data` (`file`, `target_class`, `alpha` default `0.40`)  
Validates `target_class` (`Cardiomegaly | Effusion | Pneumonia | Pneumothorax`) and `alpha` (`[0.05, 0.95]`) **before** buffering upload bytes. Returns `ExplainResponse` containing `overlay_image_base64` (`PNG`), `cam_statistics`, `raw_logit`, `model_score`, and disclaimer.

---

## 4. Explicit History Persistence & Telemetry

### `POST /api/v1/history/save`
JSON body: `{ "result_id": "...", "save_token": "..." }`  
Verifies token & `owner_id`, persists sanitized metadata into MongoDB `analysis_history`, and handles retries idempotently (`already_saved: true`). Never accepts client-supplied prediction scores.

### `GET /api/v1/history?limit=20&offset=0`
Returns paginated owner-scoped records (`HistoryItemSchema`), skipping and logging any malformed documents defensively.

### `GET /api/v1/history/{analysis_id}` & `DELETE /api/v1/history/{analysis_id}`
Retrieves or deletes a single owner-scoped analysis record (`403 FORBIDDEN_ACCESS` if owned by another account, `404` if missing).

### `GET /api/v1/metrics`
Restricted strictly to accounts holding an operator/admin role (`METRICS_ALLOWED_ROLES`). Returns non-PHI request totals, auth/rate-limit counters, concurrency snapshot, and temporary-store entry count.

---

## 5. Structured Error Format

All errors conform to `ErrorResponse` without Python tracebacks or secrets:
```json
{
  "status": "error",
  "error_code": "SERVICE_BUSY",
  "message": "...",
  "details": {},
  "timestamp_utc": "..."
}
```
Representative codes: `FILE_TOO_LARGE` (`413`), `UNSUPPORTED_MEDIA_TYPE` (`415`), `DEGENERATE_IMAGE` / `INCOMPATIBLE_MODALITY` (`422`), `AUTHENTICATION_REQUIRED` (`401`), `FORBIDDEN_ACCESS` (`403`), `RATE_LIMIT_EXCEEDED` (`429`), `SERVICE_BUSY` (`503`), `MODEL_NOT_READY` (`503`).
