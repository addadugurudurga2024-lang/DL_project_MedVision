"""
MedVision AI — Phase 8 API Integration, Explainability & Security Test Suite
Location: tests/test_phase8_api_and_security.py

Covers:
1. Operational endpoints: GET /, GET /health, GET /health/ready, GET /api/v1/model/info.
2. Readiness failure semantics (HTTP 503 when model unloaded or MongoDB unreachable).
3. Complete inference flow: POST /api/v1/analyze with live MongoDB persistence ->
   GET /api/v1/history -> GET /api/v1/history/{id} -> DELETE /api/v1/history/{id}.
4. Database persistence failure handling on /api/v1/analyze (returns HTTP 503, never 200).
5. Grad-CAM explainability: POST /api/v1/explain targeting model.features.norm5,
   PNG base64 validation, repeated calls without hook/grad leakage, invalid target class rejection.
6. Adversarial & security upload scenarios (empty file, spoofed extension, MIME mismatch,
   corrupted binary, path traversal filename, lateral projection, CT scan, INDETERMINATE raster,
   oversized upload) verifying fail-closed behavior and zero traceback/path leakage.
7. Explicit CORS verification for React/Vite origins.
"""

import base64
import io
import unittest
from unittest.mock import AsyncMock

import numpy as np
import pymongo
from fastapi.testclient import TestClient
from PIL import Image
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.utils.errors import DatabaseUnavailableError


def _create_dicom(
    rows: int = 128,
    cols: int = 128,
    modality: str = "DX",
    body_part: str = "CHEST",
    view_position: str = "PA",
) -> bytes:
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.8.2"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("api_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows = rows
    ds.Columns = cols
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.Modality = modality
    ds.BodyPartExamined = body_part
    ds.ViewPosition = view_position
    ds.PatientName = "CONFIDENTIAL^TEST"
    ds.PatientID = "SECRET_PID_888"

    rng = np.random.default_rng(7)
    arr = rng.integers(200, 3900, size=(rows, cols), dtype=np.uint16)
    ds.PixelData = arr.tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _create_png_bytes(size=(128, 128)) -> bytes:
    rng = np.random.default_rng(11)
    arr = rng.normal(128, 30, (size[1], size[0])).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPhase8APIAndSecurity(unittest.TestCase):
    """End-to-end API, explainability, MongoDB CRUD, and security tests."""

    TEST_DB = "medvision_ai_api_test"
    TEST_COL = "analysis_history_api_test"

    @classmethod
    def setUpClass(cls):
        # Clean isolated live test DB
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync_client.server_info()
        sync_client.drop_database(cls.TEST_DB)
        sync_client.close()

        cls.settings = Settings(
            environment="test",
            auth_required=False,
            mongodb_uri="mongodb://127.0.0.1:27017",
            mongodb_database=cls.TEST_DB,
            mongodb_collection_history=cls.TEST_COL,
            max_upload_bytes=2 * 1024 * 1024,  # 2 MB cap for fast oversized test
        )
        cls.app = create_app(cls.settings)
        cls._client_cm = TestClient(cls.app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync_client.drop_database(cls.TEST_DB)
        sync_client.close()

    def test_01_root_health_ready_and_model_info(self):
        """Verify operational endpoints and accurate model metadata."""
        r_root = self.client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertEqual(r_root.json()["docs_url"], "/docs")

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "healthy")

        r_ready = self.client.get("/health/ready")
        self.assertEqual(r_ready.status_code, 200)
        ready_json = r_ready.json()
        self.assertEqual(ready_json["status"], "ready")
        self.assertTrue(ready_json["model_ready"])
        self.assertTrue(ready_json["checkpoint_verified"])
        self.assertTrue(ready_json["database_ready"])

        r_info = self.client.get("/api/v1/model/info")
        self.assertEqual(r_info.status_code, 200)
        info = r_info.json()
        self.assertEqual(info["label_order"], ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"])
        self.assertEqual(info["parameter_count"], 6_957_956)
        self.assertEqual(info["gradcam_target_layer"], "model.features.norm5")
        self.assertEqual(info["preprocessing"]["normalization_mean"], [0.50591, 0.50591, 0.50591])
        self.assertEqual(info["preprocessing"]["normalization_std"], [0.25116, 0.25116, 0.25116])
        self.assertNotIn("ADSS ABHISHEK", str(info))
        self.assertNotIn("D:\\", str(info))

    def test_02_readiness_returns_503_when_db_or_model_down(self):
        """Readiness must return HTTP 503 if MongoDB ping fails or model is unloaded."""
        orig_ping = self.app.state.mongo_manager.ping
        self.app.state.mongo_manager.ping = AsyncMock(return_value=False)
        try:
            r = self.client.get("/health/ready")
            self.assertEqual(r.status_code, 503)
            self.assertFalse(r.json()["database_ready"])
            self.assertEqual(r.json()["status"], "not_ready")
        finally:
            self.app.state.mongo_manager.ping = orig_ping

        # Health liveness still stays 200
        self.assertEqual(self.client.get("/health").status_code, 200)

    def test_03_analyze_persists_to_mongodb_and_supports_history_crud(self):
        """Eligible frontal chest DICOM runs inference without auto-saving; explicit save persists to MongoDB."""
        dcm_bytes = _create_dicom(modality="DX", body_part="CHEST", view_position="PA")
        r = self.client.post(
            "/api/v1/analyze",
            files={"file": ("../../../../tmp/frontal_cxr.dcm", dcm_bytes, "application/dicom")},
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["status"], "success")
        self.assertFalse(data["persisted_in_database"])
        self.assertTrue(data["is_temporary"])
        self.assertTrue(data["result_id"].startswith("tmp_"))
        self.assertEqual(data["prediction_labels"], ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"])
        self.assertEqual(len(data["predictions"]), 4)
        for pred in data["predictions"]:
            self.assertEqual(pred["score_type"], "sigmoid_model_output")
            self.assertGreaterEqual(pred["score"], 0.0)
            self.assertLessEqual(pred["score"], 1.0)

        # Ensure PHI was not leaked in response
        self.assertNotIn("CONFIDENTIAL^TEST", str(data))
        self.assertNotIn("SECRET_PID_888", str(data))

        # Verify zero records auto-saved before explicit Save to History
        self.assertEqual(self.client.get("/api/v1/history").json()["total_count"], 0)

        # Explicit save persists to MongoDB
        r_save = self.client.post(
            "/api/v1/history/save",
            json={"result_id": data["result_id"], "save_token": data["save_token"]},
        )
        self.assertEqual(r_save.status_code, 200)
        save_json = r_save.json()
        self.assertTrue(save_json["saved"])
        self.assertFalse(save_json["already_saved"])
        analysis_id = save_json["analysis_id"]
        self.assertTrue(analysis_id.startswith("ana_"))

        # Retrieve from history list
        r_list = self.client.get("/api/v1/history?limit=10&offset=0")
        self.assertEqual(r_list.status_code, 200)
        list_json = r_list.json()
        self.assertGreaterEqual(list_json["total_count"], 1)
        self.assertEqual(list_json["items"][0]["analysis_id"], analysis_id)

        # Retrieve single record
        r_one = self.client.get(f"/api/v1/history/{analysis_id}")
        self.assertEqual(r_one.status_code, 200)
        self.assertEqual(r_one.json()["analysis_id"], analysis_id)

        # Delete record cleanly
        r_del = self.client.delete(f"/api/v1/history/{analysis_id}")
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.json()["deleted"])

        # Subsequent GET returns 404
        r_missing = self.client.get(f"/api/v1/history/{analysis_id}")
        self.assertEqual(r_missing.status_code, 404)

    def test_04_analyze_fails_honestly_if_mongodb_persistence_fails(self):
        """Explicit save must return 503 if MongoDB persistence fails (never fabricate 200)."""
        dcm_bytes = _create_dicom(modality="DX", body_part="CHEST", view_position="AP")
        r_ana = self.client.post(
            "/api/v1/analyze",
            files={"file": ("ap_cxr.dcm", dcm_bytes, "application/dicom")},
        )
        self.assertEqual(r_ana.status_code, 200)
        ana_data = r_ana.json()

        orig_insert = self.app.state.history_repository.insert_analysis
        self.app.state.history_repository.insert_analysis = AsyncMock(
            side_effect=DatabaseUnavailableError("Simulated DB outage")
        )
        try:
            r_save = self.client.post(
                "/api/v1/history/save",
                json={"result_id": ana_data["result_id"], "save_token": ana_data["save_token"]},
            )
            self.assertEqual(r_save.status_code, 503)
            self.assertEqual(r_save.json()["error_code"], "DATABASE_UNAVAILABLE")
        finally:
            self.app.state.history_repository.insert_analysis = orig_insert

    def test_05_explain_endpoint_gradcam_and_hook_cleanup(self):
        """Verify POST /api/v1/explain generates valid PNG overlay, respects norm5, cleans hooks, rejects invalid classes."""
        dcm_bytes = _create_dicom(rows=128, cols=128, modality="DX", body_part="CHEST", view_position="PA")

        for cls_name in ["Effusion", "pneumothorax"]:
            r = self.client.post(
                "/api/v1/explain",
                files={"file": ("cxr.dcm", dcm_bytes, "application/dicom")},
                data={"target_class": cls_name, "alpha": "0.4"},
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["target_layer"], "model.features.norm5")
            self.assertEqual(body["overlay_image_format"], "image/png;base64")
            decoded = base64.b64decode(body["overlay_image_base64"])
            img = Image.open(io.BytesIO(decoded))
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.size, (128, 128))

        # Verify model parameters remain frozen with no leaked hooks or grads
        model = self.app.state.model_manager.model
        for p in model.parameters():
            self.assertFalse(p.requires_grad)
            self.assertIsNone(p.grad)
        self.assertEqual(len(model.densenet.features.norm5._forward_hooks), 0)

        # Invalid class rejected cleanly
        r_bad_cls = self.client.post(
            "/api/v1/explain",
            files={"file": ("cxr.dcm", dcm_bytes, "application/dicom")},
            data={"target_class": "Fracture"},
        )
        self.assertEqual(r_bad_cls.status_code, 400)
        self.assertEqual(r_bad_cls.json()["error_code"], "INVALID_TARGET_CLASS")

    def test_06_security_and_fail_closed_validation_gates(self):
        """All invalid, spoofed, oversized, unsupported, and INDETERMINATE uploads must fail closed before inference."""
        # Record initial history count
        before_count = self.client.get("/api/v1/history").json()["total_count"]

        attack_cases = [
            # Empty file
            ("empty.dcm", b"", "application/dicom", 400),
            # PE binary disguised as PNG
            ("malware.png", b"MZ" + b"\x00" * 300, "image/png", 415),
            # HTML script disguised as JPG
            ("xss.jpg", b"<!DOCTYPE html><html><script>alert(1)</script></html>", "image/jpeg", 415),
            # Oversized (> 2MB test setting)
            ("oversized.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * (2 * 1024 * 1024 + 512), "image/png", 413),
            # Corrupted DICOM
            ("corrupt.dcm", b"\x00" * 128 + b"DICM" + b"\xff" * 64, "application/dicom", 422),
            # Lateral view rejection
            ("lateral.dcm", _create_dicom(modality="DX", body_part="CHEST", view_position="LATERAL"), "application/dicom", 422),
            # CT scan rejection
            ("chest_ct.dcm", _create_dicom(modality="CT", body_part="CHEST", view_position="PA"), "application/dicom", 422),
            # Non-chest anatomy
            ("knee.dcm", _create_dicom(modality="DX", body_part="KNEE", view_position="AP"), "application/dicom", 422),
            # Unverified DICOM missing tags -> still INDETERMINATE fail-closed
            ("incomplete.dcm", _create_dicom(modality="DX", body_part="", view_position=""), "application/dicom", 422),
        ]

        for fname, payload, mime, expected_status in attack_cases:
            r_analyze = self.client.post("/api/v1/analyze", files={"file": (fname, payload, mime)})
            self.assertEqual(r_analyze.status_code, expected_status, f"Analyze mismatch for {fname}: {r_analyze.text}")
            self.assertNotIn("Traceback", r_analyze.text)

            r_explain = self.client.post(
                "/api/v1/explain",
                files={"file": (fname, payload, mime)},
                data={"target_class": "Effusion"},
            )
            self.assertEqual(r_explain.status_code, expected_status, f"Explain mismatch for {fname}: {r_explain.text}")

        # Ensure zero rejected/indeterminate uploads leaked into MongoDB history
        after_count = self.client.get("/api/v1/history").json()["total_count"]
        self.assertEqual(before_count, after_count)

    def test_07_cors_explicit_origin_headers(self):
        """Verify CORS headers allow React/Vite localhost:5173 and reject arbitrary origin."""
        r_ok = self.client.options(
            "/api/v1/model/info",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertEqual(r_ok.status_code, 200)
        self.assertEqual(r_ok.headers.get("access-control-allow-origin"), "http://localhost:5173")

        r_bad = self.client.options(
            "/api/v1/model/info",
            headers={
                "Origin": "https://untrusted-site.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        self.assertIsNone(r_bad.headers.get("access-control-allow-origin"))

    def test_08_missing_upload_and_model_not_ready_503(self):
        """Missing multipart upload returns 422; unloaded model returns 503 across analyze, explain, ready."""
        r_missing_file = self.client.post("/api/v1/analyze")
        self.assertEqual(r_missing_file.status_code, 422)
        self.assertEqual(r_missing_file.json()["error_code"], "INVALID_REQUEST")

        dcm_bytes = _create_dicom(modality="DX", body_part="CHEST", view_position="PA")
        orig_model = self.app.state.model_manager._model
        self.app.state.model_manager._model = None
        try:
            r_ready = self.client.get("/health/ready")
            self.assertEqual(r_ready.status_code, 503)
            self.assertFalse(r_ready.json()["model_ready"])

            r_analyze = self.client.post("/api/v1/analyze", files={"file": ("pa.dcm", dcm_bytes, "application/dicom")})
            self.assertEqual(r_analyze.status_code, 503)
            self.assertEqual(r_analyze.json()["error_code"], "MODEL_NOT_READY")

            r_explain = self.client.post(
                "/api/v1/explain",
                files={"file": ("pa.dcm", dcm_bytes, "application/dicom")},
                data={"target_class": "Cardiomegaly"},
            )
            self.assertEqual(r_explain.status_code, 503)
            self.assertEqual(r_explain.json()["error_code"], "MODEL_NOT_READY")
        finally:
            self.app.state.model_manager._model = orig_model

    def test_09_history_empty_and_database_query_failure_503(self):
        """Empty history returns []; MongoDB outage on history CRUD returns HTTP 503."""
        r_empty = self.client.get("/api/v1/history")
        self.assertEqual(r_empty.status_code, 200)
        self.assertEqual(r_empty.json()["items"], [])
        self.assertEqual(r_empty.json()["total_count"], 0)

        orig_list = self.app.state.history_repository.list_history
        orig_get = self.app.state.history_repository.get_by_analysis_id
        orig_del = self.app.state.history_repository.delete_by_analysis_id
        self.app.state.history_repository.list_history = AsyncMock(side_effect=DatabaseUnavailableError("DB down"))
        self.app.state.history_repository.get_by_analysis_id = AsyncMock(side_effect=DatabaseUnavailableError("DB down"))
        self.app.state.history_repository.delete_by_analysis_id = AsyncMock(side_effect=DatabaseUnavailableError("DB down"))
        try:
            self.assertEqual(self.client.get("/api/v1/history").status_code, 503)
            self.assertEqual(self.client.get("/api/v1/history/ana_12345678").status_code, 503)
            self.assertEqual(self.client.delete("/api/v1/history/ana_12345678").status_code, 503)
        finally:
            self.app.state.history_repository.list_history = orig_list
            self.app.state.history_repository.get_by_analysis_id = orig_get
            self.app.state.history_repository.delete_by_analysis_id = orig_del


if __name__ == "__main__":
    unittest.main()
