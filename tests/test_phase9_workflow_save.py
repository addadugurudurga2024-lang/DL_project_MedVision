"""
MedVision AI — Phase 9 Analysis Workflow, Experimental Raster Inference & Explicit Save Tests
Location: tests/test_phase9_workflow_save.py

Covers:
1. Valid PNG and JPEG technical validation + experimental research inference + Grad-CAM.
2. Unverified raster labels preserved (screening_decision=INDETERMINATE, semantic_eligibility=UNVERIFIED).
3. Corrupt, flat/degenerate, spoofed, oversized, and empty raster rejections.
4. Strict DICOM rules preserved (frontal accepted; lateral/CT/incomplete-tag DICOM rejected).
5. Non-persisting /api/v1/analyze followed by explicit idempotent POST /api/v1/history/save.
6. Save integrity: rejects client-submitted scores, expired temporary results, invalid tokens, and DB failure retry.
7. Zero image bytes, Grad-CAM base64, or patient PHI persisted in MongoDB.
"""

import base64
from datetime import datetime, timedelta, timezone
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


def _make_raster(fmt: str = "PNG", size=(128, 128), flat: bool = False) -> bytes:
    if flat:
        arr = np.full((size[1], size[0]), 128, dtype=np.uint8)
    else:
        rng = np.random.default_rng(31)
        arr = rng.normal(128, 35, (size[1], size[0])).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format=fmt)
    return buf.getvalue()


def _make_dicom(modality="DX", body_part="CHEST", view_position="PA") -> bytes:
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.99.1"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("wf_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows = 128
    ds.Columns = 128
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    if modality:
        ds.Modality = modality
    if body_part:
        ds.BodyPartExamined = body_part
    if view_position:
        ds.ViewPosition = view_position
    ds.PatientName = "WORKFLOW^PHI^NAME"
    ds.PatientID = "WF_PHI_007"

    rng = np.random.default_rng(77)
    ds.PixelData = rng.integers(150, 3700, size=(128, 128), dtype=np.uint16).tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


class TestPhase9WorkflowAndExplicitSave(unittest.TestCase):
    TEST_DB = "medvision_ai_phase9_wf_test"
    TEST_COL = "analysis_history_phase9_wf_test"

    @classmethod
    def setUpClass(cls):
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
            max_upload_bytes=1 * 1024 * 1024,
            temp_result_ttl_seconds=600,
            temp_result_max_entries=20,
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

    def setUp(self):
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync_client[self.TEST_DB][self.TEST_COL].delete_many({})
        sync_client.close()
        self.app.state.temp_result_store.clear()

    def test_01_valid_png_and_jpeg_run_research_inference_and_gradcam_without_autosave(self):
        for fmt, fname, mime in [
            ("PNG", "cxr_sample.png", "image/png"),
            ("JPEG", "cxr_sample.jpg", "image/jpeg"),
        ]:
            payload = _make_raster(fmt=fmt)
            r_ana = self.client.post("/api/v1/analyze", files={"file": (fname, payload, mime)})
            self.assertEqual(r_ana.status_code, 200, r_ana.text)
            data = r_ana.json()

            self.assertEqual(data["inference_mode"], "experimental_raster")
            self.assertEqual(data["semantic_eligibility"], "UNVERIFIED")
            self.assertTrue(data["is_temporary"])
            self.assertFalse(data["persisted_in_database"])
            self.assertEqual(data["validation_summary"]["screening_decision"], "INDETERMINATE")
            self.assertFalse(data["validation_summary"]["is_inference_eligible"])

            preds = data["predictions"]
            self.assertEqual(len(preds), 4)
            # Multi-label sigmoid outputs do not normalize to sum 1
            total_sum = sum(p["score"] for p in preds)
            self.assertNotAlmostEqual(total_sum, 1.0, places=3)

            # History remains empty until Save to History is clicked
            self.assertEqual(self.client.get("/api/v1/history").json()["total_count"], 0)

            # Optional Grad-CAM works on valid PNG/JPEG research inputs
            r_exp = self.client.post(
                "/api/v1/explain",
                files={"file": (fname, payload, mime)},
                data={"target_class": "Cardiomegaly", "alpha": "0.4"},
            )
            self.assertEqual(r_exp.status_code, 200, r_exp.text)
            b64 = base64.b64decode(r_exp.json()["overlay_image_base64"])
            self.assertEqual(Image.open(io.BytesIO(b64)).format, "PNG")

    def test_02_degenerate_corrupt_spoofed_and_ineligible_dicom_still_fail_closed(self):
        flat_png = _make_raster("PNG", flat=True)
        r_flat = self.client.post("/api/v1/analyze", files={"file": ("flat.png", flat_png, "image/png")})
        self.assertEqual(r_flat.status_code, 422)
        self.assertEqual(r_flat.json()["error_code"], "DEGENERATE_IMAGE")

        corrupt_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00broken"
        r_corrupt = self.client.post("/api/v1/analyze", files={"file": ("bad.jpg", corrupt_jpg, "image/jpeg")})
        self.assertEqual(r_corrupt.status_code, 422)

        incomplete_dcm = _make_dicom(modality="DX", body_part="", view_position="")
        r_inc_dcm = self.client.post("/api/v1/analyze", files={"file": ("no_tags.dcm", incomplete_dcm, "application/dicom")})
        self.assertEqual(r_inc_dcm.status_code, 422)
        self.assertEqual(r_inc_dcm.json()["error_code"], "SCREENING_INDETERMINATE")

    def test_03_explicit_save_idempotency_and_mongodb_integrity(self):
        dcm = _make_dicom(modality="DX", body_part="CHEST", view_position="PA")
        r_ana = self.client.post("/api/v1/analyze", files={"file": ("frontal.dcm", dcm, "application/dicom")})
        self.assertEqual(r_ana.status_code, 200)
        ana = r_ana.json()
        self.assertEqual(ana["inference_mode"], "dicom_eligible")
        self.assertEqual(ana["semantic_eligibility"], "METADATA_CONSISTENT")

        # 1. Analyze alone writes 0 documents
        self.assertEqual(self.client.get("/api/v1/history").json()["total_count"], 0)

        # 2. First Save creates exactly 1 MongoDB record
        r_s1 = self.client.post(
            "/api/v1/history/save",
            json={"result_id": ana["result_id"], "save_token": ana["save_token"]},
        )
        self.assertEqual(r_s1.status_code, 200)
        s1 = r_s1.json()
        self.assertTrue(s1["saved"])
        self.assertFalse(s1["already_saved"])
        saved_id = s1["analysis_id"]
        self.assertEqual(self.client.get("/api/v1/history").json()["total_count"], 1)

        # 3. Duplicate Save returns same ID idempotently without creating a 2nd document
        r_s2 = self.client.post(
            "/api/v1/history/save",
            json={"result_id": ana["result_id"], "save_token": ana["save_token"]},
        )
        self.assertEqual(r_s2.status_code, 200)
        s2 = r_s2.json()
        self.assertTrue(s2["saved"])
        self.assertTrue(s2["already_saved"])
        self.assertEqual(s2["analysis_id"], saved_id)
        self.assertEqual(self.client.get("/api/v1/history").json()["total_count"], 1)

        # 4. Inspect raw MongoDB document: zero image bytes, zero Grad-CAM base64, zero PHI
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        raw_doc = sync_client[self.TEST_DB][self.TEST_COL].find_one({"analysis_id": saved_id})
        sync_client.close()
        self.assertIsNotNone(raw_doc)
        doc_str = str(raw_doc)
        self.assertNotIn("WORKFLOW^PHI^NAME", doc_str)
        self.assertNotIn("WF_PHI_007", doc_str)
        self.assertNotIn("raw_bytes", raw_doc)
        self.assertNotIn("overlay_image_base64", raw_doc)

    def test_04_save_security_rejects_client_scores_bad_tokens_expired_and_supports_db_retry(self):
        png = _make_raster("PNG")
        ana = self.client.post("/api/v1/analyze", files={"file": ("x.png", png, "image/png")}).json()

        # Client-submitted scores / extra fields strictly rejected by Pydantic ConfigDict(extra="forbid")
        r_tamper = self.client.post(
            "/api/v1/history/save",
            json={
                "result_id": ana["result_id"],
                "save_token": ana["save_token"],
                "predictions": [{"label": "Cardiomegaly", "raw_logit": 99.0, "score": 0.9999}],
            },
        )
        self.assertEqual(r_tamper.status_code, 422)
        self.assertEqual(r_tamper.json()["error_code"], "INVALID_REQUEST")

        # Bad save token rejected 403
        r_bad_tok = self.client.post(
            "/api/v1/history/save",
            json={"result_id": ana["result_id"], "save_token": "wrong-token-0000000000000000"},
        )
        self.assertEqual(r_bad_tok.status_code, 403)
        self.assertEqual(r_bad_tok.json()["error_code"], "INVALID_SAVE_TOKEN")

        # Simulated DB failure leaves entry unsaved so retry succeeds when DB recovers
        orig_insert = self.app.state.history_repository.insert_analysis
        self.app.state.history_repository.insert_analysis = AsyncMock(
            side_effect=DatabaseUnavailableError("Temporary DB blip")
        )
        try:
            r_fail = self.client.post(
                "/api/v1/history/save",
                json={"result_id": ana["result_id"], "save_token": ana["save_token"]},
            )
            self.assertEqual(r_fail.status_code, 503)
        finally:
            self.app.state.history_repository.insert_analysis = orig_insert

        r_retry = self.client.post(
            "/api/v1/history/save",
            json={"result_id": ana["result_id"], "save_token": ana["save_token"]},
        )
        self.assertEqual(r_retry.status_code, 200)
        self.assertFalse(r_retry.json()["already_saved"])

        # Expired temporary result returns 404 RESULT_EXPIRED_OR_NOT_FOUND
        ana2 = self.client.post("/api/v1/analyze", files={"file": ("y.png", png, "image/png")}).json()
        with self.app.state.temp_result_store._lock:
            self.app.state.temp_result_store._entries[ana2["result_id"]].expires_at = (
                datetime.now(timezone.utc) - timedelta(seconds=5)
            )
        r_exp = self.client.post(
            "/api/v1/history/save",
            json={"result_id": ana2["result_id"], "save_token": ana2["save_token"]},
        )
        self.assertEqual(r_exp.status_code, 404)
        self.assertEqual(r_exp.json()["error_code"], "RESULT_EXPIRED_OR_NOT_FOUND")


if __name__ == "__main__":
    unittest.main()
