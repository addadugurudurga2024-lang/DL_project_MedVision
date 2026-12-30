"""
MedVision AI — Phase 9 Remediation: Validation Pre-Check Endpoint Regression Tests
Location: tests/test_phase9_validate_endpoint.py
"""

import io
import unittest

import numpy as np
import pymongo
from fastapi.testclient import TestClient
from PIL import Image
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian

from backend.app.core.config import Settings
from backend.app.main import create_app


def _make_dicom(modality="DX", body_part="CHEST", view_position="PA") -> bytes:
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.9.1"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("val_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows = 128
    ds.Columns = 128
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.Modality = modality
    ds.BodyPartExamined = body_part
    ds.ViewPosition = view_position
    ds.PatientName = "PRIVATE^PATIENT"
    ds.PatientID = "PRIVATE_ID_999"

    rng = np.random.default_rng(19)
    ds.PixelData = rng.integers(100, 3800, size=(128, 128), dtype=np.uint16).tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _make_png() -> bytes:
    rng = np.random.default_rng(23)
    arr = rng.normal(128, 30, (128, 128)).clip(0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


class TestPhase9ValidateEndpoint(unittest.TestCase):
    TEST_DB = "medvision_ai_phase9_val_test"
    TEST_COL = "analysis_history_phase9_val_test"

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

    def test_eligible_frontal_dicom_without_persisting_history(self):
        dcm = _make_dicom(modality="DX", body_part="CHEST", view_position="PA")
        res = self.client.post("/api/v1/validate", files={"file": ("frontal.dcm", dcm, "application/dicom")})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["inference_available"])
        self.assertEqual(data["eligibility_status"], "ELIGIBLE")
        self.assertIsNone(data["error_code"])
        self.assertTrue(data["validation_summary"]["is_inference_eligible"])
        self.assertNotIn("PRIVATE^PATIENT", str(data))
        self.assertNotIn("PRIVATE_ID_999", str(data))

        hist = self.client.get("/api/v1/history").json()
        self.assertEqual(hist["total_count"], 0)

    def test_png_returns_valid_decode_with_experimental_raster_research_mode(self):
        png = _make_png()
        res = self.client.post("/api/v1/validate", files={"file": ("sample.png", png, "image/png")})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["inference_available"])
        self.assertEqual(data["eligibility_status"], "EXPERIMENTAL_RASTER")
        self.assertEqual(data["semantic_eligibility"], "UNVERIFIED")
        self.assertEqual(data["inference_mode"], "experimental_raster")
        self.assertIsNone(data["error_code"])
        self.assertTrue(data["validation_summary"]["is_valid"])
        self.assertEqual(data["validation_summary"]["image_dimensions"], {"width": 128, "height": 128})
        self.assertEqual(data["validation_summary"]["screening_decision"], "INDETERMINATE")
        self.assertFalse(data["validation_summary"]["is_inference_eligible"])

        # /analyze permits experimental raster research inference without auto-saving
        analyze_res = self.client.post("/api/v1/analyze", files={"file": ("sample.png", png, "image/png")})
        self.assertEqual(analyze_res.status_code, 200)
        ana = analyze_res.json()
        self.assertEqual(ana["inference_mode"], "experimental_raster")
        self.assertEqual(ana["semantic_eligibility"], "UNVERIFIED")
        self.assertFalse(ana["persisted_in_database"])
        self.assertEqual(self.client.get("/api/v1/history").json()["total_count"], 0)

    def test_lateral_dicom_rejected(self):
        dcm = _make_dicom(modality="DX", body_part="CHEST", view_position="LATERAL")
        res = self.client.post("/api/v1/validate", files={"file": ("lat.dcm", dcm, "application/dicom")})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["inference_available"])
        self.assertEqual(data["eligibility_status"], "REJECTED")
        self.assertEqual(data["error_code"], "UNSUPPORTED_PROJECTION")
        self.assertFalse(data["validation_summary"]["is_inference_eligible"])

    def test_ct_modality_rejected(self):
        dcm = _make_dicom(modality="CT", body_part="CHEST", view_position="PA")
        res = self.client.post("/api/v1/validate", files={"file": ("ct.dcm", dcm, "application/dicom")})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertFalse(data["inference_available"])
        self.assertEqual(data["eligibility_status"], "REJECTED")
        self.assertEqual(data["error_code"], "INCOMPATIBLE_MODALITY")

    def test_empty_invalid_and_oversized_uploads(self):
        empty_res = self.client.post("/api/v1/validate", files={"file": ("empty.dcm", b"", "application/dicom")})
        self.assertEqual(empty_res.status_code, 200)
        self.assertFalse(empty_res.json()["inference_available"])
        self.assertEqual(empty_res.json()["error_code"], "FILE_EMPTY")

        bad_res = self.client.post("/api/v1/validate", files={"file": ("fake.png", b"not-an-image", "image/png")})
        self.assertEqual(bad_res.status_code, 200)
        self.assertFalse(bad_res.json()["inference_available"])
        self.assertEqual(bad_res.json()["error_code"], "UNSUPPORTED_FORMAT")

        oversize_res = self.client.post(
            "/api/v1/validate",
            files={"file": ("big.dcm", b"\x00" * (1024 * 1024 + 512), "application/dicom")},
        )
        self.assertEqual(oversize_res.status_code, 413)
        self.assertEqual(oversize_res.json()["error_code"], "FILE_TOO_LARGE")


if __name__ == "__main__":
    unittest.main()
