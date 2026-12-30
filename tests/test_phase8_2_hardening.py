"""
MedVision AI — Phase 8.2 Targeted Backend Hardening Tests
Location: tests/test_phase8_2_hardening.py

Covers all Phase 8.2 remediation requirements:
1. Fix 1 (M-02A): Bounded inference concurrency (async semaphore, waiter limit,
   timeout/busy 503 before upload buffering, release on exception/cancellation,
   no deadlock, single DenseNet-121 instance).
2. Fix 2 (M-02B): Explain parameter validation (target_class & alpha bounds/NaN/Inf)
   executed BEFORE buffering uploaded file bytes.
3. Fix 3 (I-02): Malformed MongoDB history resilience (list skips malformed records
   safely without fabricating data or crashing pagination; single-record GET returns
   sanitized 500 CORRUPT_HISTORY_RECORD; missing/unavailable/DELETE preserved).
4. Fix 4 (J-01 / E-01): Recursive defense-in-depth persistence sanitization across
   nested dicts, lists of dicts, case/underscore variations, and binary payloads,
   plus _trainable_parameter_count == 0 consistency check.
"""

import asyncio
import copy
from datetime import datetime, timedelta, timezone
import io
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np
import pymongo
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import ExplicitVRLittleEndian

from backend.app.core.config import Settings
from backend.app.db.mongodb import MongoDBManager
from backend.app.db.repository import AnalysisHistoryRepository
from backend.app.main import create_app
from backend.app.services.inference_service import InferenceService
from backend.app.utils.errors import ServiceBusyError


def _create_valid_cxr_dicom(rows: int = 128, cols: int = 128) -> bytes:
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = "1.2.3.4.5.82.1"
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset("phase82_test.dcm", {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows = rows
    ds.Columns = cols
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.Modality = "DX"
    ds.BodyPartExamined = "CHEST"
    ds.ViewPosition = "PA"
    ds.PatientName = "PRIVATE^PATIENT^82"
    ds.PatientID = "PHI_ID_8201"

    rng = np.random.default_rng(82)
    ds.PixelData = rng.integers(200, 3900, size=(rows, cols), dtype=np.uint16).tobytes()

    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()


def _valid_history_doc(analysis_id: str, offset_sec: int = 0) -> dict:
    return {
        "analysis_id": analysis_id,
        "created_at": datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=offset_sec),
        "model_name": "DenseNet-121",
        "model_version": "baseline_epoch1",
        "prediction_labels": ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"],
        "predictions": [
            {"label": "Cardiomegaly", "raw_logit": -0.4, "score": 0.401312, "score_type": "sigmoid_model_output"},
            {"label": "Effusion", "raw_logit": 0.1, "score": 0.524979, "score_type": "sigmoid_model_output"},
            {"label": "Pneumonia", "raw_logit": -0.9, "score": 0.28905, "score_type": "sigmoid_model_output"},
            {"label": "Pneumothorax", "raw_logit": -1.2, "score": 0.231475, "score_type": "sigmoid_model_output"},
        ],
        "validation_status": "VALID",
        "screening_decision": "ACCEPT",
        "screening_status": "ACCEPT",
        "inference_eligible": True,
        "preprocessing_spec": "phase2_train_norm_rgb_224_v1",
        "execution_status": "completed",
        "processing_duration_ms": 120.5,
        "timings_ms": {
            "validation_ms": 12.0,
            "preprocessing_ms": 6.5,
            "inference_ms": 102.0,
            "total_pipeline_ms": 120.5,
        },
        "sanitized_metadata": {
            "detected_format": "dicom",
            "detected_mime_type": "application/dicom",
            "file_size_bytes": 33500,
            "image_dimensions": {"width": 128, "height": 128},
            "image_mode": "RGB",
            "acquisition": {"modality": "DX", "body_part_examined": "CHEST", "view_position": "PA"},
            "warnings": [],
        },
    }


class TestPhase82ConcurrencyHardening(unittest.TestCase):
    """Fix 1 (M-02A): Bounded async inference concurrency & queue saturation."""

    def _make_service(self, max_concurrent: int = 1, max_waiters: int = 2, timeout_s: float = 2.0):
        settings = Settings(
            max_concurrent_inference=max_concurrent,
            max_inference_queue_waiters=max_waiters,
            inference_acquire_timeout_seconds=timeout_s,
        )
        mock_model_mgr = MagicMock()
        mock_model_mgr.model = object()
        mock_val_svc = MagicMock()
        mock_repo = MagicMock()
        return InferenceService(settings, mock_model_mgr, mock_val_svc, mock_repo)

    def test_01_acquire_release_and_exception_cleanup(self):
        """Semaphore acquires cleanly and always releases after exceptions."""
        svc = self._make_service(max_concurrent=1, max_waiters=1)

        async def _run():
            async with svc.acquire_inference_slot():
                state = svc._get_concurrency_state()
                self.assertEqual(state["active"], 1)
                self.assertEqual(state["waiting"], 0)
            self.assertEqual(svc._get_concurrency_state()["active"], 0)

            with self.assertRaises(RuntimeError):
                async with svc.acquire_inference_slot():
                    self.assertEqual(svc._get_concurrency_state()["active"], 1)
                    raise RuntimeError("boom inside inference")
            self.assertEqual(svc._get_concurrency_state()["active"], 0)

        asyncio.run(_run())

    def test_02_concurrent_execution_respects_max_one_and_no_deadlock(self):
        """Concurrent requests serialize cleanly under max_concurrent_inference=1."""
        svc = self._make_service(max_concurrent=1, max_waiters=4, timeout_s=5.0)
        active_now = 0
        max_observed = 0
        completed = []

        async def _worker(idx: int):
            nonlocal active_now, max_observed
            async with svc.acquire_inference_slot():
                active_now += 1
                max_observed = max(max_observed, active_now)
                await asyncio.sleep(0.03)
                completed.append(idx)
                active_now -= 1

        async def _run():
            await asyncio.gather(*[_worker(i) for i in range(4)])

        asyncio.run(_run())
        self.assertEqual(max_observed, 1)
        self.assertEqual(sorted(completed), [0, 1, 2, 3])
        snap = svc.get_concurrency_snapshot()
        self.assertEqual(snap["active"], 0)
        self.assertEqual(snap["waiting"], 0)

    def test_03_queue_limit_rejects_excess_and_cancellation_releases(self):
        """Excess waiters trigger ServiceBusyError; cancelled waiter never leaks capacity."""
        svc = self._make_service(max_concurrent=1, max_waiters=1, timeout_s=5.0)

        async def _run():
            holder_ready = asyncio.Event()
            release_holder = asyncio.Event()
            waiter_entered = asyncio.Event()

            async def _holder():
                async with svc.acquire_inference_slot():
                    holder_ready.set()
                    await release_holder.wait()

            async def _waiter():
                waiter_entered.set()
                async with svc.acquire_inference_slot():
                    await asyncio.sleep(0.01)

            t_holder = asyncio.create_task(_holder())
            await holder_ready.wait()

            t_waiter = asyncio.create_task(_waiter())
            await waiter_entered.wait()
            await asyncio.sleep(0.01)

            # Queue now saturated (1 active + 1 waiting == max 1+1): 3rd fails immediately
            with self.assertRaises(ServiceBusyError):
                async with svc.acquire_inference_slot():
                    pass

            # Cancel the waiting task; verify cleanup & no deadlock after holder exits
            t_waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t_waiter

            release_holder.set()
            await t_holder

            state = svc._get_concurrency_state()
            self.assertEqual(state["active"], 0)
            self.assertEqual(state["waiting"], 0)

            # Subsequent acquisition succeeds normally
            async with svc.acquire_inference_slot():
                self.assertEqual(svc._get_concurrency_state()["active"], 1)
            self.assertEqual(svc._get_concurrency_state()["active"], 0)

        asyncio.run(_run())

    def test_04_timeout_raises_service_busy_and_route_skips_buffering_when_saturated(self):
        """Timeout raises ServiceBusyError; /api/v1/analyze rejects 503 BEFORE reading upload when busy."""
        svc = self._make_service(max_concurrent=1, max_waiters=1, timeout_s=0.1)

        async def _run_timeout():
            started = asyncio.Event()
            release = asyncio.Event()

            async def _blocker():
                async with svc.acquire_inference_slot():
                    started.set()
                    await release.wait()

            t = asyncio.create_task(_blocker())
            await started.wait()
            with self.assertRaises(ServiceBusyError):
                async with svc.acquire_inference_slot():
                    pass
            release.set()
            await t

        asyncio.run(_run_timeout())

        # Route check: if acquire_inference_slot raises ServiceBusyError, read_bounded_upload must NOT run
        app = create_app(
            Settings(
                environment="test",
                auth_required=False,
                mongodb_database="medvision_ai_phase82_test",
                mongodb_collection_history="h",
            )
        )
        try:
            with TestClient(app) as client:
                with (
                    patch.object(
                        app.state.inference_service,
                        "acquire_inference_slot",
                        side_effect=ServiceBusyError("Server busy"),
                    ),
                    patch("backend.app.routes.analyze.read_bounded_upload") as mock_read,
                ):
                    resp = client.post(
                        "/api/v1/analyze",
                        files={"file": ("cxr.dcm", b"dummy", "application/dicom")},
                    )
                    self.assertEqual(resp.status_code, 503)
                    self.assertEqual(resp.json()["error_code"], "SERVICE_BUSY")
                    mock_read.assert_not_called()
        finally:
            sc = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
            sc.drop_database("medvision_ai_phase82_test")
            sc.close()


class TestPhase82RecursivePersistenceSanitization(unittest.TestCase):
    """Fix 4 (J-01): Deep recursive PHI & raw-image sanitization without mutating input."""

    def test_01_recursive_nested_phi_and_binary_sanitization(self):
        original = {
            "analysis_id": "ana_sanitize_001",
            "PatientName": "TOP^LEVEL",
            "patientid": "TOP_ID",
            "raw_bytes": b"\x00\x01\x02",
            "sanitized_metadata": {
                "detected_format": "dicom",
                "PatientName": "NESTED^PHI",
                "PatientID": "NESTED_PID_1",
                "patient_birth_date": "1980-01-01",
                "deep": {
                    "patient_name": "DEEP^PHI",
                    "Patient_Id": "DEEP_PID",
                    "dicom_bytes": b"DICM",
                    "overlay_image_base64": "aGVsbG8=",
                    "safe_tag": "PA",
                },
                "series_items": [
                    {"view": "PA", "PatientName": "LIST^PHI", "pixel_array": [1, 2, 3]},
                    {"view": "AP", "patientid": "LIST_PID", "raw_binary_blob": bytearray(b"abc")},
                    b"raw_bytes_in_list",
                ],
                "acquisition": {"modality": "DX", "body_part_examined": "CHEST"},
            },
        }
        snapshot = copy.deepcopy(original)

        sanitized = AnalysisHistoryRepository._sanitize_document_for_storage(original)

        # Caller dictionary untouched
        self.assertEqual(original, snapshot)

        # Top-level forbidden removed
        for key in ("PatientName", "patientid", "raw_bytes"):
            self.assertNotIn(key, sanitized)

        # Nested dicts & lists sanitized recursively while preserving safe fields
        meta = sanitized["sanitized_metadata"]
        self.assertEqual(meta["detected_format"], "dicom")
        self.assertEqual(meta["acquisition"], {"modality": "DX", "body_part_examined": "CHEST"})
        for bad in ("PatientName", "PatientID", "patient_birth_date"):
            self.assertNotIn(bad, meta)

        self.assertEqual(meta["deep"], {"safe_tag": "PA"})
        self.assertEqual(meta["series_items"], [{"view": "PA"}, {"view": "AP"}])
        self.assertIn("created_at", sanitized)


class TestPhase82APIRoutesAndLiveMongoDB(unittest.TestCase):
    """Fix 2 (M-02B), Fix 3 (I-02), Fix 1 end-to-end & E-01 consistency."""

    TEST_DB = "medvision_ai_phase82_test"
    TEST_COL = "analysis_history_phase82"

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
            max_concurrent_inference=1,
            max_inference_queue_waiters=4,
            inference_acquire_timeout_seconds=15.0,
        )
        cls.app = create_app(cls.settings)
        cls.cm = TestClient(cls.app)
        cls.client = cls.cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.cm.__exit__(None, None, None)
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync_client.drop_database(cls.TEST_DB)
        sync_client.close()

    def setUp(self):
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        sync_client[self.TEST_DB][self.TEST_COL].delete_many({})
        sync_client.close()

    def test_01_model_manager_single_instance_and_trainable_param_count_zero(self):
        """E-01 & Fix 1: Model stays single instance with 6,957,956 frozen params (_trainable==0)."""
        mm = self.app.state.model_manager
        self.assertTrue(mm.is_ready)
        self.assertEqual(mm._parameter_count, 6957956)
        self.assertEqual(mm._trainable_parameter_count, 0)
        self.assertEqual(self.client.get("/api/v1/model/info").json()["parameter_count"], 6957956)
        self.assertEqual(self.client.get("/health/ready").status_code, 200)

    def test_02_explain_rejects_invalid_params_before_upload_buffering(self):
        """Fix 2 (M-02B): Invalid class, missing class, nonnumeric/OOB/NaN/Inf alpha reject BEFORE read_bounded_upload."""
        dummy_file = {"file": ("cxr.dcm", b"should_not_be_buffered", "application/dicom")}

        cases = [
            # (data_payload, expected_status, expected_error_code)
            ({"alpha": "0.4"}, 422, "INVALID_REQUEST"),  # missing target_class
            ({"target_class": "Fracture", "alpha": "0.4"}, 400, "INVALID_TARGET_CLASS"),
            ({"target_class": "Effusion", "alpha": "not_a_number"}, 422, "INVALID_REQUEST"),
            ({"target_class": "Effusion", "alpha": "0.01"}, 400, "INVALID_EXPLAIN_PARAMETER"),
            ({"target_class": "Effusion", "alpha": "0.99"}, 400, "INVALID_EXPLAIN_PARAMETER"),
            ({"target_class": "Effusion", "alpha": "nan"}, 400, "INVALID_EXPLAIN_PARAMETER"),
            ({"target_class": "Effusion", "alpha": "inf"}, 400, "INVALID_EXPLAIN_PARAMETER"),
            ({"target_class": "Effusion", "alpha": "-inf"}, 400, "INVALID_EXPLAIN_PARAMETER"),
        ]

        with patch("backend.app.routes.explain.read_bounded_upload", new_callable=AsyncMock) as mock_read:
            for form_data, expected_status, expected_code in cases:
                resp = self.client.post("/api/v1/explain", files=dummy_file, data=form_data)
                self.assertEqual(resp.status_code, expected_status, f"Failed for {form_data}: {resp.text}")
                self.assertEqual(resp.json()["error_code"], expected_code)
                self.assertNotIn("Traceback", resp.text)
            mock_read.assert_not_called()

        # Valid Explain request still works end-to-end
        dcm = _create_valid_cxr_dicom()
        ok_resp = self.client.post(
            "/api/v1/explain",
            files={"file": ("cxr.dcm", dcm, "application/dicom")},
            data={"target_class": "Cardiomegaly", "alpha": "0.40"},
        )
        self.assertEqual(ok_resp.status_code, 200)
        self.assertEqual(ok_resp.json()["target_class"], "Cardiomegaly")
        self.assertEqual(ok_resp.json()["target_layer"], "model.features.norm5")

    def test_03_analyze_end_to_end_and_concurrency_state_clean(self):
        """End-to-end /api/v1/analyze defers persistence until explicit save & releases concurrency slot."""
        dcm = _create_valid_cxr_dicom()
        r = self.client.post("/api/v1/analyze", files={"file": ("cxr.dcm", dcm, "application/dicom")})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["prediction_labels"], ["Cardiomegaly", "Effusion", "Pneumonia", "Pneumothorax"])
        self.assertEqual(len(body["predictions"]), 4)
        self.assertFalse(body["persisted_in_database"])
        self.assertTrue(body["is_temporary"])

        r_save = self.client.post(
            "/api/v1/history/save",
            json={"result_id": body["result_id"], "save_token": body["save_token"]},
        )
        self.assertEqual(r_save.status_code, 200)
        self.assertTrue(r_save.json()["saved"])

        snap = self.app.state.inference_service.get_concurrency_snapshot()
        self.assertEqual(snap["active"], 0)
        self.assertEqual(snap["waiting"], 0)

    def test_04_malformed_mongodb_history_resilience_live_db(self):
        """
        Fix 3 (I-02): Verify paginated list skips malformed documents (missing fields,
        bad score, bad timestamp, incompatible schema) cleanly while returning valid items,
        and GET /{id} returns sanitized 500 CORRUPT_HISTORY_RECORD.
        """
        sync_client = pymongo.MongoClient("mongodb://127.0.0.1:27017", serverSelectionTimeoutMS=2000)
        col = sync_client[self.TEST_DB][self.TEST_COL]

        # Insert 2 valid docs (oldest=0, newest=50) and 4 diverse malformed docs
        doc_valid_old = _valid_history_doc("ana_valid_old_01", offset_sec=0)
        doc_valid_new = _valid_history_doc("ana_valid_new_02", offset_sec=50)

        mal_missing_preds = _valid_history_doc("ana_bad_nopreds", offset_sec=10)
        del mal_missing_preds["predictions"]

        mal_bad_score = _valid_history_doc("ana_bad_score_03", offset_sec=20)
        mal_bad_score["predictions"][0]["score"] = 1.75  # violates le=1.0

        mal_bad_ts = _valid_history_doc("ana_bad_ts_0004", offset_sec=30)
        mal_bad_ts["created_at"] = "not-an-iso-timestamp"

        mal_incompat = {
            "analysis_id": "ana_bad_incomp5",
            "created_at": datetime(2026, 11, 30, 12, 0, 40, tzinfo=timezone.utc),
            "PatientName": "SECRET^LEAK_CHECK",
            "unexpected_blob": "corrupt",
        }

        col.insert_many(
            [doc_valid_old, mal_missing_preds, mal_bad_score, mal_bad_ts, mal_incompat, doc_valid_new]
        )

        # List page returns only the 2 valid records ordered newest-first without crashing or leaking PHI
        r_list = self.client.get("/api/v1/history?limit=10&offset=0")
        self.assertEqual(r_list.status_code, 200)
        list_body = r_list.json()
        self.assertEqual(list_body["total_count"], 6)
        self.assertEqual([item["analysis_id"] for item in list_body["items"]], ["ana_valid_new_02", "ana_valid_old_01"])
        self.assertNotIn("SECRET^LEAK_CHECK", r_list.text)

        # Valid individual lookup works
        r_ok = self.client.get("/api/v1/history/ana_valid_new_02")
        self.assertEqual(r_ok.status_code, 200)

        # Malformed individual lookups return clean sanitized 500 CORRUPT_HISTORY_RECORD
        for bad_id in ("ana_bad_nopreds", "ana_bad_score_03", "ana_bad_ts_0004", "ana_bad_incomp5"):
            r_bad = self.client.get(f"/api/v1/history/{bad_id}")
            self.assertEqual(r_bad.status_code, 500, f"Unexpected status for {bad_id}: {r_bad.text}")
            err = r_bad.json()
            self.assertEqual(err["error_code"], "CORRUPT_HISTORY_RECORD")
            self.assertNotIn("SECRET^LEAK_CHECK", r_bad.text)
            self.assertNotIn("Traceback", r_bad.text)

        # Missing record & DELETE behavior remain intact
        self.assertEqual(self.client.get("/api/v1/history/ana_does_not_exist").status_code, 404)
        r_del = self.client.delete("/api/v1/history/ana_valid_old_01")
        self.assertEqual(r_del.status_code, 200)
        self.assertEqual(self.client.get("/api/v1/history/ana_valid_old_01").status_code, 404)

        # Indexes intact on live collection
        indexes = list(col.index_information().keys())
        self.assertIn("idx_analysis_id_unique", indexes)
        self.assertIn("idx_created_at_desc", indexes)
        sync_client.close()


if __name__ == "__main__":
    unittest.main()
