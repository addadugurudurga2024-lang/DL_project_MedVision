"""
MedVision AI — Phase 8: Inference & MongoDB Persistence Service
Location: backend/app/services/inference_service.py

Executes the end-to-end analysis workflow:
Upload -> Phase 7 Validation & Eligibility Gate -> Phase 2 Canonical Preprocessing ->
DenseNet-121 CPU Inference -> Structured Scores -> MongoDB Persistence -> API Response.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional
from weakref import WeakKeyDictionary

import anyio

from backend.app.core.config import Settings
from backend.app.core.logging_config import get_logger
from backend.app.db.repository import AnalysisHistoryRepository
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.services.preprocessing import convert_validated_to_model_tensor
from backend.app.services.temp_result_store import TemporaryResultStore
from backend.app.services.validation_service import (
    ValidationService,
    is_research_raster_candidate,
    sanitize_validation_summary,
)
from backend.app.utils.errors import ServiceBusyError
from ml.models.densenet121_model import TARGET_CLASSES

logger = get_logger("services.inference")


class InferenceService:
    """Coordinates bounded concurrency, validation, preprocessing, CPU inference, and temporary result caching."""

    def __init__(
        self,
        settings: Settings,
        model_manager: DenseNetModelManager,
        validation_service: ValidationService,
        repository: AnalysisHistoryRepository,
        temp_result_store: TemporaryResultStore | None = None,
    ):
        self._settings = settings
        self._model_manager = model_manager
        self._validation_service = validation_service
        self._repository = repository
        self._temp_store = temp_result_store or TemporaryResultStore(settings)
        self._max_concurrent = max(1, int(settings.max_concurrent_inference))
        self._max_waiters = max(0, int(settings.max_inference_queue_waiters))
        self._acquire_timeout_seconds = float(settings.inference_acquire_timeout_seconds)
        # Per-event-loop bounded concurrency state avoids cross-loop RuntimeError in tests
        self._loop_states: WeakKeyDictionary[asyncio.AbstractEventLoop, Dict[str, Any]] = WeakKeyDictionary()

    def _get_concurrency_state(self) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        state = self._loop_states.get(loop)
        if state is None:
            state = {
                "semaphore": asyncio.Semaphore(self._max_concurrent),
                "active": 0,
                "waiting": 0,
            }
            self._loop_states[loop] = state
        return state

    def ensure_model_ready(self) -> None:
        """Raise ModelNotReadyError early if DenseNet-121 baseline model is unloaded."""
        _ = self._model_manager.model

    def get_concurrency_snapshot(self) -> Dict[str, int]:
        """Return safe read-only concurrency counters usable inside or outside an event loop."""
        states = list(self._loop_states.values())
        return {
            "active": sum(int(s.get("active", 0)) for s in states),
            "waiting": sum(int(s.get("waiting", 0)) for s in states),
            "max_concurrent_inference": self._max_concurrent,
            "max_inference_queue_waiters": self._max_waiters,
        }

    @asynccontextmanager
    async def acquire_inference_slot(self) -> AsyncIterator[None]:
        """
        Acquire bounded async inference capacity before buffering/processing uploads.
        Rejects excess waiters immediately (HTTP 503 SERVICE_BUSY) and guarantees
        semaphore release on success, exception, timeout, or task cancellation.
        """
        state = self._get_concurrency_state()
        sem: asyncio.Semaphore = state["semaphore"]

        if state["active"] + state["waiting"] >= self._max_concurrent + self._max_waiters:
            logger.warning(
                "Inference concurrency queue saturated (active=%d, waiting=%d, max=%d+%d).",
                state["active"],
                state["waiting"],
                self._max_concurrent,
                self._max_waiters,
            )
            raise ServiceBusyError(
                message="Inference queue capacity exceeded. Please retry shortly.",
                details={
                    "max_concurrent_inference": self._max_concurrent,
                    "max_inference_queue_waiters": self._max_waiters,
                },
            )

        state["waiting"] += 1
        acquired = False
        try:
            try:
                async with asyncio.timeout(self._acquire_timeout_seconds):
                    await sem.acquire()
                    acquired = True
            except TimeoutError as exc:
                logger.warning(
                    "Timed out waiting %.2fs for inference capacity slot.",
                    self._acquire_timeout_seconds,
                )
                raise ServiceBusyError(
                    message="Timed out waiting for available CPU inference capacity. Please retry.",
                    details={"acquire_timeout_seconds": self._acquire_timeout_seconds},
                ) from exc
            finally:
                state["waiting"] = max(0, state["waiting"] - 1)

            state["active"] += 1
            yield
        finally:
            if acquired:
                state["active"] = max(0, state["active"] - 1)
                sem.release()

    def _run_cpu_pipeline_sync(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
    ) -> Dict[str, Any]:
        """Run validation, Phase 2 preprocessing, and DenseNet inference synchronously in worker thread."""
        t0 = time.perf_counter()
        allow_raster = bool(getattr(self._settings, "allow_experimental_raster_inference", True))

        # 1. Phase 7 validation & backend gating (DICOM strict + optional research raster mode)
        t_val0 = time.perf_counter()
        val_result = self._validation_service.validate_and_gate(
            raw_bytes=raw_bytes,
            filename_hint=filename_hint,
            client_mime=client_mime,
            allow_experimental_raster=allow_raster,
        )
        val_ms = (time.perf_counter() - t_val0) * 1000.0
        research_raster = is_research_raster_candidate(val_result)

        # 2. Explicit Phase 2 preprocessing (RGB, 224x224, mean=0.50591, std=0.25116, applied once)
        t_pre0 = time.perf_counter()
        model_tensor = convert_validated_to_model_tensor(
            pipeline=self._validation_service.pipeline,
            validation_result=val_result,
            settings=self._settings,
            allow_experimental_raster=allow_raster,
        )
        pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        # 3. DenseNet-121 CPU forward inference
        t_inf0 = time.perf_counter()
        logits_list, scores_list = self._model_manager.predict_tensor(model_tensor)
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        val_summary = sanitize_validation_summary(val_result)

        predictions: List[Dict[str, Any]] = [
            {
                "label": label,
                "raw_logit": round(logits_list[idx], 6),
                "score": round(scores_list[idx], 6),
                "score_type": "sigmoid_model_output",
            }
            for idx, label in enumerate(TARGET_CLASSES)
        ]

        # Explicit cleanup of large canonical image references before returning
        del model_tensor
        val_result.canonical_image = None
        val_result.canonical_array = None

        return {
            "predictions": predictions,
            "validation_summary": val_summary,
            "semantic_eligibility": "UNVERIFIED" if research_raster else "METADATA_CONSISTENT",
            "inference_mode": "experimental_raster" if research_raster else "dicom_eligible",
            "timings_ms": {
                "validation_ms": round(val_ms, 2),
                "preprocessing_ms": round(pre_ms, 2),
                "inference_ms": round(inf_ms, 2),
                "total_pipeline_ms": round(total_ms, 2),
            },
        }

    async def _execute_analyze_pipeline(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
        owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run CPU validation/inference and stage sanitized metadata in bounded TemporaryResultStore
        without automatically persisting to MongoDB.
        """
        self.ensure_model_ready()

        pipeline_out = await anyio.to_thread.run_sync(
            self._run_cpu_pipeline_sync,
            raw_bytes,
            filename_hint,
            client_mime,
        )

        result_id = f"tmp_{uuid.uuid4().hex[:16]}"
        created_at = datetime.now(timezone.utc)
        val_summary = pipeline_out["validation_summary"]
        semantic_eligibility = pipeline_out["semantic_eligibility"]
        inference_mode = pipeline_out["inference_mode"]

        sanitized_template = {
            "owner_id": owner_id,
            "created_at": created_at,
            "model_name": self._settings.model_name,
            "model_version": self._settings.model_version,
            "prediction_labels": list(TARGET_CLASSES),
            "predictions": pipeline_out["predictions"],
            "validation_status": val_summary["technical_status"],
            "screening_decision": val_summary["screening_decision"],
            "screening_status": val_summary["screening_status"],
            "inference_eligible": val_summary["is_inference_eligible"],
            "preprocessing_spec": self._settings.preprocessing_spec_id,
            "execution_status": "completed",
            "processing_duration_ms": pipeline_out["timings_ms"]["total_pipeline_ms"],
            "timings_ms": pipeline_out["timings_ms"],
            "sanitized_metadata": {
                "detected_format": val_summary["detected_format"],
                "detected_mime_type": val_summary["detected_mime_type"],
                "file_size_bytes": val_summary["file_size_bytes"],
                "image_dimensions": val_summary["image_dimensions"],
                "image_mode": val_summary["image_mode"],
                "acquisition": val_summary["sanitized_metadata"],
                "warnings": val_summary["warnings"],
            },
        }

        save_token, expires_at = self._temp_store.put_temporary_result(
            result_id=result_id,
            sanitized_record=sanitized_template,
            owner_id=owner_id,
        )

        disclaimer = (
            "Research & Educational Output Only: Experimental raster inference ran after technical "
            "validation without independent chest-X-ray semantic screening. Arbitrary non-radiograph "
            "images may produce meaningless scores. Outputs are uncalibrated sigmoid magnitudes, not clinical diagnoses."
            if inference_mode == "experimental_raster"
            else "Research & Educational Output Only: These sigmoid model output scores from the Epoch 1 "
            "DenseNet-121 baseline are NOT clinically validated probabilities or medical diagnoses."
        )

        return {
            "status": "success",
            "analysis_id": result_id,
            "result_id": result_id,
            "save_token": save_token,
            "expires_at": expires_at.isoformat(),
            "is_temporary": True,
            "created_at": created_at.isoformat(),
            "model_name": self._settings.model_name,
            "model_version": self._settings.model_version,
            "preprocessing_spec": self._settings.preprocessing_spec_id,
            "prediction_labels": list(TARGET_CLASSES),
            "predictions": pipeline_out["predictions"],
            "validation_summary": val_summary,
            "processing_duration_ms": pipeline_out["timings_ms"]["total_pipeline_ms"],
            "timings_ms": pipeline_out["timings_ms"],
            "persisted_in_database": False,
            "semantic_eligibility": semantic_eligibility,
            "inference_mode": inference_mode,
            "disclaimer": disclaimer,
        }

    async def analyze_upload(
        self,
        raw_bytes: bytes,
        filename_hint: str,
        client_mime: str,
        slot_acquired: bool = False,
        owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute bounded-concurrency analysis workflow and cache temporary metadata cleanly.
        Refuses to proceed if model is not ready, capacity is saturated, or input is ineligible.
        """
        if slot_acquired:
            return await self._execute_analyze_pipeline(raw_bytes, filename_hint, client_mime, owner_id=owner_id)

        async with self.acquire_inference_slot():
            return await self._execute_analyze_pipeline(raw_bytes, filename_hint, client_mime, owner_id=owner_id)
