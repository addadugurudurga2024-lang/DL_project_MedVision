"""
MedVision AI — Phase 8: FastAPI Backend Application Entry Point
Location: backend/app/main.py

Initializes FastAPI application, lifespan management (DenseNet-121 baseline model
& MongoDB async connection pool), explicit CORS configuration, centralized error
handling, and versioned API routes.
"""

from contextlib import asynccontextmanager
from pathlib import Path
import sys
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure repository root is importable regardless of working directory
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging_config import get_logger, setup_logging
from backend.app.core.security_middleware import (
    ObservabilityMetrics,
    SecurityHeadersAndObservabilityMiddleware,
    SlidingWindowRateLimiter,
)
from backend.app.db.mongodb import MongoDBManager
from backend.app.db.repository import AnalysisHistoryRepository
from backend.app.models.model_manager import DenseNetModelManager
from backend.app.routes import analyze, auth, explain, health, history, metrics, model, validate
from backend.app.services.auth_service import AuthService
from backend.app.services.explainability_service import ExplainabilityService
from backend.app.services.inference_service import InferenceService
from backend.app.services.temp_result_store import TemporaryResultStore
from backend.app.services.validation_service import ValidationService
from backend.app.utils.errors import register_exception_handlers


def create_app(custom_settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the MedVision AI FastAPI application instance."""
    settings = custom_settings or get_settings()
    setup_logging(settings.log_level)
    logger = get_logger("main")
    metrics_registry = ObservabilityMetrics()
    rate_limiter = SlidingWindowRateLimiter(settings)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        logger.info(
            "Starting MedVision AI backend (env=%s, version=%s, auth_required=%s).",
            settings.environment,
            settings.app_version,
            settings.auth_required,
        )
        if not settings.auth_required:
            logger.warning(
                "Security notice: AUTH_REQUIRED=false (intended strictly for isolated local dev/testing)."
            )

        model_manager = DenseNetModelManager(settings)
        mongo_manager = MongoDBManager(settings)
        validation_service = ValidationService(settings)
        history_repository = AnalysisHistoryRepository(mongo_manager)
        auth_service = AuthService(settings=settings, mongo_manager=mongo_manager)
        temp_result_store = TemporaryResultStore(settings)
        inference_service = InferenceService(
            settings=settings,
            model_manager=model_manager,
            validation_service=validation_service,
            repository=history_repository,
            temp_result_store=temp_result_store,
        )
        explainability_service = ExplainabilityService(
            settings=settings,
            model_manager=model_manager,
            validation_service=validation_service,
        )

        # Load DenseNet-121 baseline model once at startup
        model_ok = model_manager.load_model()
        if not model_ok:
            logger.error("Startup degraded: DenseNet-121 failed to load (%s).", model_manager.load_error)

        # Initialize MongoDB connection pool and indexes at startup
        db_ok = await mongo_manager.connect()
        if not db_ok:
            logger.error("Startup degraded: MongoDB unavailable (%s).", mongo_manager.last_error)

        app_instance.state.settings = settings
        app_instance.state.model_manager = model_manager
        app_instance.state.mongo_manager = mongo_manager
        app_instance.state.history_repository = history_repository
        app_instance.state.auth_service = auth_service
        app_instance.state.validation_service = validation_service
        app_instance.state.inference_service = inference_service
        app_instance.state.explainability_service = explainability_service
        app_instance.state.temp_result_store = temp_result_store
        app_instance.state.metrics_registry = metrics_registry

        try:
            yield
        finally:
            logger.info("Shutting down MedVision AI backend...")
            temp_result_store.clear()
            await mongo_manager.close()
            model_manager.unload()

    app_instance = FastAPI(
        title=settings.app_name,
        description=settings.app_description,
        version=settings.app_version,
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        SecurityHeadersAndObservabilityMiddleware,
        settings=settings,
        rate_limiter=rate_limiter,
        metrics=metrics_registry,
    )

    # Centralized explicit CORS middleware (outermost so CORS applies even to 429/error responses)
    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization", "X-Request-ID"],
    )

    register_exception_handlers(app_instance)

    # Pre-populate minimal fallback state in case app is inspected outside lifespan
    app_instance.state.settings = settings
    app_instance.state.metrics_registry = metrics_registry

    app_instance.include_router(health.router)
    app_instance.include_router(auth.router)
    app_instance.include_router(metrics.router)
    app_instance.include_router(model.router)
    app_instance.include_router(validate.router)
    app_instance.include_router(analyze.router)
    app_instance.include_router(explain.router)
    app_instance.include_router(history.router)

    return app_instance


app = create_app()
