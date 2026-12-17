"""FastAPI application entrypoint with startup model registry and CORS."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.v1.routes import router as v1_router
from backend.app.core.config import AppSettings, get_settings
from backend.app.core.model_registry import AllowlistedModelRegistry
from backend.app.db.repository import SQLiteHistoryRepository
from backend.app.services.analytics import AnalyticsService
from backend.app.services.inference import InferenceService


def create_app(settings: AppSettings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = AllowlistedModelRegistry(
            registry_path=cfg.registry_path,
            preload_ids=cfg.preload_model_ids,
        )
        registry.initialize()
        history_store = SQLiteHistoryRepository(database_url=cfg.database_url)
        app.state.settings = cfg
        app.state.registry = registry
        app.state.history_store = history_store
        app.state.db_status = "sqlite_connected"
        app.state.analytics_service = AnalyticsService(
            artifacts_dir=cfg.artifacts_path,
            mlruns_dir=cfg.mlruns_path,
        )
        app.state.inference_service = InferenceService(
            registry=registry,
            history_store=history_store,
            max_batch_rows=cfg.max_batch_rows,
        )
        try:
            yield
        finally:
            history_store.close()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Research-oriented and production-style Network Intrusion Detection System "
            "API implementing Information Gain, PCA, and Optimized KNN models."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    app.include_router(v1_router)
    return app


app = create_app()
