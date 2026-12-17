"""FastAPI v1 endpoints for NIDS inference, analytics, and experiment inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile

from backend.app.schemas.nids import (
    BatchPredictResponse,
    HealthResponse,
    ModelMetadata,
    ModelSchemaResponse,
    PredictionHistoryItem,
    PredictRequest,
    PredictResponse,
)

router = APIRouter()


@router.get("/", tags=["System"])
def root(request: Request) -> dict[str, Any]:
    """API root endpoint providing navigation links to docs, health, and endpoints."""
    settings = request.app.state.settings
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs_url": "/docs",
        "health_url": "/health",
        "models_url": "/api/v1/models",
        "frontend_dev_url": "http://localhost:8501",
    }


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    registry = request.app.state.registry
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        registered_models=registry.registered_count,
        loaded_models=registry.loaded_count,
        database_status=getattr(request.app.state, "db_status", "in_memory_fallback"),
    )


@router.get("/api/v1/models", response_model=list[ModelMetadata], tags=["Models"])
def list_models(
    request: Request,
    dataset: str | None = Query(default=None),
    classification_mode: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    registry = request.app.state.registry
    return registry.list_models(dataset=dataset, classification_mode=classification_mode)


@router.get(
    "/api/v1/models/{model_id}/schema",
    response_model=ModelSchemaResponse,
    tags=["Models"],
)
def get_model_schema(request: Request, model_id: str) -> dict[str, Any]:
    inference = request.app.state.inference_service
    try:
        return inference.get_model_schema(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/v1/analytics/overview", tags=["Analytics"])
def analytics_overview(
    request: Request,
    dataset: str | None = Query(default=None),
) -> dict[str, Any]:
    analytics = request.app.state.analytics_service
    history_store = request.app.state.history_store
    history_rows = history_store.list_history(dataset=dataset, limit=1000)
    return analytics.get_overview(dataset=dataset, history_records=history_rows)


@router.get("/api/v1/analytics/attacks", tags=["Analytics"])
def analytics_attacks(
    request: Request,
    dataset: str = Query(default="nsl_kdd", pattern="^(nsl_kdd|cicids2017)$"),
) -> dict[str, Any]:
    analytics = request.app.state.analytics_service
    return analytics.get_attacks_breakdown(dataset=dataset)


@router.get("/api/v1/analytics/performance", tags=["Analytics"])
def analytics_performance(
    request: Request,
    dataset: str = Query(default="nsl_kdd", pattern="^(nsl_kdd|cicids2017)$"),
    classification_mode: str = Query(default="multiclass", pattern="^(multiclass|binary)$"),
) -> dict[str, Any]:
    analytics = request.app.state.analytics_service
    return analytics.get_performance(dataset=dataset, classification_mode=classification_mode)


@router.get("/api/v1/features/importance", tags=["Explainability"])
def feature_importance(
    request: Request,
    dataset: str = Query(default="nsl_kdd", pattern="^(nsl_kdd|cicids2017)$"),
) -> dict[str, Any]:
    analytics = request.app.state.analytics_service
    return analytics.get_feature_importance(dataset=dataset)


@router.post("/api/v1/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_single(request: Request, payload: PredictRequest) -> dict[str, Any]:
    inference = request.app.state.inference_service
    try:
        return inference.predict_single(
            model_id=payload.model_id,
            features=payload.features,
            max_neighbors=payload.max_neighbors,
            source=payload.source,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/api/v1/predict/batch", response_model=BatchPredictResponse, tags=["Prediction"])
async def predict_batch(
    request: Request,
    model_id: Annotated[str, Form(...)],
    file: Annotated[UploadFile, File(...)],
) -> dict[str, Any]:
    settings = request.app.state.settings
    inference = request.app.state.inference_service

    filename = Path(file.filename or "upload.csv").name
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    max_bytes = int(settings.max_upload_mb) * 1024 * 1024
    content = await file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file exceeds maximum allowed size of {settings.max_upload_mb} MB.",
        )

    try:
        return inference.predict_batch_csv(
            model_id=model_id,
            csv_bytes=content,
            filename=filename,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/api/v1/predictions/history",
    response_model=list[PredictionHistoryItem],
    tags=["History"],
)
def prediction_history(
    request: Request,
    dataset: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    predicted_class: str | None = Query(default=None),
    date: str | None = Query(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$"),
    limit: int = Query(default=100, ge=1, le=1000),
) -> list[dict[str, Any]]:
    history_store = request.app.state.history_store
    return history_store.list_history(
        dataset=dataset,
        model_id=model_id,
        predicted_class=predicted_class,
        date_prefix=date,
        limit=limit,
    )


@router.get("/api/v1/experiments", tags=["Experiments"])
def experiments(
    request: Request,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    analytics = request.app.state.analytics_service
    return analytics.get_experiments(max_results=limit)


@router.get("/api/v1/samples/demo", tags=["Simulation"])
def demo_samples(
    request: Request,
    dataset: str = Query(default="nsl_kdd", pattern="^(nsl_kdd|cicids2017)$"),
    limit: int = Query(default=12, ge=1, le=50),
) -> list[dict[str, Any]]:
    analytics = request.app.state.analytics_service
    return analytics.get_demo_samples(dataset=dataset, limit=limit)
