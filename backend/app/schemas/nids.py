"""Pydantic request and response schemas for the NIDS API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    registered_models: int
    loaded_models: int
    database_status: str = "pending_phase10"


class ModelMetadata(BaseModel):
    model_id: str
    model_name: str
    dataset: str
    classification_mode: str
    sample_mode: str
    use_pca: bool
    is_probability_calibrated: bool
    is_loaded_in_memory: bool
    test_accuracy: float
    test_macro_f1: float
    test_weighted_f1: float
    test_roc_auc_weighted: float | None = None
    fit_seconds: float | None = None
    predict_seconds: float | None = None
    model_size_bytes: int | None = None


class ModelSchemaResponse(BaseModel):
    model_id: str
    dataset: str
    classification_mode: str
    classes: list[str]
    required_features: list[str]
    categorical_features: list[str]
    numerical_features: list[str]


class PredictRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=128)
    features: dict[str, Any] = Field(..., min_length=1)
    max_neighbors: int = Field(default=5, ge=1, le=25)
    source: str = Field(default="api_single", max_length=64)


class FeatureEvidenceItem(BaseModel):
    rank: int
    feature: str
    information_gain: float
    sample_value: float | str


class NeighborEvidenceItem(BaseModel):
    train_index: int
    label: str
    distance: float


class PredictResponse(BaseModel):
    model_id: str
    model_name: str
    dataset: str
    classification_mode: str
    predicted_class: str
    is_attack: bool
    scores: dict[str, float]
    score_type: Literal["calibrated_probability", "uncalibrated_score"]
    chosen_k: int | None = None
    neighborhood_entropy_bits: float | None = None
    top_ig_feature_evidence: list[FeatureEvidenceItem]
    nearest_training_examples: list[NeighborEvidenceItem]


class BatchPredictionRow(BaseModel):
    row_index: int
    predicted_class: str
    is_attack: bool
    top_score: float
    score_type: Literal["calibrated_probability", "uncalibrated_score"]


class BatchPredictResponse(BaseModel):
    model_id: str
    model_name: str
    dataset: str
    classification_mode: str
    total_rows: int
    normal_count: int
    attack_count: int
    attack_rate: float
    class_distribution: dict[str, int]
    most_frequent_attack: str | None
    duration_seconds: float
    predictions_preview: list[BatchPredictionRow]


class PredictionHistoryItem(BaseModel):
    id: int | str
    timestamp: str
    model_id: str
    model_name: str
    dataset: str
    classification_mode: str
    predicted_class: str
    is_attack: bool
    top_score: float | None = None
    score_type: str | None = None
    source: str
    batch_size: int = 1
