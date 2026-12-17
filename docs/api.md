# FastAPI Backend API Reference

Base URL (local dev): `http://localhost:8000` (interactive Swagger docs at `/docs`, OpenAPI schema at `/openapi.json`).

## Endpoints

### 1. `GET /health`
Returns service readiness, registered/preloaded model counts, and SQLite connectivity (`"sqlite_connected"`).

### 2. `GET /api/v1/models`
Lists allowlisted trained models from `artifacts/models/registry.json`.
- Optional query params: `dataset` (`nsl_kdd` | `cicids2017`), `classification_mode` (`multiclass` | `binary`).

### 3. `GET /api/v1/models/{model_id}/schema`
Returns required raw feature columns, categorical vs. numerical lists, and output classes for `model_id`.

### 4. `GET /api/v1/analytics/overview`
Returns dataset corpus stats, prediction telemetry totals (analyzed connections, normal/attack counts, detection rate), and experiment highlights.
- Optional query param: `dataset`.

### 5. `GET /api/v1/analytics/attacks`
Returns attack taxonomy counts, unseen test subtypes (NSL-KDD), and missing/infinite cell diagnostics (CICIDS2017).
- Query param: `dataset` (default `nsl_kdd`).

### 6. `GET /api/v1/analytics/performance`
Returns full leaderboard, confusion matrices, per-class precision/recall/F1/support, fit/predict latency, and paper reference metrics.
- Query params: `dataset`, `classification_mode`.

### 7. `GET /api/v1/features/importance`
Returns Information Gain rankings and PCA variance tables.
- Query param: `dataset`.

### 8. `POST /api/v1/predict`
Classifies a single connection with explainability.
```json
{
  "model_id": "nsl_kdd_multiclass_improved_knn_ig_weighted",
  "features": { "duration": 0, "protocol_type": "tcp", "...": "..." },
  "max_neighbors": 5,
  "source": "api_single"
}
```
Response includes:
- `predicted_class`, `is_attack`
- `scores` and explicit `score_type` (`"uncalibrated_score"` for KNN vote ratios, `"calibrated_probability"` for calibrated/probabilistic models)
- `chosen_k` & `neighborhood_entropy_bits` (for adaptive KNN)
- `top_ig_feature_evidence` & `nearest_training_examples`

### 9. `POST /api/v1/predict/batch`
Multipart form upload (`model_id`, `file`) for CSV batch inference.
- Security validations: enforces `.csv` extension (`400`), max byte size `NIDS_MAX_UPLOAD_MB` (`413`), max row limit (`422`), and required feature columns (`422`).

### 10. `GET /api/v1/predictions/history`
Queries SQLite prediction audit history newest-first (no raw network payloads stored).
- Query params: `dataset`, `model_id`, `predicted_class`, `date` (`YYYY-MM-DD`), `limit`.

### 11. `GET /api/v1/experiments` & `GET /api/v1/samples/demo`
Returns MLflow run records + comparison summary, and anonymized test samples for offline simulation replay.
