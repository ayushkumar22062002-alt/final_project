# System Architecture

## 1. High-Level Overview

```text
+-----------------------+        HTTP / JSON / CSV        +---------------------------+
|  Streamlit Frontend   | <-----------------------------> |      FastAPI Backend        |
| (frontend/app.py +    |         (REST API calls)        | (Pydantic v2 + Allowlisted  |
|  simple tabs/charts)  |                                 |  NIDSModelBundle Registry)  |
+-----------------------+                                 +-------------+-------------+
                                                                        |
                                             +--------------------------+--------------------------+
                                             |                                                     |
                                             v                                                     v
                              +------------------------------+                      +------------------------------+
                              |   SQLite History Repository  |                      |   Core ML Package (src/nids) |
                              |  (data/nids_history.db)      |                      |  - Schemas & Chunked Loaders |
                              |  No raw packet payloads      |                      |  - Leak-Free NIDSPreprocessor|
                              +------------------------------+                      |  - IG Selector & PCA Reducer |
                                                                                    |  - 5 Custom KNN + 5 Baselines|
                                                                                    |  - MLflow (mlruns/mlflow.db) |
                                                                                    +------------------------------+
```

---

## 2. Module Responsibilities

1. **Configuration Layer (`configs/`)**:
   - [configs/nsl_kdd.yaml](file:///Users/mrbeast/Desktop/Antigravity_project/configs/nsl_kdd.yaml), [configs/cicids2017.yaml](file:///Users/mrbeast/Desktop/Antigravity_project/configs/cicids2017.yaml), and [configs/app.yaml](file:///Users/mrbeast/Desktop/Antigravity_project/configs/app.yaml) externalize dataset URLs, splits, random seeds, IG `top_k`, PCA thresholds, KNN hyperparameters, and API limits.
2. **Core ML & Experiment Package (`src/nids/`)**:
   - `data/`: Dataset downloaders with SHA-256 manifests ([downloader.py](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/data/downloader.py)), memory-aware chunked Parquet/CSV streaming ([loader.py](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/data/loader.py)), and EDA reporters ([eda.py](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/data/eda.py)).
   - `preprocessing/`: Leak-free train-fitted cleaning, encoding, scaling, outlier diagnostics, and stratified splitters.
   - `features/`: Train-only Information Gain ranker and PCA variance reducer.
   - `models/knn/`: Five independent KNN classes (`StandardKNN`, `EuclideanKNN`, `FeatureWeightedKNN`, `AdaptiveKKNN`, `ImprovedKNN`) with chunked neighbor queries and `predict_with_evidence(...)`.
   - `models/baselines/`: Wrappers for Decision Tree, Random Forest, SVM (`SVC` / `Nystroem + Calibrated LinearSVC`), Naive Bayes, and `LabelEncodedMLP`.
   - `models/bundle.py`: Self-contained `NIDSModelBundle` packaging `IG -> Preprocessor -> optional PCA -> Estimator` plus reference neighbors for explainability.
   - `tracking/mlflow_tracker.py`: SQLite-backed MLflow 3.x experiment logger.
3. **Backend API (`backend/app/`)**:
   - Loads `artifacts/models/registry.json` at startup (`AllowlistedModelRegistry`) enforcing strict directory containment—never accepts user-supplied paths.
   - Preloads primary NSL-KDD and CICIDS2017 bundles at startup; caches additional allowlisted models on demand.
   - Persists prediction metadata (without raw packet payloads) to SQLite via [SQLiteHistoryRepository](file:///Users/mrbeast/Desktop/Antigravity_project/backend/app/db/repository.py).
4. **Streamlit Frontend (`frontend/`)**:
   - Simple 5-tab interface (`Overview & Attacks`, `Traffic Prediction`, `CSV Batch Analysis`, `Model Performance & Comparisons`, `History & Research`) using `st.bar_chart`, `st.line_chart`, `seaborn` confusion matrices, basic input fields with presets, and explicit offline/simulated replay disclaimers.
