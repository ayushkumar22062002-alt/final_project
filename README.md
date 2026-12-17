# AI-Powered Network Intrusion Detection System (NIDS)

An end-to-end, reproducible cybersecurity research and full-stack detection platform built on the IEEE ISCTT 2025 paper *"Research on Network Security Threat Classification and Detection Based on KNN Algorithm"* (Wang et al., 2025).

> **Scope & Transparency**: Traffic monitoring in the dashboard operates strictly in **offline / simulated dataset replay and CSV upload mode** (not live packet capture). KNN neighbor vote ratios are explicitly labeled as **uncalibrated scores**, and original paper numbers are reported separately from our observed empirical metrics.

---

## Key Capabilities

- **Dual-Benchmark Support (Strict Schema Isolation)**:
  - **NSL-KDD** (`125,973` train / `22,544` locked `KDDTest+`, `41` Basic/Content/Temporal/Host features, `5` multiclass categories + binary).
  - **CICIDS2017** (`2,830,743` flow rows, `78` native features → `77` after duplicate column check, chunked/memory-aware Parquet & CSV loading, reproducible `10%` stratified sample mode).
- **Leak-Free Feature Pipeline**:
  - Train-only `±inf` → `NaN` median imputation, train deduplication, encoding (`onehot` / `ordinal`), and scaling (`StandardScaler`).
  - Train-only **Information Gain** feature ranking & selection (`top_k=23` for NSL-KDD, `25` for CICIDS2017).
  - Train-only **PCA** dimensionality reduction (`95%` variance threshold → `13` PCs on NSL-KDD, `10` PCs on sampled CICIDS2017).
- **5 Independent Custom KNN Variants + 5 ML Baselines**:
  - `StandardKNN`, `EuclideanKNN`, `FeatureWeightedKNN` (`ig` / `variance` / `uniform`), `AdaptiveKKNN` (nonnegative Shannon entropy $H(x,k) \ge 0$), and `ImprovedKNN` (both PCA-space and IG-weighted feature-space ablations).
  - Compared against Decision Tree, Random Forest, SVM, Naive Bayes, and MLP under identical splits and logged in **MLflow** (`mlruns/mlflow.db`).
- **Production-Style Backend & Simple Streamlit Dashboard**:
  - **FastAPI** backend with Pydantic v2 validation, allowlisted startup model registry, CSV batch security checks, neighbor-evidence explainability, and **SQLite** prediction history.
  - **Streamlit** tab-based dashboard (`Overview & Attacks`, `Traffic Prediction`, `CSV Batch Analysis`, `Model Performance & Comparisons`, `History & Research`).

---

## Repository Structure

```text
├── configs/                 # YAML configs (nsl_kdd.yaml, cicids2017.yaml, app.yaml)
├── src/nids/                # Core ML package (data, preprocessing, features, knn, baselines, evaluation, tracking)
├── backend/app/             # FastAPI service, allowlisted model registry, SQLite history repository
├── frontend/                # Tab-based Streamlit dashboard (app.py + api_client.py)
├── tests/                   # Pytest suite (covering Phases 2–10 + Streamlit client)
├── docker/                  # Backend & Streamlit Dockerfiles
├── docs/                    # Detailed methodology, architecture, experiments, and API docs
├── docker-compose.yml       # Full-stack local container orchestration
└── .github/workflows/ci.yml # CI pipeline (ruff, pytest)
```

---

## Quickstart (Local Development)

### 1. Python Environment Setup
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
```

### 2. Acquire Datasets & Run EDA
```bash
.venv/bin/python -m nids.pipelines.run_eda --dataset all
```

### 3. Train, Evaluate & Track All Experiments (MLflow)
```bash
.venv/bin/python -m nids.pipelines.run_experiments --dataset nsl_kdd --mode all
.venv/bin/python -m nids.pipelines.run_experiments --dataset cicids2017 --mode all
.venv/bin/python -m nids.pipelines.run_evaluation
```

### 4. Run Backend API & Streamlit Frontend
```bash
# Terminal 1: FastAPI backend (port 8000)
.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000

# Terminal 2: Streamlit dashboard (port 8501)
.venv/bin/streamlit run frontend/app.py
```
Open `http://localhost:8501` for the Streamlit dashboard and `http://localhost:8000/docs` for Swagger API docs.

### 5. Docker Compose Deployment
```bash
cp .env.example .env
docker compose up --build
```
Streamlit frontend is served on `http://localhost:8501` and FastAPI backend on `http://localhost:8000`.

---

## Summary of Observed Results vs. Original Paper

| Benchmark | Model / Reference | Accuracy | Macro F1 | Weighted F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **IEEE 2025 Paper (As Published)** | Improved KNN (paper headline) | 0.9370 | — | 0.924 (F1) | 0.962 |
| **NSL-KDD Multiclass (`KDDTest+`, full)** | **Improved KNN (IG-Weighted)** | **0.7630** | **0.5110** | **0.7257** | 0.8202 |
| **NSL-KDD Binary (`KDDTest+`, full)** | Decision Tree / Improved KNN (IG) | 0.7816 / 0.7783 | 0.7814 / 0.7778 | 0.7805 / 0.7762 | 0.8477 / 0.8255 |
| **CICIDS2017 Multiclass (10% sample)** | Random Forest / **Improved KNN (IG)** | 0.9836 / 0.9820 | **0.7643** / 0.7548 | 0.9832 / 0.9819 | **0.9987** / 0.9916 |
| **CICIDS2017 Binary (10% sample)** | Random Forest / **Improved KNN (IG)** | **0.9957** / 0.9894 | **0.9931** / 0.9834 | **0.9956** / 0.9894 | **0.9995** / 0.9942 |

*(See [docs/experiments.md](file:///Users/mrbeast/Desktop/Antigravity_project/docs/experiments.md) for all 11 models, minority-class F1 tables, and latency benchmarks.)*

---

## Detailed Documentation
- [docs/research_methodology.md](file:///Users/mrbeast/Desktop/Antigravity_project/docs/research_methodology.md) — Paper methodology, mathematical corrections, IG & PCA analysis
- [docs/architecture.md](file:///Users/mrbeast/Desktop/Antigravity_project/docs/architecture.md) — System design, security controls, and component boundaries
- [docs/experiments.md](file:///Users/mrbeast/Desktop/Antigravity_project/docs/experiments.md) — Full experimental tables and minority-class evaluation
- [docs/api.md](file:///Users/mrbeast/Desktop/Antigravity_project/docs/api.md) — REST API endpoint reference

---

## Testing
```bash
.venv/bin/pytest tests/
.venv/bin/ruff check src backend frontend tests
```

## Limitations & Future Improvements
- **Adaptive-K Prediction Latency**: Per-sample entropy $K$ search over large training sets takes `12.5–32.2s` on 22k–42k test samples; future work can integrate approximate nearest neighbors (HNSW/FAISS) for full 2.83M-row CICIDS2017 KNN inference.
- **Rare Attack Recall**: Extreme minority classes (`U2R` with 52 training rows in NSL-KDD; `Infiltration`/`Heartbleed` in CICIDS2017) remain challenging without cost-sensitive sampling or few-shot anomaly modeling.
- **Unseen Attack Generalization**: `KDDTest+` contains 17 attack subtypes absent from `KDDTrain+`, illustrating why accuracy on random train splits (~99.2%) overstates open-set generalization (~76.3%).
