# Research Methodology & Mathematical Implementation

## 1. Primary Research Foundation
This system implements and empirically evaluates the methodology presented in:

> **J. Wang, P. Liu, P. Chen, and N. Wu**, *"Research on Network Security Threat Classification and Detection Based on KNN Algorithm,"* 2025 10th International Conference on Information Science, Computer Technology and Transportation (ISCTT), IEEE, pp. 73–78.

---

## 2. Dataset Separation & Schemas

The two benchmark datasets are maintained with strictly separate feature schemas, preprocessing pipelines, and artifact bundles:

1. **NSL-KDD** (`125,973` training rows, `22,544` official locked `KDDTest+` rows):
   - **41 native features** divided into 4 groups (Table II of paper): Basic (9), Content (13), Temporal (9), Host (10).
   - **Multiclass classes (5)**: `Normal`, `DoS`, `Probe`, `R2L`, `U2R`.
   - **Binary classes (2)**: `Normal` vs. `Attack`.
   - *Note on dataset composition*: Standard NSL-KDD taxonomy maps `httptunnel` (133 test rows) to `R2L`, yielding `2,887` R2L and `67` U2R rows in `KDDTest+` (whereas Table V of the paper reports `2,754` R2L and `200` U2R). Additionally, `KDDTest+` contains **17 attack subtypes unseen in `KDDTrain+`**.

2. **CICIDS2017** (`2,830,743` total rows across 4 Parquet shards mirrored from `MachineLearningCSV.zip`):
   - Preserves CICIDS2017's **native flow feature schema** (`78` features, `77` after removing the exact duplicate column `Fwd Header Length.1`) rather than forcing an incompatible 41-feature schema.
   - **Data quality findings**: `1,358` missing (`NaN`) cells in `Flow Bytes/s` and `4,376` infinite (`±inf`) cells (`1,509` in `Flow Bytes/s`, `2,867` in `Flow Packets/s`).
   - **Multiclass mapping**: `Normal Traffic` (`BENIGN`), `DoS/DDoS`, `Port Scanning`, `Brute Force`, `Web Attack`, `Botnet`, plus `Other Attack` (`Infiltration`: 36, `Heartbleed`: 11 — preserved transparently rather than silently dropped).

---

## 3. Leak-Free Preprocessing & Feature Engineering

All transformations are fitted strictly on training data (`X_train, y_train`) and applied to validation and test splits via [NIDSPreprocessor](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/preprocessing/pipeline.py):
- `±inf` → `NaN` conversion followed by train-fitted median imputation.
- Train-only exact-feature deduplication (`13` removed in NSL-KDD train; `8,807` removed in CICIDS2017 10% sample train).
- Categorical encoding (`OneHotEncoder(handle_unknown="ignore")` and configurable `OrdinalEncoder`) + `StandardScaler`.
- Stratified train/val/test splitting with fixed `random_seed: 42`.

---

## 4. Information Gain Feature Selection

Implemented in [InformationGainSelector](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/features/information_gain.py):

$$IG(Y, X) = H(Y) - H(Y \mid X)$$

$$H(Y) = -\sum_y p(y)\log_2 p(y), \qquad H(Y \mid X) = -\sum_x p(x)\sum_y p(y \mid x)\log_2 p(y \mid x)$$

- Continuous features are discretized on training data only via `KBinsDiscretizer` (`n_bins=10`, `quantile` with automatic `uniform` fallback when zero-inflated features collapse quantile edges).
- **NSL-KDD (Top 23)**: Achieves `20 / 23` feature overlap with Table III of the paper (`service`, `src_bytes`, `flag`, `dst_host_diff_srv_rate`, `dst_host_srv_count`, etc.).
- **CICIDS2017 (Top 25)**: Led by `Init_Win_bytes_backward`, `Bwd Packet Length Mean`, `Avg Bwd Segment Size`, `Bwd Packet Length Max`, `Max Packet Length`, and `Destination Port`.

---

## 5. PCA Dimensionality Reduction

Implemented in [PCAReducer](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/features/pca_reducer.py) after standard scaling on training data only, targeting `variance_threshold = 0.95`:

- **Paper report**: `12` components explaining `95.57%` variance on NSL-KDD.
- **Our observed empirical check (not hardcoded)**:
  - NSL-KDD (`ordinal` 23 IG features): `12` PCs explain `93.7843%`; **13 PCs** are required to cross 95% (**95.6534%**).
  - NSL-KDD (`onehot` 104 encoded cols): `12` PCs explain `93.5539%`; **13 PCs** reach **95.0826%**.
  - CICIDS2017 (10% sample, 25 IG features): **10 PCs** reach **95.0203%**.

---

## 6. Mathematical Corrections & KNN Design

Implemented in [distances.py](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/models/knn/distances.py) and [classifiers.py](file:///Users/mrbeast/Desktop/Antigravity_project/src/nids/models/knn/classifiers.py):

1. **Euclidean & Weighted Euclidean Notation (Paper Eqs. 4 & 6)**:
   - The paper prints a double sum around the square root. We implement the true vector distances:
     $$d_{\text{euclid}}(x, y) = \sqrt{\sum_{j=1}^d (x_j - y_j)^2}, \qquad d_{\text{weighted}}(x, y) = \sqrt{\sum_{j=1}^d w_j (x_j - y_j)^2} \quad (w_j \ge 0)$$
   - Coordinate pre-scaling $x'_j = \sqrt{w_j}\,x_j$ allows exact weighted Euclidean nearest-neighbor lookup using spatial trees (`KDTree`/`BallTree`) and BLAS vectorization.
2. **Nonnegative Shannon Entropy for Adaptive $K$ (Paper Eq. 5)**:
   - Paper Eq. (5) omits the leading minus sign ($H = \sum p_i \log p_i \le 0$), which would invert minimization. We implement standard nonnegative Shannon entropy:
     $$H(x, k) = -\sum_{i} p_i(x, k)\log_2 p_i(x, k) \ge 0$$
   - Evaluates $K \in [K_{\min}=3, K_{\max}]$ (with $K_{\max} = \lfloor\sqrt{n}\rfloor$ or configurable cap) in a single $K_{\max}$-neighbor query per sample, supporting `smallest` or `largest` tie-breaking when neighborhoods tie at $H = 0$.
3. **Feature Weighting Modes & PCA-vs-IG Ablation**:
   - Supports `ig` (Information Gain weights), `variance` (PCA explained variance weights), and `uniform` weights.
   - Empirically, applying IG weights directly in the scaled IG-selected feature space (`Improved KNN (IG-Weighted)`) outperformed PCA-space weighting (`Improved KNN (PCA)`) on both NSL-KDD (`76.30%` vs `72.61%` multiclass accuracy) and CICIDS2017 (`98.20%` vs `97.35%`).
