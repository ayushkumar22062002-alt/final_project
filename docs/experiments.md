# Experimental Results & Paper Comparison

> **Important Distinction**: Section 1 quotes the results published in the original IEEE ISCTT 2025 paper (*Wang et al., 2025*). Sections 2–4 report **our observed empirical results** produced by reproducible scripts in `src/nids/pipelines/run_experiments.py` and logged in `mlruns/mlflow.db`.

---

## 1. Original IEEE 2025 Paper Reference (As Published)

- **Reported Multiclass Headline Metrics**: Accuracy = `93.7%`, F1-Score = `0.924`, AUC = `0.962`.
- **Reported Distance Study**: Euclidean distance avg accuracy = `91.9%`.
- **Reported Feature Reduction (NSL-KDD)**: `41 → 23` IG features → `12` PCs (`95.57%` cumulative variance).

---

## 2. Observed Results: NSL-KDD (Full Dataset, Locked `KDDTest+`)

Split sizes: **Train = `107,064` (multiclass) / `107,063` (binary)** after train deduplication | **Val = `18,896`** | **Locked Test (`KDDTest+`) = `22,544`** (contains **17 unseen attack subtypes**).
PCA (95% threshold): `13` components (`95.08%` one-hot multiclass / `95.76%` binary).

### Multiclass Classification (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`)

| Model | Space | Accuracy | Macro F1 | Weighted F1 | Weighted ROC-AUC | Fit (s) | Predict (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Improved KNN (IG-Weighted)** | IG-Selected (Scaled) | **0.7630** | **0.5110** | **0.7257** | 0.8202 | 0.08 | 19.93 |
| Naive Bayes | PCA (13 PCs) | 0.7181 | 0.5063 | 0.6866 | 0.8319 | 0.03 | 0.01 |
| Euclidean KNN (K=5) | PCA (13 PCs) | 0.7454 | 0.5000 | 0.7072 | 0.8178 | 0.08 | 0.74 |
| Adaptive-K KNN | PCA (13 PCs) | 0.7448 | 0.4989 | 0.7066 | 0.8123 | 0.07 | 12.66 |
| SVM (Nystroem RBF) | PCA (13 PCs) | 0.7434 | 0.4944 | 0.7051 | 0.9037 | 37.17 | 0.15 |
| Random Forest | PCA (13 PCs) | 0.7381 | 0.4941 | 0.6972 | **0.9127** | 5.34 | 0.06 |
| Standard KNN (Manhattan, K=5) | PCA (13 PCs) | 0.7390 | 0.4935 | 0.7008 | 0.8139 | 0.06 | 1.28 |
| MLP | PCA (13 PCs) | 0.7401 | 0.4835 | 0.7022 | 0.8976 | 7.55 | 0.02 |
| Decision Tree | PCA (13 PCs) | 0.7394 | 0.4826 | 0.6962 | 0.7450 | 2.10 | 0.00 |
| Improved KNN (PCA) | PCA (13 PCs) | 0.7261 | 0.4798 | 0.6880 | 0.7907 | 0.07 | 12.51 |
| Feature-Weighted KNN | PCA (13 PCs) | 0.7253 | 0.4788 | 0.6869 | 0.8001 | 0.07 | 0.75 |

**Per-Class F1 Highlights (`KDDTest+`)**:
- `Improved KNN (IG-Weighted)`: `DoS = 0.8798`, `Normal = 0.7872`, `Probe = 0.7167`, `R2L = 0.1441`, `U2R = 0.0270`.
- `Random Forest`: `DoS = 0.8323`, `Normal = 0.7640`, `Probe = 0.7676`, `R2L = 0.0796`, `U2R = 0.0270`.
- *(Note: On validation split derived from `KDDTrain+`, KNN models reach ~99.2% accuracy; the drop to ~76.3% on `KDDTest+` reflects the documented domain shift of 17 unseen test subtypes and a 16× jump in R2L proportion.)*

### Binary Classification (`Normal` vs. `Attack`)

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | **0.7816** | **0.7814** | **0.7805** | 0.8477 |
| **Improved KNN (IG-Weighted)** | 0.7783 | 0.7778 | 0.7762 | 0.8255 |
| Adaptive-K KNN | 0.7605 | 0.7590 | 0.7564 | 0.8121 |
| Euclidean KNN | 0.7583 | 0.7568 | 0.7541 | 0.8202 |
| SVM (Nystroem RBF) | 0.7570 | 0.7554 | 0.7528 | 0.8512 |
| Random Forest | 0.7438 | 0.7426 | 0.7401 | **0.9125** |

---

## 3. Observed Results: CICIDS2017 (**10% Stratified Sample**)

> **Sampling Scope**: Because exhaustive nearest-neighbor evaluation over 2.83M rows requires distributed/ANN indexing, these CICIDS2017 experiments evaluate a reproducible **10% stratified sample** preserving rare classes (`Train = 189,708`, `Val = 42,539`, `Test = 42,540`; `25` IG features → `10` PCA components at `95.02%` variance).

### Multiclass Classification (7 Categories)

| Model | Space | Accuracy | Macro F1 | Weighted F1 | Weighted ROC-AUC | Fit (s) | Predict (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | PCA (10 PCs) | 0.9836 | **0.7643** | 0.9832 | **0.9987** | 10.79 | 0.11 |
| **Improved KNN (IG-Weighted)** | IG-Selected (Scaled) | 0.9820 | 0.7548 | 0.9819 | 0.9916 | 0.09 | 32.17 |
| Improved KNN (PCA) | PCA (10 PCs) | 0.9735 | 0.7539 | 0.9732 | 0.9907 | 0.12 | 23.07 |
| Decision Tree | PCA (10 PCs) | **0.9873** | 0.7411 | **0.9871** | 0.9903 | 2.53 | 0.01 |
| Standard KNN (Manhattan) | PCA (10 PCs) | 0.9771 | 0.7374 | 0.9770 | 0.9929 | 0.12 | 1.44 |
| Euclidean KNN | PCA (10 PCs) | 0.9767 | 0.7351 | 0.9766 | 0.9927 | 0.12 | 1.39 |
| Adaptive-K KNN | PCA (10 PCs) | 0.9709 | 0.7314 | 0.9705 | 0.9903 | 0.12 | 22.93 |
| Feature-Weighted KNN | PCA (10 PCs) | 0.9767 | 0.7275 | 0.9765 | 0.9929 | 0.13 | 1.41 |
| MLP | PCA (10 PCs) | 0.9560 | 0.5653 | 0.9540 | 0.9936 | 16.62 | 0.04 |
| SVM (Nystroem RBF) | PCA (10 PCs) | 0.9252 | 0.4155 | 0.9213 | 0.9777 | 239.93 | 0.27 |
| Naive Bayes | PCA (10 PCs) | 0.2984 | 0.1956 | 0.3448 | 0.8521 | 0.08 | 0.02 |

**Minority-Class F1 Highlights (`CICIDS2017`)**:
- `Improved KNN (IG-Weighted)` achieves the highest F1 on **Web Attack (`0.7170` vs `0.2800` Standard KNN and `0.5000` Random Forest)**, **Brute Force (`0.9788`)**, and **Botnet (`0.7083`)**.
- Binary CICIDS2017 (10% sample): `Random Forest` leads at `0.9957` Acc / `0.9931` Macro-F1 / `0.9995` AUC, followed by `Decision Tree` (`0.9932`) and `Improved KNN (IG-Weighted)` (`0.9894` Acc / `0.9834` Macro-F1).

---

## 4. Key Takeaways

1. **Feature-space preservation matters**: Applying IG weights in the selected feature space (`Improved KNN (IG-Weighted)`) consistently outperforms PCA-compressed KNN on accuracy, macro-F1, and minority Web Attack / R2L detection.
2. **Latency reality check**: While KNN training/indexing is near-instant (`0.06–0.13s`), adaptive per-sample entropy $K$ search predicts in `12.5–32.2s` over 22k–42k test samples vs. `<0.15s` for Random Forest / Decision Tree.
