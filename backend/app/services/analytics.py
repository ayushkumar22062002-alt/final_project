"""Analytics and experiment metadata service reading saved EDA, feature, and MLflow artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from nids.tracking import list_mlflow_runs


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


class AnalyticsService:
    """Serves overview, attack distribution, model performance, feature importance, and MLflow runs."""

    def __init__(self, artifacts_dir: Path, mlruns_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.mlruns_dir = mlruns_dir

    def get_overview(
        self,
        dataset: str | None = None,
        history_records: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        eda_nsl = _read_json_if_exists(self.artifacts_dir / "eda" / "nsl_kdd_eda.json")
        eda_cic = _read_json_if_exists(self.artifacts_dir / "eda" / "cicids2017_eda.json")
        comp = _read_json_if_exists(self.artifacts_dir / "experiments" / "comparison_summary.json")

        datasets_overview: dict[str, Any] = {}
        if eda_nsl and dataset in (None, "nsl_kdd"):
            datasets_overview["nsl_kdd"] = {
                "total_rows": eda_nsl["combined_rows"],
                "train_rows": eda_nsl["train"]["n_rows"],
                "test_rows": eda_nsl["test"]["n_rows"],
                "feature_count": eda_nsl["feature_count"],
                "normal_count": (
                    eda_nsl["train"]["binary_distribution"]["Normal"]
                    + eda_nsl["test"]["binary_distribution"]["Normal"]
                ),
                "attack_count": (
                    eda_nsl["train"]["binary_distribution"]["Attack"]
                    + eda_nsl["test"]["binary_distribution"]["Attack"]
                ),
                "test_multiclass_distribution": eda_nsl["test"]["multiclass_distribution"],
            }
        if eda_cic and dataset in (None, "cicids2017"):
            datasets_overview["cicids2017"] = {
                "total_rows": eda_cic["total_rows"],
                "feature_count": eda_cic["feature_count"],
                "normal_count": eda_cic["binary_distribution"]["Normal"],
                "attack_count": eda_cic["binary_distribution"]["Attack"],
                "multiclass_distribution": eda_cic["multiclass_distribution"],
            }

        history = history_records or []
        hist_total = sum(int(item.get("batch_size", 1)) for item in history)
        hist_attacks = sum(
            int(item.get("batch_size", 1)) if item.get("is_attack") else 0
            for item in history
        )
        if dataset:
            filtered = [item for item in history if item.get("dataset") == dataset]
            hist_total = sum(int(item.get("batch_size", 1)) for item in filtered)
            hist_attacks = sum(
                int(item.get("batch_size", 1)) if item.get("is_attack") else 0
                for item in filtered
            )

        return {
            "datasets": datasets_overview,
            "prediction_telemetry": {
                "total_analyzed_connections": hist_total,
                "detected_attack_count": hist_attacks,
                "normal_traffic_count": max(0, hist_total - hist_attacks),
                "attack_detection_rate": round(hist_attacks / hist_total, 4)
                if hist_total > 0
                else 0.0,
            },
            "paper_reference": (comp or {}).get("paper_reported_reference"),
            "observed_highlights": (comp or {}).get("observed_experiments"),
        }

    def get_attacks_breakdown(self, dataset: str = "nsl_kdd") -> dict[str, Any]:
        if dataset == "nsl_kdd":
            eda = _read_json_if_exists(self.artifacts_dir / "eda" / "nsl_kdd_eda.json")
            if not eda:
                return {"dataset": dataset, "available": False}
            return {
                "dataset": "nsl_kdd",
                "available": True,
                "train_multiclass": eda["train"]["multiclass_distribution"],
                "test_multiclass": eda["test"]["multiclass_distribution"],
                "train_subtypes": eda["train"]["raw_attack_subtypes"],
                "test_subtypes": eda["test"]["raw_attack_subtypes"],
                "unseen_test_subtypes": eda["unseen_test_attack_subtypes"],
            }
        if dataset == "cicids2017":
            eda = _read_json_if_exists(self.artifacts_dir / "eda" / "cicids2017_eda.json")
            if not eda:
                return {"dataset": dataset, "available": False}
            return {
                "dataset": "cicids2017",
                "available": True,
                "multiclass_distribution": eda["multiclass_distribution"],
                "multiclass_percentage": eda["multiclass_percentage"],
                "raw_label_distribution": eda["raw_label_distribution"],
                "missing_values_by_column": eda["missing_values_by_column"],
                "infinite_values_by_column": eda["infinite_values_by_column"],
            }
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    def get_performance(
        self,
        dataset: str = "nsl_kdd",
        classification_mode: str = "multiclass",
    ) -> dict[str, Any]:
        res_path = self.artifacts_dir / "experiments" / f"{dataset}_{classification_mode}_results.json"
        data = _read_json_if_exists(res_path)
        comp = _read_json_if_exists(self.artifacts_dir / "experiments" / "comparison_summary.json")
        if not data:
            return {
                "dataset": dataset,
                "classification_mode": classification_mode,
                "available": False,
                "models": [],
            }
        return {
            **data,
            "available": True,
            "paper_reported_reference": (comp or {}).get("paper_reported_reference"),
        }

    def get_feature_importance(self, dataset: str = "nsl_kdd") -> dict[str, Any]:
        ig_path = self.artifacts_dir / "features" / f"{dataset}_ig_rankings.json"
        ig_data = _read_json_if_exists(ig_path)
        if dataset == "nsl_kdd":
            pca_onehot = _read_json_if_exists(self.artifacts_dir / "features" / "nsl_kdd_pca_onehot.json")
            pca_ordinal = _read_json_if_exists(self.artifacts_dir / "features" / "nsl_kdd_pca_ordinal.json")
            summary = _read_json_if_exists(self.artifacts_dir / "features" / "nsl_kdd_feature_summary.json")
            return {
                "dataset": dataset,
                "information_gain": ig_data,
                "pca_onehot": pca_onehot,
                "pca_ordinal": pca_ordinal,
                "summary": summary,
            }
        pca_data = _read_json_if_exists(self.artifacts_dir / "features" / f"{dataset}_pca.json")
        summary = _read_json_if_exists(self.artifacts_dir / "features" / f"{dataset}_feature_summary.json")
        return {
            "dataset": dataset,
            "information_gain": ig_data,
            "pca": pca_data,
            "summary": summary,
        }

    def get_experiments(self, max_results: int = 100) -> dict[str, Any]:
        runs = list_mlflow_runs(tracking_uri=self.mlruns_dir, max_results=max_results)
        comp = _read_json_if_exists(self.artifacts_dir / "experiments" / "comparison_summary.json")
        return {
            "mlflow_runs": runs,
            "comparison_summary": comp,
        }

    def get_demo_samples(self, dataset: str = "nsl_kdd", limit: int = 12) -> list[dict[str, Any]]:
        """Return anonymized feature vectors from test datasets for offline replay & UI testing."""
        from nids.config import resolve_project_path
        from nids.data.schemas import NSL_KDD_FEATURE_NAMES

        if dataset == "nsl_kdd":
            test_file = resolve_project_path("data/raw/nsl_kdd/KDDTest+.txt")
            if test_file.exists():
                from nids.data.loader import load_nsl_kdd_split

                df = load_nsl_kdd_split(test_file)
                # Pick diverse classes evenly for demo replay
                picked = []
                per_cls = max(1, limit // 5)
                for cls_name in ["Normal", "DoS", "Probe", "R2L", "U2R"]:
                    sub = df[df["target_multiclass"] == cls_name].head(per_cls)
                    for _, row in sub.iterrows():
                        picked.append(
                            {
                                "ground_truth": str(row["target_multiclass"]),
                                "raw_label": str(row["raw_label"]),
                                "features": {col: row[col] for col in NSL_KDD_FEATURE_NAMES},
                            }
                        )
                return picked[:limit]
        elif dataset == "cicids2017":
            raw_dir = resolve_project_path("data/raw/cicids2017")
            pq_files = sorted(raw_dir.glob("*.parquet"))
            if pq_files:
                import pyarrow.parquet as pq

                from nids.data.loader import _annotate_cicids_chunk

                pf = pq.ParquetFile(pq_files[0])
                batch = next(pf.iter_batches(batch_size=10_000)).to_pandas()
                df = _annotate_cicids_chunk(batch, pq_files[0].name)
                feature_cols = [
                    c
                    for c in df.columns
                    if c not in {"Label", "raw_label", "target_multiclass", "target_binary", "Fwd Header Length.1"}
                ]
                picked = []
                for cls_name in df["target_multiclass"].unique():
                    sub = df[df["target_multiclass"] == cls_name].head(max(1, limit // 4))
                    for _, row in sub.iterrows():
                        picked.append(
                            {
                                "ground_truth": str(row["target_multiclass"]),
                                "raw_label": str(row["raw_label"]),
                                "features": {
                                    col: (
                                        float(row[col])
                                        if pd.notna(row[col]) and math.isfinite(float(row[col]))
                                        else 0.0
                                    )
                                    for col in feature_cols
                                },
                            }
                        )
                return picked[:limit]
        return []
