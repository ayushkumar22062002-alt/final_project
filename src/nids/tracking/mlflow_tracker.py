"""MLflow experiment tracking integration."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import mlflow

from nids.config import resolve_project_path


def _resolve_tracking_uri(tracking_uri: str | Path) -> tuple[str, Path]:
    """Convert a directory or sqlite URI into a modern MLflow 3.x SQLite tracking URI."""
    raw = str(tracking_uri)
    if raw.startswith("sqlite:///"):
        db_part = raw.removeprefix("sqlite:///")
        db_path = resolve_project_path(db_part)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path}", db_path.parent
    dir_path = resolve_project_path(tracking_uri)
    dir_path.mkdir(parents=True, exist_ok=True)
    db_path = dir_path / "mlflow.db"
    return f"sqlite:///{db_path}", dir_path


class MLflowExperimentLogger:
    """Wrapper around MLflow tracking for reproducible NIDS experiment logging."""

    def __init__(self, experiment_name: str, tracking_uri: str | Path = "mlruns") -> None:
        uri, artifact_dir = _resolve_tracking_uri(tracking_uri)
        self.tracking_uri = uri
        self.artifact_root = (artifact_dir / "artifacts").as_uri()
        (artifact_dir / "artifacts").mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(self.tracking_uri)
        client = mlflow.tracking.MlflowClient(tracking_uri=self.tracking_uri)
        if client.get_experiment_by_name(experiment_name) is None:
            client.create_experiment(experiment_name, artifact_location=self.artifact_root)
        mlflow.set_experiment(experiment_name)
        self.experiment_name = experiment_name

    def log_experiment_run(
        self,
        run_name: str,
        params: dict[str, Any],
        metrics: dict[str, Any],
        tags: dict[str, str] | None = None,
        artifact_paths: list[Path] | None = None,
    ) -> str:
        """Log a single model evaluation run to MLflow and return the run_id."""
        with mlflow.start_run(run_name=run_name) as run:
            if tags:
                mlflow.set_tags(tags)

            flat_params = {
                str(k): (json.dumps(v) if isinstance(v, (dict, list)) else str(v))
                for k, v in params.items()
            }
            mlflow.log_params(flat_params)

            scalar_metrics: dict[str, float] = {}
            for key in (
                "accuracy",
                "precision_macro",
                "precision_weighted",
                "recall_macro",
                "recall_weighted",
                "macro_f1",
                "weighted_f1",
                "roc_auc_macro",
                "roc_auc_weighted",
                "fit_seconds",
                "predict_seconds",
                "model_size_bytes",
            ):
                val = metrics.get(key)
                if isinstance(val, (int, float)):
                    scalar_metrics[key] = float(val)

            for cls_name, cls_stats in metrics.get("per_class", {}).items():
                safe_cls = (
                    cls_name.replace("/", "_").replace(" ", "_").replace("-", "_")
                )
                scalar_metrics[f"f1_{safe_cls}"] = float(cls_stats["f1"])
                scalar_metrics[f"recall_{safe_cls}"] = float(cls_stats["recall"])

            mlflow.log_metrics(scalar_metrics)

            with tempfile.TemporaryDirectory() as tmpdir:
                metrics_file = Path(tmpdir) / "evaluation_metrics.json"
                metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                mlflow.log_artifact(str(metrics_file), artifact_path="evaluation")

            for art in artifact_paths or []:
                if art.exists():
                    mlflow.log_artifact(str(art), artifact_path="model_artifacts")

            return run.info.run_id


def list_mlflow_runs(
    tracking_uri: str | Path = "mlruns",
    max_results: int = 100,
) -> list[dict[str, Any]]:
    """Query logged MLflow runs across all experiments for API / dashboard consumption."""
    uri, dir_path = _resolve_tracking_uri(tracking_uri)
    if not (dir_path / "mlflow.db").exists() and not str(tracking_uri).startswith("sqlite:///"):
        return []
    mlflow.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    experiments = client.search_experiments()
    runs_out: list[dict[str, Any]] = []
    for exp in experiments:
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            max_results=max_results,
            order_by=["start_time DESC"],
        )
        for r in runs:
            runs_out.append(
                {
                    "run_id": r.info.run_id,
                    "experiment_name": exp.name,
                    "run_name": r.info.run_name,
                    "status": r.info.status,
                    "start_time_ms": r.info.start_time,
                    "params": dict(r.data.params),
                    "metrics": dict(r.data.metrics),
                    "tags": {
                        k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")
                    },
                }
            )
    return runs_out
