"""Simple, tab-based Streamlit frontend for the AI-Powered NIDS."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

# Ensure project root is importable when launched via `streamlit run frontend/app.py`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from frontend.api_client import NIDSApiClient

NSL_BASIC_FIELDS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "logged_in",
    "count",
    "srv_count",
    "serror_rate",
    "dst_host_count",
    "dst_host_srv_count",
]

CICIDS_BASIC_FIELDS = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Bwd Packet Length Mean",
    "Max Packet Length",
    "Average Packet Size",
    "Init_Win_bytes_backward",
]


def _get_client() -> NIDSApiClient:
    default_url = os.environ.get("NIDS_API_BASE_URL", "http://localhost:8000")
    return NIDSApiClient(base_url=default_url)


def _render_overview_tab(client: NIDSApiClient) -> None:
    st.subheader("Overview & Attack Analytics")
    st.info(
        "Offline / Simulated Analysis Mode: Analyzes benchmark datasets, uploaded CSVs, "
        "and manual/replayed connection features — not live network packet sniffing."
    )

    dataset_choice = st.selectbox(
        "Dataset Scope",
        ["all", "nsl_kdd", "cicids2017"],
        format_func=lambda x: "All Datasets" if x == "all" else x.upper(),
        key="overview_ds",
    )
    ds_param = None if dataset_choice == "all" else dataset_choice
    overview = client.get_overview(ds_param)
    telemetry = overview.get("prediction_telemetry", {})
    has_telemetry = telemetry.get("total_analyzed_connections", 0) > 0

    datasets_info = overview.get("datasets", {})
    if has_telemetry:
        total_conn = telemetry["total_analyzed_connections"]
        normal_conn = telemetry["normal_traffic_count"]
        attack_conn = telemetry["detected_attack_count"]
        attack_rate = telemetry["attack_detection_rate"] * 100.0
        caption = "Session API / CSV telemetry"
    else:
        total_conn = sum(d.get("total_rows", 0) for d in datasets_info.values())
        normal_conn = sum(d.get("normal_count", 0) for d in datasets_info.values())
        attack_conn = sum(d.get("attack_count", 0) for d in datasets_info.values())
        attack_rate = (attack_conn / total_conn * 100.0) if total_conn > 0 else 0.0
        caption = "Benchmark dataset corpus"

    dist_map: dict[str, int] = {}
    for ds_name, ds_val in datasets_info.items():
        src = (
            ds_val.get("test_multiclass_distribution")
            if ds_name == "nsl_kdd"
            else ds_val.get("multiclass_distribution")
        )
        if src:
            for k, v in src.items():
                dist_map[k] = dist_map.get(k, 0) + int(v)

    top_attack = next(
        (
            k
            for k, _ in sorted(dist_map.items(), key=lambda kv: -kv[1])
            if k not in ("Normal", "Normal Traffic")
        ),
        "N/A",
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Analyzed Connections", f"{total_conn:,}", caption)
    c2.metric("Normal Traffic", f"{normal_conn:,}")
    c3.metric("Detected Attacks", f"{attack_conn:,}")
    c4.metric("Attack Rate", f"{attack_rate:.2f}%")
    c5.metric("Top Attack Class", top_attack)

    col_left, col_right = st.columns([2, 1])
    with col_left:
        st.markdown("#### Attack Category Distribution")
        if dist_map:
            dist_df = pd.DataFrame(
                [{"Category": k, "Connections": v} for k, v in dist_map.items()]
            ).sort_values("Connections", ascending=False)
            st.bar_chart(dist_df.set_index("Category"))
    with col_right:
        st.markdown("#### Recent Predictions")
        recent = client.get_history(dataset=ds_param, limit=8)
        if recent:
            st.dataframe(
                pd.DataFrame(recent)[
                    ["predicted_class", "model_name", "dataset", "batch_size"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.caption("No predictions logged yet. Try Traffic Prediction or CSV Batch tabs.")

    st.divider()
    detail_ds = st.selectbox(
        "Inspect Detailed Attack Taxonomy",
        ["nsl_kdd", "cicids2017"],
        format_func=str.upper,
        key="attack_detail_ds",
    )
    attacks = client.get_attacks(detail_ds)
    if detail_ds == "nsl_kdd" and attacks.get("available"):
        st.caption(
            f"NSL-KDD KDDTest+ includes **{len(attacks.get('unseen_test_subtypes', []))} unseen attack subtypes** "
            f"not present in KDDTrain+: {', '.join(attacks.get('unseen_test_subtypes', []))}"
        )
        sub_df = pd.DataFrame(
            [
                {"Subtype": k, "KDDTest+ Count": v}
                for k, v in attacks.get("test_subtypes", {}).items()
            ]
        ).sort_values("KDDTest+ Count", ascending=False)
        st.dataframe(sub_df, use_container_width=True, hide_index=True)
    elif detail_ds == "cicids2017" and attacks.get("available"):
        st.caption(
            f"CICIDS2017 raw quality check: {attacks.get('missing_values_by_column')} missing cells, "
            f"{attacks.get('infinite_values_by_column')} infinite cells (cleaned on train split)."
        )
        raw_df = pd.DataFrame(
            [
                {"Raw Label": k, "Count": v}
                for k, v in attacks.get("raw_label_distribution", {}).items()
            ]
        ).sort_values("Count", ascending=False)
        st.dataframe(raw_df, use_container_width=True, hide_index=True)


def _render_prediction_tab(client: NIDSApiClient) -> None:
    st.subheader("Traffic Prediction")
    st.caption("Select a dataset & model, load a sample preset or edit basic traffic inputs, and classify.")

    c1, c2, c3 = st.columns(3)
    dataset = c1.selectbox("Dataset", ["nsl_kdd", "cicids2017"], format_func=str.upper, key="pred_ds")
    mode = c2.selectbox("Classification Mode", ["multiclass", "binary"], key="pred_mode")
    models = client.list_models(dataset=dataset, classification_mode=mode)
    if not models:
        st.warning("No trained models available for this dataset/mode.")
        return

    preferred_idx = next(
        (i for i, m in enumerate(models) if "improved_knn_ig_weighted" in m["model_id"]), 0
    )
    selected_model = c3.selectbox(
        "Model",
        models,
        index=preferred_idx,
        format_func=lambda m: f"{m['model_name']} (Acc {m['test_accuracy']*100:.1f}%)",
        key="pred_model",
    )
    model_id = selected_model["model_id"]
    schema = client.get_model_schema(model_id)
    samples = client.get_demo_samples(dataset=dataset, limit=10)

    state_key = f"pred_features_{dataset}"
    if state_key not in st.session_state:
        if samples:
            st.session_state[state_key] = dict(samples[0]["features"])
        else:
            st.session_state[state_key] = {
                col: ("tcp" if col in schema["categorical_features"] else 0.0)
                for col in schema["required_features"]
            }

    if samples:
        st.markdown("**Quick Load Sample Preset:**")
        btn_cols = st.columns(min(5, len(samples)))
        for idx, sample in enumerate(samples[:5]):
            label = f"{sample['ground_truth']} ({sample['raw_label']})"
            if btn_cols[idx].button(label, key=f"preset_{dataset}_{idx}", use_container_width=True):
                st.session_state[state_key] = dict(sample["features"])

    current_feats: dict[str, Any] = dict(st.session_state[state_key])
    basic_cols = [
        c
        for c in (NSL_BASIC_FIELDS if dataset == "nsl_kdd" else CICIDS_BASIC_FIELDS)
        if c in schema["required_features"]
    ]
    extra_cols = [c for c in schema["required_features"] if c not in basic_cols]
    cat_set = set(schema["categorical_features"])

    with st.form("traffic_predict_form"):
        st.markdown("#### Basic Traffic Input Fields")
        grid = st.columns(4)
        updated_feats = dict(current_feats)
        for idx, col in enumerate(basic_cols):
            cell = grid[idx % 4]
            val = current_feats.get(col, "" if col in cat_set else 0.0)
            if col in cat_set:
                updated_feats[col] = cell.text_input(col, value=str(val))
            else:
                updated_feats[col] = cell.number_input(col, value=float(val), format="%.4f")

        if extra_cols:
            with st.expander(f"Remaining {len(extra_cols)} Features (pre-filled defaults)"):
                egrid = st.columns(4)
                for idx, col in enumerate(extra_cols):
                    cell = egrid[idx % 4]
                    val = current_feats.get(col, "" if col in cat_set else 0.0)
                    if col in cat_set:
                        updated_feats[col] = cell.text_input(col, value=str(val))
                    else:
                        updated_feats[col] = cell.number_input(col, value=float(val), format="%.4f")

        submitted = st.form_submit_button("Classify Traffic", type="primary")

    if submitted:
        st.session_state[state_key] = updated_feats
        res = client.predict_single(model_id, updated_feats, source="streamlit_single")
        if res["is_attack"]:
            st.error(f"Predicted Threat: **{res['predicted_class']}** ({res['model_name']})")
        else:
            st.success(f"Predicted Normal: **{res['predicted_class']}** ({res['model_name']})")

        score_label = (
            "Uncalibrated Neighbor Vote Ratio (not calibrated confidence)"
            if res["score_type"] == "uncalibrated_score"
            else "Model Probability Output"
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("Score Type", "Uncalibrated Score" if res["score_type"] == "uncalibrated_score" else "Probability")
        m2.metric("Adaptive K", str(res["chosen_k"]) if res.get("chosen_k") is not None else "Fixed")
        m3.metric(
            "Neighborhood Entropy",
            f"{res['neighborhood_entropy_bits']:.4f} bits"
            if res.get("neighborhood_entropy_bits") is not None
            else "N/A",
        )
        st.caption(score_label)

        col_s, col_n = st.columns(2)
        with col_s:
            st.markdown("##### Class Scores")
            score_df = pd.DataFrame(
                [{"Class": k, "Score": v} for k, v in res["scores"].items()]
            ).sort_values("Score", ascending=False)
            st.bar_chart(score_df.set_index("Class"))
        with col_n:
            st.markdown("##### Nearest Training Neighbors")
            st.dataframe(
                pd.DataFrame(res["nearest_training_examples"]),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("##### Top Information Gain Feature Evidence")
        st.dataframe(
            pd.DataFrame(res["top_ig_feature_evidence"]),
            use_container_width=True,
            hide_index=True,
        )


def _render_batch_tab(client: NIDSApiClient) -> None:
    st.subheader("CSV Batch Prediction")
    models = client.list_models()
    if not models:
        st.warning("No models registered.")
        return

    selected_model = st.selectbox(
        "Target Model",
        models,
        format_func=lambda m: f"[{m['dataset'].upper()} / {m['classification_mode']}] {m['model_name']}",
        key="batch_model",
    )
    uploaded = st.file_uploader("Upload Network Traffic CSV", type=["csv"])

    if uploaded is not None and st.button("Run Batch Inference", type="primary"):
        res = client.predict_batch_csv(
            selected_model["model_id"], uploaded.name, uploaded.getvalue()
        )
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total Rows", f"{res['total_rows']:,}")
        k2.metric("Normal", f"{res['normal_count']:,}")
        k3.metric("Attacks", f"{res['attack_count']:,}")
        k4.metric("Attack Rate", f"{res['attack_rate']*100:.2f}%")
        k5.metric("Top Attack", res["most_frequent_attack"] or "None")

        dist_df = pd.DataFrame(
            [{"Class": k, "Count": v} for k, v in res["class_distribution"].items()]
        ).sort_values("Count", ascending=False)
        st.bar_chart(dist_df.set_index("Class"))

        st.markdown("##### Predictions Preview (First 100 Rows)")
        st.dataframe(
            pd.DataFrame(res["predictions_preview"]),
            use_container_width=True,
            hide_index=True,
        )


def _render_performance_tab(client: NIDSApiClient) -> None:
    st.subheader("Model Performance & Comparisons")
    c1, c2 = st.columns(2)
    dataset = c1.selectbox("Dataset", ["nsl_kdd", "cicids2017"], format_func=str.upper, key="perf_ds")
    mode = c2.selectbox("Mode", ["multiclass", "binary"], key="perf_mode")

    perf = client.get_performance(dataset=dataset, classification_mode=mode)
    if not perf.get("available"):
        st.warning("No performance results found for this selection.")
        return

    st.caption(
        f"Scope: **{dataset.upper()} ({mode}, {perf.get('sample_mode', 'full')})** • "
        f"IG Top-K={perf.get('ig_top_k')} • PCA Components={perf.get('pca_n_components')} "
        f"({perf.get('pca_explained_variance_pct')}% variance)"
    )

    rows = []
    for m in perf["models"]:
        tm = m["test_metrics"]
        rows.append(
            {
                "Model": m["model_name"],
                "Accuracy": round(tm["accuracy"] * 100, 2),
                "Macro F1": round(tm["macro_f1"] * 100, 2),
                "Weighted F1": round(tm["weighted_f1"] * 100, 2),
                "ROC-AUC": round((tm["roc_auc_weighted"] or 0.0) * 100, 2),
                "Fit (s)": tm["fit_seconds"],
                "Predict (s)": tm["predict_seconds"],
            }
        )
    df_cmp = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)

    st.markdown("#### Model Comparison (% Scores)")
    st.bar_chart(df_cmp.set_index("Model")[["Accuracy", "Macro F1", "Weighted F1", "ROC-AUC"]])
    st.dataframe(df_cmp, use_container_width=True, hide_index=True)

    st.divider()
    model_names = [m["model_name"] for m in perf["models"]]
    default_idx = (
        model_names.index("Improved KNN (IG-Weighted)")
        if "Improved KNN (IG-Weighted)" in model_names
        else 0
    )
    inspected_name = st.selectbox("Inspect Confusion Matrix & Per-Class Metrics", model_names, index=default_idx)
    inspected = next(m for m in perf["models"] if m["model_name"] == inspected_name)
    tm = inspected["test_metrics"]

    col_cm, col_cls = st.columns(2)
    with col_cm:
        st.markdown("##### Confusion Matrix (Row-Normalized %)")
        cm = np.asarray(tm["confusion_matrix"], dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0) * 100.0
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            xticklabels=tm["labels"],
            yticklabels=tm["labels"],
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        st.pyplot(fig)
        plt.close(fig)

    with col_cls:
        st.markdown("##### Per-Class Metrics")
        cls_df = pd.DataFrame(
            [
                {
                    "Class": cls,
                    "Precision %": round(s["precision"] * 100, 2),
                    "Recall %": round(s["recall"] * 100, 2),
                    "F1 %": round(s["f1"] * 100, 2),
                    "Support": s["support"],
                }
                for cls, s in tm["per_class"].items()
            ]
        )
        st.dataframe(cls_df, use_container_width=True, hide_index=True)

    st.divider()
    feat_info = client.get_feature_importance(dataset=dataset)
    col_ig, col_pca = st.columns(2)
    with col_ig:
        st.markdown("##### Top Information Gain Features")
        rankings = (feat_info.get("information_gain") or {}).get("rankings", [])[:15]
        if rankings:
            ig_df = pd.DataFrame(rankings)[["feature", "information_gain"]].set_index("feature")
            st.bar_chart(ig_df)
    with col_pca:
        st.markdown("##### PCA Cumulative Explained Variance (%)")
        pca_block = (
            feat_info.get("pca_ordinal") or feat_info.get("pca_onehot")
            if dataset == "nsl_kdd"
            else feat_info.get("pca")
        )
        comps = (pca_block or {}).get("components", [])
        if comps:
            pca_df = pd.DataFrame(comps)[["component", "cumulative_variance_pct"]].set_index(
                "component"
            )
            st.line_chart(pca_df)

    paper_ref = perf.get("paper_reported_reference")
    if paper_ref:
        st.info(
            f"**Original IEEE 2025 Paper Reference (Reported by Authors):** "
            f"Accuracy={paper_ref['reported_headline_multiclass']['accuracy']*100:.1f}%, "
            f"F1={paper_ref['reported_headline_multiclass']['f1_score']}, "
            f"AUC={paper_ref['reported_headline_multiclass']['auc']}, "
            f"PCA={paper_ref['reported_pca']['nsl_kdd_components']} PCs "
            f"({paper_ref['reported_pca']['nsl_kdd_cumulative_variance_pct']}%). "
            f"Kept separate from our observed empirical metrics above."
        )


def _render_history_and_research_tab(client: NIDSApiClient) -> None:
    st.subheader("Prediction History & Research Summary")

    st.markdown("#### Simulated Offline Replay (Quick Test)")
    r1, r2, r3 = st.columns([2, 2, 1])
    sim_ds = r1.selectbox("Replay Dataset", ["nsl_kdd", "cicids2017"], format_func=str.upper, key="sim_ds")
    sim_models = client.list_models(dataset=sim_ds, classification_mode="multiclass")
    sim_model = r2.selectbox("Replay Model", sim_models, format_func=lambda m: m["model_name"], key="sim_m")
    if r3.button("Replay 5 Flows", use_container_width=True) and sim_models:
        samples = client.get_demo_samples(dataset=sim_ds, limit=5)
        replay_rows = []
        for s in samples:
            out = client.predict_single(sim_model["model_id"], s["features"], source="streamlit_replay")
            replay_rows.append(
                {
                    "Ground Truth": s["ground_truth"],
                    "Predicted": out["predicted_class"],
                    "Attack?": out["is_attack"],
                }
            )
        st.dataframe(pd.DataFrame(replay_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("#### Persisted Prediction History (SQLite)")
    f1, f2, f3 = st.columns(3)
    h_ds = f1.selectbox("Filter Dataset", ["", "nsl_kdd", "cicids2017"], key="hist_ds")
    h_cls = f2.text_input("Filter Class (exact)", value="", key="hist_cls")
    h_date = f3.text_input("Filter UTC Date (YYYY-MM-DD)", value="", key="hist_date")
    hist = client.get_history(dataset=h_ds or None, predicted_class=h_cls or None, date=h_date or None)
    if hist:
        st.dataframe(
            pd.DataFrame(hist)[
                [
                    "timestamp",
                    "dataset",
                    "model_name",
                    "predicted_class",
                    "is_attack",
                    "batch_size",
                    "source",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No prediction history matching current filters.")

    st.divider()
    st.markdown("#### About the Research (Wang et al., IEEE ISCTT 2025)")
    st.markdown(
        "- **Datasets**: NSL-KDD (41 features, 5 classes + binary) and CICIDS2017 (77 native flow features, 10% stratified sample for exhaustive KNN evaluation).\n"
        "- **Pipeline**: Train-only Information Gain feature selection -> Train-only StandardScaler & PCA (95% variance threshold).\n"
        "- **KNN Fixes**: Corrected Shannon entropy sign $H(x,k) = -\\sum p_i \\log_2 p_i \\ge 0$ and vector Weighted Euclidean distance $\\sqrt{\\sum w_j (x_j - y_j)^2}$.\n"
        "- **Transparency**: KNN vote ratios are explicitly marked as uncalibrated scores; offline replay and CSV uploads do not perform live NIC capture."
    )


def main() -> None:
    st.set_page_config(
        page_title="SentinelKNN — AI-Powered NIDS",
        page_icon="🛡️",
        layout="wide",
    )
    st.title("🛡️ SentinelKNN — AI-Powered Network Intrusion Detection")

    client = _get_client()
    try:
        health = client.health()
        st.caption(
            f"Backend Online • {health['registered_models']} registered models • "
            f"DB: {health['database_status']}"
        )
    except (requests.RequestException, RuntimeError, OSError) as exc:
        st.error(
            f"Cannot reach FastAPI backend at `{client.base_url}` ({exc}). "
            "Start it with: `.venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000`"
        )
        return

    tab_overview, tab_predict, tab_batch, tab_perf, tab_history = st.tabs(
        [
            "Overview & Attacks",
            "Traffic Prediction",
            "CSV Batch Analysis",
            "Model Performance & Comparisons",
            "History & Research",
        ]
    )

    with tab_overview:
        _render_overview_tab(client)
    with tab_predict:
        _render_prediction_tab(client)
    with tab_batch:
        _render_batch_tab(client)
    with tab_perf:
        _render_performance_tab(client)
    with tab_history:
        _render_history_and_research_tab(client)


if __name__ == "__main__":
    main()
