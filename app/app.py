"""
Enhanced Streamlit front-end for the Insurance Fraud Detection System.

Features:
  * CSV / XLSX upload (raw workbook or pre-cleaned file)
  * Supervised fraud risk + unsupervised anomaly flagging
  * KPI dashboard, risk distribution, per-claim reason codes
  * Interactive decision-threshold slider (re-derives risk live)
  * Model-transparency panel: selected model, test metrics,
    candidate comparison, feature importance & evaluation plots
"""
from pathlib import Path
import sys
import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR / "src"))

from predict import predict, get_risk_level, recommendation, THRESHOLD, CFG
from config import METRICS_JSON, COMPARISON_CSV, REPORTS_DIR

st.set_page_config(
    page_title="Insurance Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Insurance Claim Fraud & Anomaly Detection")

with st.expander("ℹ️ How this system works", expanded=False):
    st.markdown(
        """
        The system combines **two** detection layers:

        1. **Supervised model** — a calibrated classifier (Random Forest /
           XGBoost / LightGBM / HistGradientBoosting, selected by PR-AUC) trained
           on engineered claim features. It outputs a fraud *probability*.
        2. **Unsupervised anomaly detector** — an Isolation Forest that flags
           statistically unusual claims *regardless of label*, catching novel
           fraud patterns.

        Every flagged claim is explained with **model-driven reason codes**
        (feature-ablation local explanations) so officers know *why* a claim
        was escalated. Probabilities are **calibrated** and the decision
        threshold is chosen to minimise business cost (false negatives are far
        more expensive than false positives).
        """
    )

# ----------------------------------------------------------------------
# Load persisted model metadata
# ----------------------------------------------------------------------
@st.cache_data
def load_metrics():
    try:
        with open(METRICS_JSON) as f:
            return json.load(f)
    except Exception:
        return None


@st.cache_data
def load_comparison():
    try:
        return pd.read_csv(COMPARISON_CSV)
    except Exception:
        return None


metrics = load_metrics()
comparison = load_comparison()

# ----------------------------------------------------------------------
# Upload
# ----------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Insurance Claims File (CSV or XLSX)",
    type=["csv", "xlsx"],
)

if "results" not in st.session_state:
    st.session_state.results = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success(f"Loaded **{len(df)}** claims with **{df.shape[1]}** columns")

        if st.button("🚀 Run Fraud & Anomaly Detection"):
            with st.spinner("Scoring claims (supervised + unsupervised)..."):
                st.session_state.results = predict(df)
            st.success("Analysis complete ✅")
    except Exception as e:
        st.error(f"Failed to read file: {e}")

# ----------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------
if st.session_state.results is not None:
    res = st.session_state.results.copy()

    # Decision-threshold slider (re-derives risk live, no model re-run)
    thr = st.slider(
        "Decision threshold (fraud probability cut-off)",
        min_value=0.05, max_value=0.95, value=float(THRESHOLD), step=0.01,
        help="Raise to catch more fraud (more false alarms); lower to reduce "
             "investigations (risk missing fraud).",
    )
    res["Fraud Prediction"] = np.where(
        res["Fraud Probability"] >= thr, "Fraud", "Not Fraud"
    )
    res["Risk Level"] = [
        get_risk_level(p, bool(f))
        for p, f in zip(res["Fraud Probability"], res["Anomaly Flag"])
    ]
    res["Recommendation"] = [
        recommendation(r, bool(f))
        for r, f in zip(res["Risk Level"], res["Anomaly Flag"])
    ]

    fraud_count = int((res["Fraud Prediction"] == "Fraud").sum())
    anom_count = int((res["Anomaly Flag"] == 1).sum())
    avg_prob = float(res["Fraud Probability"].mean())
    high_count = int((res["Risk Level"] == "High").sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Claims", len(res))
    c2.metric("Predicted Fraud", fraud_count,
              f"{100*fraud_count/len(res):.1f}%")
    c3.metric("Anomalies Flagged", anom_count)
    c4.metric("High-Risk", high_count)

    st.divider()

    col_l, col_r = st.columns([1, 1])
    with col_l:
        st.subheader("📊 Risk Distribution")
        risk_counts = res["Risk Level"].value_counts().reindex(
            ["High", "Medium", "Low"]
        ).fillna(0)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(risk_counts.index, risk_counts.values, color=["#c0392b", "#e67e22", "#27ae60"])
        ax.set_ylabel("Number of Claims")
        st.pyplot(fig)

    with col_r:
        st.subheader("🔎 Anomaly vs Supervised Risk")
        anom_risk = (
            res.assign(_a=res["Anomaly Flag"].map({0: "Normal", 1: "Anomaly"}))
              .groupby(["Risk Level", "_a"]).size().unstack(fill_value=0)
        )
        st.dataframe(anom_risk, use_container_width=True)
        st.caption("Cross-tab of risk level and unsupervised anomaly flag.")

    st.divider()
    st.subheader("📋 Detailed Results")
    show_cols = [
        c for c in [
            "Fraud Prediction", "Fraud Probability", "Risk Level",
            "Anomaly Score", "Anomaly Flag", "Reason Codes", "Recommendation",
        ] if c in res.columns
    ]
    with st.expander("Show full table", expanded=True):
        st.dataframe(res, use_container_width=True)

    csv = res.to_csv(index=False)
    st.download_button(
        "⬇️ Download Results CSV", csv, file_name="fraud_predictions.csv",
        mime="text/csv",
    )

# ----------------------------------------------------------------------
# Model transparency
# ----------------------------------------------------------------------
st.divider()
st.header("🧠 Model Transparency & Evaluation")

if metrics is not None:
    tabs = st.tabs(["Selected Model", "Candidate Comparison", "Feature Importance", "Evaluation Plots"])

    with tabs[0]:
        st.markdown(f"**Selected algorithm:** `{metrics.get('selected_model')}`")
        st.markdown(f"**Fraud rate in data:** {100*metrics.get('fraud_rate',0):.1f}%  "
                    f"| **Features used:** {metrics.get('n_features')}")
        tm = metrics.get("test_metrics", {})
        mt = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC",
                       "Optimal Threshold", "Total Cost@Threshold"],
            "Value": [tm.get("accuracy"), tm.get("precision"), tm.get("recall"),
                      tm.get("f1"), tm.get("roc_auc"), tm.get("pr_auc"),
                      tm.get("optimal_threshold"), tm.get("total_cost_at_threshold")],
        })
        st.dataframe(mt, use_container_width=True)
        st.caption("Metrics are on a held-out test set. The decision threshold is "
                   "optimised to minimise the cost of missed fraud vs false alarms.")

    with tabs[1]:
        if comparison is not None:
            cmp = comparison.copy()
            for c in ["cv_pr_auc", "cv_roc_auc", "cv_f1"]:
                if c in cmp:
                    cmp[c] = cmp[c].round(4)
            st.dataframe(cmp, use_container_width=True)
            st.caption("Cross-validated performance of every candidate model "
                       "(selection by PR-AUC).")
        else:
            st.info("Comparison table not found.")

    with tabs[2]:
        fi = REPORTS_DIR / "feature_importance.png"
        if fi.exists():
            st.image(str(fi), caption="Global permutation importance (drop in ROC-AUC)")
        else:
            st.info("Feature importance plot not generated yet.")

    with tabs[3]:
        for name in ["roc_curve.png", "pr_curve.png", "confusion_matrix.png", "shap_summary.png"]:
            p = REPORTS_DIR / name
            if p.exists():
                st.image(str(p), caption=name.replace("_", " ").replace(".png", "").title())
else:
    st.info("Run `src/train.py` to generate model metrics and evaluation plots.")
