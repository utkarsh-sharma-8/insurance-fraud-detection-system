"""
Inference module.

Loads the trained bundle produced by `train.py` and scores new claims:

  * supervised fraud probability  -> calibrated risk score
  * cost-optimal decision threshold -> Fraud / Not-Fraud prediction
  * unsupervised anomaly score     -> flags novel / unusual claims
  * model-driven reason codes      -> why this claim was flagged
    (feature-ablation local explanations)

The function `predict(df, threshold=None)` accepts either the *raw* workbook
columns (with `policy_bind_date`) or an already-cleaned frame, and returns the
original rows enriched with the analysis columns.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from config import MODEL_BUNDLE
from features import clean_data, build_features, align_to_schema
from anomaly import anomaly_scores
from explain import local_drivers


# ----------------------------------------------------------------------
# Load bundle once at import time
# ----------------------------------------------------------------------
_BUNDLE = joblib.load(MODEL_BUNDLE)
MODEL = _BUNDLE["model"]
ANOMALY_MODEL = _BUNDLE.get("anomaly_model")
FEATURE_NAMES = _BUNDLE["feature_names"]
CATEGORICAL = _BUNDLE["categorical"]
NUMERICAL = _BUNDLE["numerical"]
REFERENCE = _BUNDLE["reference"]
PARAMS = _BUNDLE["params"]
THRESHOLD = float(_BUNDLE["threshold"])
CFG = _BUNDLE["config"]
HIGH_T = float(CFG["high_risk_threshold"])
MED_T = float(CFG["medium_risk_threshold"])


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def _prepare_input(df: pd.DataFrame):
    """Clean/engineer and align an inference frame to the training schema."""
    df = df.copy()
    if "policy_bind_date" in df.columns:
        df = clean_data(df)
    df = build_features(df, PARAMS)

    X = align_to_schema(df, FEATURE_NAMES, REFERENCE)

    # Coerce types so the model's transformers behave.
    for c in NUMERICAL:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in CATEGORICAL:
        if c in X.columns:
            X[c] = X[c].astype(str)
    return X, df


def get_risk_level(probability, anomaly_flag):
    if probability >= HIGH_T or (anomaly_flag and probability >= MED_T):
        return "High"
    if probability >= MED_T or anomaly_flag:
        return "Medium"
    return "Low"


def recommendation(risk, anomaly_flag):
    if risk == "High":
        return "Manual Investigation Required"
    if risk == "Medium":
        base = "Supervisor Review Recommended"
        return base + " (anomaly)" if anomaly_flag else base
    return "Eligible for Standard Claim Processing"


def generate_reason_codes(drivers, prob, anomaly_flag):
    parts = []
    for d in drivers:
        parts.append(
            f"{d['description']} = {d['value']} (raises risk by {d['delta']} pts)"
        )
    if not parts:
        parts.append("No strong individual fraud driver detected")
    if anomaly_flag:
        parts.append("Statistical anomaly: unusual claim pattern")
    return "; ".join(parts)


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def predict(df: pd.DataFrame, threshold: float | None = None):
    """
    Score a DataFrame of claims.

    Returns the input rows (reset index) enriched with:
      Fraud Prediction, Fraud Probability, Risk Level, Anomaly Score,
      Anomaly Flag, Reason Codes, Recommendation.
    """
    thr = float(threshold) if threshold is not None else THRESHOLD

    X, src = _prepare_input(df)

    proba = MODEL.predict_proba(X)[:, 1]
    pred = (proba >= thr).astype(int)

    if ANOMALY_MODEL is not None:
        anom = anomaly_scores(ANOMALY_MODEL, X)
        anom_score = anom["anomaly_score"].values
        anom_flag = anom["anomaly_flag"].values
    else:
        anom_score = np.zeros(len(X))
        anom_flag = np.zeros(len(X), dtype=int)

    # Only explain claims that were flagged or marked anomalous (saves time
    # and focuses the officer's attention where it matters).
    suspicious = (pred == 1) | (anom_flag == 1)
    drivers = [[] for _ in range(len(X))]
    if suspicious.any():
        sub_X = X.loc[suspicious]
        sub_drv = local_drivers(MODEL, sub_X, REFERENCE, FEATURE_NAMES, top_k=3)
        for orig_i, drv in zip(sub_X.index, sub_drv):
            drivers[orig_i] = drv

    results = src.reset_index(drop=True)
    results["Fraud Probability"] = np.round(proba, 3)
    results["Fraud Prediction"] = ["Fraud" if p else "Not Fraud" for p in pred]
    results["Risk Level"] = [
        get_risk_level(p, bool(f)) for p, f in zip(proba, anom_flag)
    ]
    results["Anomaly Score"] = np.round(anom_score, 3)
    results["Anomaly Flag"] = anom_flag
    results["Reason Codes"] = [
        generate_reason_codes(d, p, bool(f))
        for d, p, f in zip(drivers, proba, anom_flag)
    ]
    results["Recommendation"] = [
        recommendation(r, bool(f))
        for r, f in zip(results["Risk Level"], anom_flag)
    ]
    return results


def predict_from_csv(path, threshold=None):
    """Convenience wrapper for CSV files."""
    return predict(pd.read_csv(path), threshold=threshold)


if __name__ == "__main__":
    from config import DATA_PROCESSED
    sample = predict_from_csv(str(DATA_PROCESSED))
    print(sample[["Fraud Prediction", "Fraud Probability", "Risk Level",
                  "Anomaly Flag", "Recommendation"]].head(10))
    print("\nFlagged as fraud:", (sample["Fraud Prediction"] == "Fraud").sum())
