"""
Unsupervised anomaly detection.

Fraud is rare and adversarial, so a purely supervised model can be evaded by
novel patterns it has never seen. We therefore add an *unsupervised*
Isolation-Forest detector that flags statistically unusual claims regardless
of the label. Its score is combined with the supervised probability so the
system is robust to emerging fraud typologies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.ensemble import IsolationForest

from features import _to_str

from config import SEED, ANOMALY_CONTAMINATION, MODEL_REGISTRY


def build_anomaly_pipeline(X_train: pd.DataFrame, categorical, numerical):
    """Build & fit an Isolation Forest on the (encoded) training features."""
    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), numerical),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("to_str", FunctionTransformer(_to_str)),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical),
        ]
    )
    iso = IsolationForest(
        n_estimators=300,
        contamination=ANOMALY_CONTAMINATION,
        random_state=SEED,
        n_jobs=-1,
    )
    pipe = Pipeline([("pre", pre), ("iso", iso)])
    pipe.fit(X_train)
    return pipe


def anomaly_scores(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with:
      * anomaly_score : higher == more anomalous (min-max normalised 0..1)
      * anomaly_flag  : 1 if flagged as anomalous
    """
    raw = -pipe.named_steps["iso"].score_samples(
        pipe.named_steps["pre"].transform(X)
    )  # higher = more anomalous
    lo, hi = raw.min(), raw.max()
    norm = (raw - lo) / (hi - lo + 1e-12)

    # Flag the most extreme observations (top `contamination` fraction).
    flag_thr = np.quantile(norm, 1.0 - ANOMALY_CONTAMINATION)
    flags = (norm >= flag_thr).astype(int)

    return pd.DataFrame({
        "anomaly_score": norm.round(4),
        "anomaly_flag": flags,
    })
