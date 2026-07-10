"""
Explainability toolkit.

Provides three complementary views of the model:

  1. Global permutation importance  -> which features matter overall.
  2. SHAP summary (tree models)     -> direction & magnitude of effect.
  3. Per-claim "drivers"            -> model-agnostic local explanations
     implemented as a feature-ablation analysis. For every claim we ask
     "how much does the fraud probability drop if this feature is set to
     its typical value?" The features that, when typical, would most reduce
     the probability are the ones currently pushing the claim toward fraud.

The local driver analysis is the basis for the human-readable *reason codes*
shown to the insurance officer, so they are truly data/model driven rather
than hard-coded rules.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from config import REPORTS_DIR, FEATURE_DESCRIPTIONS


# ----------------------------------------------------------------------
# Reference values (typical observation) used for local ablation
# ----------------------------------------------------------------------
def compute_reference(X: pd.DataFrame, categorical, numerical) -> dict:
    ref = {}
    for c in numerical:
        ref[c] = float(X[c].median())
    for c in categorical:
        ref[c] = X[c].mode().iloc[0] if not X[c].mode().empty else "Unknown"
    return ref


# ----------------------------------------------------------------------
# 1. Global permutation importance
# ----------------------------------------------------------------------
def permutation_importance_table(model, X, y, feature_names, n_repeats=10):
    try:
        from sklearn.metrics import roc_auc_score
        scoring = "roc_auc"
    except Exception:
        scoring = None
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=42,
        scoring=scoring, n_jobs=-1,
    )
    table = pd.DataFrame({
        "feature": feature_names,
        "importance": result.importances_mean,
        "std": result.importances_std,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return table


def plot_permutation_importance(table, top_n=20, path=None):
    path = path or (REPORTS_DIR / "feature_importance.png")
    top = table.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.32)))
    ax.barh(top["feature"], top["importance"],
            xerr=top["std"], color="#d62728", alpha=0.85)
    ax.set_xlabel("Permutation importance (drop in ROC-AUC)")
    ax.set_title("Global feature importance")
    plt.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
# 2. SHAP summary (tree models only)
# ----------------------------------------------------------------------
def shap_summary(base_clf, X_encoded, feature_names_encoded, path=None):
    """Compute & save a SHAP beeswarm on the encoded feature matrix."""
    path = path or (REPORTS_DIR / "shap_summary.png")
    try:
        import shap
        explainer = shap.TreeExplainer(base_clf)
        sv = explainer.shap_values(X_encoded)
        # Binary classifier shap_values layout:
        #   list  -> [class0 (n,f), class1 (n,f)]  -> take class 1
        #   ndarray -> (n, f, n_classes)           -> take last axis = class 1
        if isinstance(sv, list):
            sv = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, 1]
        fig = plt.figure()
        shap.summary_plot(sv, X_encoded, feature_names=feature_names_encoded,
                          show=False, max_display=20)
        plt.tight_layout()
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path
    except Exception as e:  # pragma: no cover - shap is best effort
        print(f"[warn] SHAP summary skipped: {e}")
        return None


# ----------------------------------------------------------------------
# 3. Per-claim drivers (model-agnostic local explanation)
# ----------------------------------------------------------------------
def local_drivers(model, X: pd.DataFrame, reference: dict,
                  feature_names, top_k: int = 3):
    """
    Return, for each row, the `top_k` features whose *typical* value would
    most reduce the predicted fraud probability (i.e. the features currently
    pushing the claim toward fraud).

    Returns a list (one entry per row) of lists of dicts:
        {"feature", "description", "delta"}   (delta in probability points)
    """
    base = model.predict_proba(X)[:, 1]

    records = []
    for col in feature_names:
        ref_val = reference.get(col, np.nan)
        X_pert = X.copy()
        X_pert[col] = ref_val
        pert = model.predict_proba(X_pert)[:, 1]
        delta = base - pert  # >0 => feature pushes toward fraud
        records.append(delta)

    deltas = pd.DataFrame(records).T  # rows x features
    deltas.columns = feature_names

    out = []
    for i in range(len(X)):
        row = deltas.iloc[i]
        ordered = row.sort_values(ascending=False)
        picks = ordered.head(top_k)
        reasons = []
        for feat, d in picks.items():
            if d <= 0:  # nothing pushes toward fraud for this claim
                continue
            reasons.append({
                "feature": feat,
                "description": FEATURE_DESCRIPTIONS.get(feat, feat),
                "delta": round(float(d) * 100, 1),
                "value": X.iloc[i][feat],
            })
        if not reasons:  # fall back to the least-reducing feature
            feat = ordered.index[0]
            reasons.append({
                "feature": feat,
                "description": FEATURE_DESCRIPTIONS.get(feat, feat),
                "delta": round(float(ordered.iloc[0]) * 100, 1),
                "value": X.iloc[i][feat],
            })
        out.append(reasons)
    return out
