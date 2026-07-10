"""
Enhanced training pipeline.

Improvements over the original `train.py`:

  * Richer feature engineering (see features.py).
  * Proper train/test split with stratification + cross-validation.
  * Class-imbalance handling via SMOTE (inside the pipeline).
  * Five candidate algorithms (LogReg, RandomForest, HistGBM, XGBoost,
    LightGBM) with RandomizedSearchCV hyper-parameter tuning.
  * Model selection by PR-AUC (appropriate for imbalanced fraud data).
  * Probability calibration (Isotonic) so risk scores are trustworthy.
  * Cost-based decision-threshold optimisation (FP vs FN business cost).
  * Unsupervised Isolation-Forest anomaly detection stacked on top.
  * Saved evaluation artefacts: confusion matrix, ROC, PR curve,
    feature-importance, SHAP summary, metrics JSON and comparison CSV.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_validate, StratifiedKFold

from features import _to_str
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, roc_curve,
    precision_recall_curve, ConfusionMatrixDisplay,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import joblib

from config import (
    SEED, TEST_SIZE, CV_FOLDS, N_TRIALS, MODEL_REGISTRY,
    HIGH_RISK_THRESHOLD, MEDIUM_RISK_THRESHOLD, COST_FN, COST_FP,
    MODEL_BUNDLE, METRICS_JSON, COMPARISON_CSV, REPORTS_DIR,
)
from features import prepare_for_training, get_feature_types
from anomaly import build_anomaly_pipeline, anomaly_scores
from explain import (
    permutation_importance_table, plot_permutation_importance,
    shap_summary, local_drivers, compute_reference,
)


# ----------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------
def build_preprocessor(categorical, numerical):
    return ColumnTransformer(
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


def make_model_pipeline(preprocessor, estimator):
    """preprocess -> SMOTE -> classify. SMOTE only runs during fit."""
    return ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote", SMOTE(sampling_strategy="auto", random_state=SEED, k_neighbors=5)),
        ("clf", estimator),
    ])


# ----------------------------------------------------------------------
# Cost-based threshold optimisation
# ----------------------------------------------------------------------
def optimal_threshold(y_true, proba, cost_fn=COST_FN, cost_fp=COST_FP):
    """Pick the threshold minimising total FP/FN cost."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_t, best_cost = 0.5, np.inf
    for t in thresholds:
        pred = (proba >= t).astype(int)
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        cost = fp * cost_fp + fn * cost_fn
        if cost < best_cost:
            best_cost, best_t = cost, t
    return float(best_t), float(best_cost)


# ----------------------------------------------------------------------
# Evaluation plots
# ----------------------------------------------------------------------
def plot_roc(y_true, proba, path):
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2, label=f"ROC (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_pr(y_true, proba, path):
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec, prec, color="#d62728", lw=2, label=f"PR (AP={ap:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_confusion(y_true, pred, path):
    cm = confusion_matrix(y_true, pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Not Fraud", "Fraud"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp.plot(cmap="Reds", ax=ax, values_format="d")
    ax.set_title("Confusion matrix (optimal threshold)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    print("=" * 70)
    print("ENHANCED FRAUD DETECTION — TRAINING")
    print("=" * 70)

    X, y, params = prepare_for_training()
    categorical, numerical = get_feature_types(X, target="fraud_reported")
    print(f"Samples: {len(X)} | Fraud rate: {y.mean():.1%} | "
          f"Features: {X.shape[1]} ({len(numerical)} num / {len(categorical)} cat)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y,
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    preprocessor = build_preprocessor(categorical, numerical)
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    # ---- Candidate evaluation + hyper-parameter tuning --------------
    comparison = []
    candidates = {}
    print("\n" + "-" * 70)
    print("Tuning candidate models (RandomizedSearchCV)")
    print("-" * 70)
    for name, entry in MODEL_REGISTRY.items():
        pipe = make_model_pipeline(preprocessor, entry["estimator"]())
        search = RandomizedSearchCV(
            pipe, entry["params"], n_iter=N_TRIALS, cv=skf,
            scoring="average_precision", refit=True,
            n_jobs=-1, random_state=SEED, verbose=0,
        )
        search.fit(X_train, y_train)

        # Honest CV estimate of several metrics on the refit model.
        cv = cross_validate(
            search.best_estimator_, X_train, y_train, cv=skf,
            scoring=["roc_auc", "average_precision", "f1"], n_jobs=-1,
        )
        ap = cv["test_average_precision"].mean()
        roc = cv["test_roc_auc"].mean()
        f1 = cv["test_f1"].mean()
        comparison.append({
            "model": name, "cv_pr_auc": ap, "cv_roc_auc": roc, "cv_f1": f1,
            "best_params": search.best_params_,
        })
        candidates[name] = search.best_estimator_
        print(f"  {name:22s} PR-AUC={ap:.4f}  ROC-AUC={roc:.4f}  F1={f1:.4f}")

    comp_df = pd.DataFrame(comparison).sort_values("cv_pr_auc", ascending=False)
    comp_df.to_csv(COMPARISON_CSV, index=False)
    best_name = comp_df.iloc[0]["model"]
    best_est = candidates[best_name]
    print(f"\nSelected model: {best_name}")

    # ---- Probability calibration -----------------------------------
    print("Calibrating probabilities (Isotonic)...")
    try:
        from sklearn.calibration import CalibratedClassifierCV
        calibrated = CalibratedClassifierCV(
            best_est, method="isotonic", cv=5, n_jobs=-1
        )
        calibrated.fit(X_train, y_train)
    except Exception as e:
        print(f"[warn] calibration failed, using uncalibrated model: {e}")
        calibrated = best_est

    # ---- Decision threshold optimisation --------------------------
    proba_test = calibrated.predict_proba(X_test)[:, 1]
    best_t, best_cost = optimal_threshold(
        y_test.values, proba_test, COST_FN, COST_FP
    )
    pred_test = (proba_test >= best_t).astype(int)

    test_metrics = {
        "accuracy": accuracy_score(y_test, pred_test),
        "precision": precision_score(y_test, pred_test),
        "recall": recall_score(y_test, pred_test),
        "f1": f1_score(y_test, pred_test),
        "roc_auc": roc_auc_score(y_test, proba_test),
        "pr_auc": average_precision_score(y_test, proba_test),
        "optimal_threshold": best_t,
        "total_cost_at_threshold": best_cost,
    }
    print("\nTest-set performance @ optimal threshold %.3f:" % best_t)
    for k, v in test_metrics.items():
        print(f"  {k:28s}: {v:.4f}" if isinstance(v, float) else f"  {k:28s}: {v}")

    # ---- Anomaly detection ----------------------------------------
    print("\nTraining Isolation-Forest anomaly detector...")
    anomaly_pipe = build_anomaly_pipeline(X_train, categorical, numerical)
    anom_test = anomaly_scores(anomaly_pipe, X_test)

    # ---- Explainability artefacts ---------------------------------
    print("Computing explainability artefacts...")
    ref = compute_reference(X_train, categorical, numerical)
    imp = permutation_importance_table(calibrated, X_test, y_test, list(X.columns))
    plot_permutation_importance(imp, path=REPORTS_DIR / "feature_importance.png")

    base_clf = best_est.named_steps["clf"]
    pre = best_est.named_steps["preprocessor"]
    X_enc = pre.transform(X_test)
    try:
        feat_enc = pre.get_feature_names_out()
    except Exception:
        feat_enc = [f"f{i}" for i in range(X_enc.shape[1])]
    shap_summary(base_clf, X_enc, feat_enc, path=REPORTS_DIR / "shap_summary.png")

    # ---- Plots -----------------------------------------------------
    plot_roc(y_test, proba_test, REPORTS_DIR / "roc_curve.png")
    plot_pr(y_test, proba_test, REPORTS_DIR / "pr_curve.png")
    plot_confusion(y_test, pred_test, REPORTS_DIR / "confusion_matrix.png")

    # ---- Persist bundle & metrics ---------------------------------
    bundle = {
        "model": calibrated,
        "base_model": best_est,
        "anomaly_model": anomaly_pipe,
        "preprocessor": pre,
        "feature_names": list(X.columns),
        "categorical": categorical,
        "numerical": numerical,
        "reference": ref,
        "params": params,
        "selected_model_name": best_name,
        "threshold": best_t,
        "config": {
            "high_risk_threshold": HIGH_RISK_THRESHOLD,
            "medium_risk_threshold": MEDIUM_RISK_THRESHOLD,
            "cost_fn": COST_FN,
            "cost_fp": COST_FP,
            "anomaly_contamination": 0.05,
        },
        "metrics": test_metrics,
        "comparison": comparison,
    }
    joblib.dump(bundle, MODEL_BUNDLE)

    metrics_out = {
        "selected_model": best_name,
        "n_samples": int(len(X)),
        "fraud_rate": float(y.mean()),
        "n_features": int(X.shape[1]),
        "high_value_threshold": params.get("high_value_threshold"),
        "test_metrics": test_metrics,
        "comparison": comparison,
        "config": bundle["config"],
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics_out, f, indent=2)

    print("\n" + "=" * 70)
    print("Artifacts written:")
    print(f"  bundle      -> {MODEL_BUNDLE}")
    print(f"  metrics     -> {METRICS_JSON}")
    print(f"  comparison  -> {COMPARISON_CSV}")
    print(f"  plots       -> {REPORTS_DIR}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
