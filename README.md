# Insurance Fraud & Anomaly Detection System

An enhanced, production-minded machine-learning pipeline for detecting
fraudulent insurance claims. This is an upgrade of a basic train/predict
script into a robust, explainable, and deployable system.

---

## What changed vs. the original pipeline

| Area | Original | Enhanced |
|------|----------|----------|
| **Feature engineering** | a few date features | 14+ engineered signals (policy limits split, premium/deductible ratio, claim-component structure, claim-per-vehicle, capital position, high-value flag, policy-tenure buckets, cyclical hour encoding) |
| **Preprocessing** | raw OneHot + passthrough, no scaling | typed `ColumnTransformer`: median-imputed **scaled** numerics, constant-imputed **string-cast** categoricals (robust to mixed types) |
| **Class imbalance** | `class_weight` only | `SMOTE` resampling **inside** the pipeline (train-only, no leakage) |
| **Models** | LogReg / DecisionTree / RF (default params) | 5 candidates: **LogReg, RandomForest, HistGradientBoosting, XGBoost, LightGBM** |
| **Tuning** | none | `RandomizedSearchCV` hyper-parameter search per model |
| **Model selection** | single `train_test_split`, pick by F1 | **stratified CV**, select by **PR-AUC** (right metric for imbalanced fraud) |
| **Calibration** | none | **Isotonic calibration** → trustworthy risk probabilities |
| **Decision threshold** | fixed 0.5 | **cost-optimised** threshold (false negatives cost 10× false positives) |
| **Anomaly detection** | *claimed in UI, never implemented* | real **Isolation Forest** unsupervised layer stacked on top |
| **Explainability** | hard-coded rules | **model-driven reason codes** (feature-ablation local explanations) + **permutation importance** + **SHAP** summary |
| **Evaluation** | printed F1 only | ROC / PR curves, confusion matrix, feature-importance & SHAP plots, metrics JSON, model-comparison CSV |
| **Inference API** | buggy `predict.py` | cleaned, schema-aligned `predict(df)` with anomaly + reasons |
| **Web app** | upload + table | KPI dashboard, risk distribution, interactive **threshold slider**, anomaly cross-tab, model-transparency panel |

---

## Architecture

```
data/raw/*.xlsx
      │  load_raw
      ▼
features.clean_data()      # dates, missing values, drop IDs
      │
      ▼
features.build_features()  # 14+ engineered fraud signals
      │
      ├───────────────┐
      ▼               ▼
train.py          predict.py (inference)
  │                  │  align to training schema
  ├─ CV + HPO        ├─ supervised calibrated probability
  │  (5 models)      ├─ cost-optimal Fraud / Not-Fraud
  ├─ SMOTE           ├─ unsupervised anomaly score/flag
  ├─ calibration     └─ model-driven reason codes (SHAP/ablation)
  ├─ threshold opt
  └─ Isolation Forest
      │
      ▼
models/fraud_detection_bundle.pkl   # model + anomaly + thresholds + refs
models/metrics.json                 # test metrics & comparison
reports/*.png                       # ROC, PR, confusion, importance, SHAP
      │
      ▼
app/app.py  (Streamlit dashboard)
```

---

## Project structure

```
insurance-fraud-detection-system/
├── app/
│   └── app.py              # Streamlit dashboard
├── data/
│   ├── raw/                # original workbook
│   └── processed/          # cleaned + engineered CSV
├── models/
│   ├── fraud_detection_bundle.pkl  # full inference bundle (joblib)
│   ├── metrics.json                # test metrics + comparison
│   └── model_comparison.csv        # CV comparison of candidates
├── reports/                # ROC / PR / confusion / importance / SHAP plots
├── src/
│   ├── config.py           # paths, seeds, thresholds, model registry
│   ├── features.py         # loading, cleaning, feature engineering
│   ├── anomaly.py          # Isolation Forest unsupervised detector
│   ├── explain.py          # permutation importance, SHAP, local drivers
│   ├── train.py            # enhanced training pipeline
│   └── predict.py          # inference API
└── requirements.txt
```

---

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train (cleans data, tunes, calibrates, writes bundle + artefacts)
python src/train.py

# 3. Launch the dashboard
streamlit run app/app.py
```

Inference from code / a notebook:

```python
from src.predict import predict
import pandas as pd

df = pd.read_csv("data/processed/claims_cleaned.csv")   # or a raw .xlsx
results = predict(df)          # returns original rows + analysis columns
results.to_csv("predictions.csv", index=False)
```

`predict(df)` accepts **either** the raw workbook (with `policy_bind_date`)
**or** an already-cleaned frame, and automatically aligns the schema.

---

## Model performance (held-out test set, 1,000 claims, 24.7% fraud)

Selected model: **Random Forest** (best PR-AUC across 5 candidates).

| Metric | Value |
|--------|-------|
| Accuracy | 0.850 |
| Precision | 0.646 |
| Recall | 0.857 |
| F1 | 0.737 |
| ROC-AUC | 0.826 |
| PR-AUC | 0.603 |
| Optimal threshold | 0.25 (cost-optimised) |

> The threshold is intentionally low: with false negatives ~10× more
> expensive than false positives, the system prioritises **catching fraud**
> (high recall) while keeping investigations manageable.

Candidate comparison (cross-validated):

| Model | PR-AUC | ROC-AUC | F1 |
|-------|--------|---------|-----|
| Random Forest | **0.690** | 0.864 | 0.718 |
| LightGBM | 0.662 | 0.857 | 0.707 |
| HistGradientBoosting | 0.657 | 0.857 | 0.690 |
| Logistic Regression | 0.649 | 0.856 | 0.651 |
| XGBoost | 0.639 | 0.858 | 0.665 |

---

## Key design decisions

* **PR-AUC for selection** — fraud is rare, so precision/recall matters more
  than overall accuracy or ROC-AUC alone.
* **SMOTE inside the pipeline** — resampling is part of `fit` only, so the
  cross-validation and test scores are honest (no leakage).
* **Calibrated probabilities** — risk scores are comparable across claims and
  safe to threshold on.
* **Two-layer detection** — supervised model + unsupervised Isolation Forest
  catches *novel* fraud patterns the supervised model has never seen.
* **Model-driven reasons** — every flagged claim explains *why* (which
  features push its probability up), so officers can act, not just react.
* **Config-driven** — all thresholds, costs and model choices live in
  `src/config.py` for easy tuning.

---

## Possible next steps

* Add a hold-out / time-based split to test robustness to drift.
* Try target encoding for high-cardinality categoricals (auto model/city).
* Deploy `predict.py` behind a FastAPI service.
* Track experiments with MLflow.
* Add automated tests for the schema-alignment / inference path.
