"""
Central configuration for the enhanced Insurance Fraud Detection System.

All paths, seeds, thresholds and the model registry live here so that
training, inference and the web app stay perfectly in sync.
"""
from pathlib import Path

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW = BASE_DIR / "data" / "raw" / "Worksheet in Case Study question 2.xlsx"
DATA_PROCESSED = BASE_DIR / "data" / "processed" / "claims_cleaned.csv"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# Artifacts produced by `train.py`
MODEL_BUNDLE = MODELS_DIR / "fraud_detection_bundle.pkl"   # full inference bundle
METRICS_JSON = MODELS_DIR / "metrics.json"                 # scalar metrics (JSON)
COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"       # cv comparison table

# ----------------------------------------------------------------------
# Experiment settings
# ----------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.20          # held-out test set for final evaluation
CV_FOLDS = 5              # stratified CV used inside hyper-parameter search
N_TRIALS = 8             # RandomizedSearch iterations per candidate model

# ----------------------------------------------------------------------
# Business thresholds (calibrated on the training set, stored in bundle)
# ----------------------------------------------------------------------
# Supervised fraud probability cut-offs used to assign a risk level.
HIGH_RISK_THRESHOLD = 0.60
MEDIUM_RISK_THRESHOLD = 0.30

# Cost matrix used to pick the *optimal* decision threshold.
# Missing a fraud (false negative) is far more expensive than a false alarm.
COST_FN = 10.0   # cost of letting a fraudulent claim through
COST_FP = 1.0    # cost of investigating a legitimate claim

# Unsupervised anomaly detection
ANOMALY_CONTAMINATION = 0.05   # expected fraction of anomalous claims

# ----------------------------------------------------------------------
# Candidate model registry
# ----------------------------------------------------------------------
# Each entry maps a display name to a factory that returns a *fresh*
# estimator and a parameter distribution for RandomizedSearchCV.
# `needs_passthrough` marks models that already handle heterogeneous /
# missing data natively (HistGradientBoosting) so we can skip OHE if desired.
def _build_registry():
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    try:
        from xgboost import XGBClassifier
    except Exception:
        XGBClassifier = None
    try:
        from lightgbm import LGBMClassifier
    except Exception:
        LGBMClassifier = None

    registry = {
        "Logistic Regression": {
            "estimator": lambda: LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=SEED
            ),
            "params": {
                "clf__C": [0.01, 0.1, 1.0, 10.0, 50.0, 100.0],
                "clf__solver": ["liblinear", "lbfgs"],
            },
        },
        "Random Forest": {
            "estimator": lambda: RandomForestClassifier(
                class_weight="balanced", random_state=SEED, n_jobs=1
            ),
            "params": {
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [None, 10, 20, 30],
                "clf__min_samples_leaf": [1, 2, 5],
                "clf__max_features": ["sqrt", "log2", 0.5],
            },
        },
        "HistGradientBoosting": {
            "estimator": lambda: HistGradientBoostingClassifier(
                random_state=SEED
            ),
            "params": {
                "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "clf__max_depth": [None, 5, 10, 20],
                "clf__l2_regularization": [0.0, 1.0, 5.0],
                "clf__max_iter": [200, 400],
            },
        },
    }

    if XGBClassifier is not None:
        registry["XGBoost"] = {
            "estimator": lambda: XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                random_state=SEED,
                n_jobs=1,
                use_label_encoder=False,
            ),
            "params": {
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [3, 5, 7, 9],
                "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0],
                "clf__reg_lambda": [1.0, 5.0, 10.0],
            },
        }

    if LGBMClassifier is not None:
        registry["LightGBM"] = {
            "estimator": lambda: LGBMClassifier(
                objective="binary",
                class_weight="balanced",
                random_state=SEED,
                n_jobs=1,
                verbose=-1,
            ),
            "params": {
                "clf__n_estimators": [200, 400, 600],
                "clf__num_leaves": [15, 31, 63, 127],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0],
                "clf__reg_lambda": [1.0, 5.0, 10.0],
            },
        }

    return registry


MODEL_REGISTRY = _build_registry()

# Human readable descriptions used in reason codes / the web app.
FEATURE_DESCRIPTIONS = {
    "months_as_customer": "Customer tenure (months)",
    "age": "Policy holder age",
    "policy_state": "Policy state",
    "policy_csl": "Policy liability limits",
    "policy_deductable": "Policy deductible",
    "policy_annual_premium": "Annual premium",
    "umbrella_limit": "Umbrella liability limit",
    "insured_sex": "Insured sex",
    "insured_education_level": "Education level",
    "insured_occupation": "Occupation",
    "insured_hobbies": "Hobbies",
    "insured_relationship": "Relationship to policy holder",
    "capital-gains": "Capital gains",
    "capital-loss": "Capital losses",
    "incident_type": "Incident type",
    "collision_type": "Collision type",
    "incident_severity": "Incident severity",
    "authorities_contacted": "Authorities contacted",
    "incident_state": "Incident state",
    "incident_city": "Incident city",
    "incident_hour_of_the_day": "Hour of incident",
    "number_of_vehicles_involved": "Vehicles involved",
    "property_damage": "Property damage",
    "bodily_injuries": "Bodily injuries",
    "witnesses": "Witnesses",
    "police_report_available": "Police report available",
    "total_claim_amount": "Total claim amount",
    "injury_claim": "Injury claim amount",
    "property_claim": "Property claim amount",
    "vehicle_claim": "Vehicle claim amount",
    "auto_make": "Auto make",
    "auto_model": "Auto model",
    "auto_year": "Auto year",
}
