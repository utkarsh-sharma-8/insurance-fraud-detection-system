"""
Feature engineering & data preparation.

This module replaces the original `preprocessing.py`. It:
  * loads the raw Excel workbook,
  * cleans it (dates, missing values, identifier removal),
  * engineers a richer, fraud-informative feature set,
  * exposes helpers to separate categorical / numerical columns and to
    align an arbitrary inference DataFrame to the exact training schema.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

from config import DATA_RAW, DATA_PROCESSED

# Identifier / leakage columns that must never be used as features.
ID_COLUMNS = ["policy_number", "insured_zip", "incident_location"]

# Columns carrying the raw target / labels.
TARGET_COLUMN = "fraud_reported"


def _to_str(X):
    """Cast every cell to str so OneHotEncoder sees uniform types.

    Defined at module level (importable) so it can be pickled inside a
    scikit-learn ``FunctionTransformer`` in the saved bundle.
    """
    return X.astype(str)


# ----------------------------------------------------------------------
# Loading & cleaning
# ----------------------------------------------------------------------
def load_raw(path=DATA_RAW):
    """Load the raw insurance claims workbook."""
    return pd.read_excel(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw DataFrame: fix missing values, parse dates, drop IDs."""
    df = df.copy()

    # '?' is used as a missing-value sentinel in this dataset.
    df.replace("?", np.nan, inplace=True)

    # Parse dates when present.
    for col in ("policy_bind_date", "incident_date"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    # ---- Date-derived features --------------------------------------
    if {"policy_bind_date", "incident_date"}.issubset(df.columns):
        df["days_policy_to_incident"] = (
            df["incident_date"] - df["policy_bind_date"]
        ).dt.days
        df["date_inconsistency"] = (
            df["incident_date"] < df["policy_bind_date"]
        ).astype(int)
        df.drop(columns=["policy_bind_date", "incident_date"], inplace=True)

    # ---- Categorical missing values -> explicit "Unknown" -----------
    cat_like = df.select_dtypes(include=["object"]).columns
    for col in cat_like:
        df[col] = df[col].fillna("Unknown")

    # Drop identifiers / leakage columns.
    df.drop(columns=[c for c in ID_COLUMNS if c in df.columns], inplace=True, errors="ignore")
    return df


# ----------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------
def _parse_csl(value):
    """Parse '250/500' style Combined Single Limit into (per_person, per_occ)."""
    if pd.isna(value):
        return np.nan, np.nan
    nums = re.findall(r"\d+", str(value))
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    if len(nums) == 1:
        return float(nums[0]), float(nums[0])
    return np.nan, np.nan


def build_features(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    Add fraud-informative engineered features.

    `params` carries thresholds/precision values computed on the *training*
    data (e.g. the high-value claim cut-off) so inference stays consistent
    with training. When None they are estimated from the data at hand.
    """
    df = df.copy()
    params = params or {}

    # --- 1. Policy liability limits (split combined single limit) ----
    if "policy_csl" in df.columns:
        parsed = df["policy_csl"].apply(_parse_csl)
        df["csl_per_person"] = parsed.apply(lambda t: t[0])
        df["csl_per_occurrence"] = parsed.apply(lambda t: t[1])

    # --- 2. Premium / deductible relationship -----------------------
    if {"policy_annual_premium", "policy_deductable"}.issubset(df.columns):
        df["premium_to_deductible"] = df["policy_annual_premium"] / df[
            "policy_deductable"
        ].replace(0, np.nan)

    # --- 3. Claim component structure -------------------------------
    claim_cols = ["injury_claim", "property_claim", "vehicle_claim", "total_claim_amount"]
    if set(claim_cols).issubset(df.columns):
        total = df["total_claim_amount"].replace(0, np.nan)
        df["injury_ratio"] = df["injury_claim"] / total
        df["property_ratio"] = df["property_claim"] / total
        df["vehicle_ratio"] = df["vehicle_claim"] / total

    # --- 4. Claim amount per vehicle ---------------------------------
    if {"total_claim_amount", "number_of_vehicles_involved"}.issubset(df.columns):
        df["claim_per_vehicle"] = df["total_claim_amount"] / df[
            "number_of_vehicles_involved"
        ].replace(0, np.nan)

    # --- 5. Capital gains / losses -----------------------------------
    if {"capital-gains", "capital-loss"}.issubset(df.columns):
        df["capital_net"] = df["capital-gains"] - df["capital-loss"]
        df["has_capital_gain"] = (df["capital-gains"] > 0).astype(int)

    # --- 6. High value claim flag ------------------------------------
    if "total_claim_amount" in df.columns:
        hv_threshold = params.get("high_value_threshold")
        if hv_threshold is None:
            hv_threshold = df["total_claim_amount"].quantile(0.95)
        df["is_high_value_claim"] = (
            df["total_claim_amount"] > hv_threshold
        ).astype(int)

    # --- 7. Policy tenure buckets -----------------------------------
    if "days_policy_to_incident" in df.columns:
        d = df["days_policy_to_incident"].clip(lower=0)
        df["is_new_policy"] = (d < 30).astype(int)
        df["policy_tenure_bucket"] = pd.cut(
            d,
            bins=[-1, 30, 180, 365, 730, np.inf],
            labels=["<1m", "1-6m", "6-12m", "1-2y", ">2y"],
        ).astype(object)

    # --- 8. Cyclical encoding of incident hour ----------------------
    if "incident_hour_of_the_day" in df.columns:
        hr = df["incident_hour_of_the_day"] * np.pi / 12.0
        df["incident_hour_sin"] = np.sin(hr)
        df["incident_hour_cos"] = np.cos(hr)

    return df


# ----------------------------------------------------------------------
# Schema helpers
# ----------------------------------------------------------------------
def get_feature_types(df: pd.DataFrame, target: str = TARGET_COLUMN):
    """Return (categorical_cols, numerical_cols) excluding the target."""
    cols = [c for c in df.columns if c != target]
    categorical = [c for c in cols if df[c].dtype == object]
    numerical = [c for c in cols if c not in categorical]
    return categorical, numerical


def align_to_schema(df: pd.DataFrame, feature_names: list, reference: dict) -> pd.DataFrame:
    """
    Re-order / add / drop columns so `df` matches the training schema.

    * extra columns are dropped,
    * missing columns are filled with the stored reference value
      (median for numeric, mode for categorical).
    """
    out = pd.DataFrame(index=df.index)
    for col in feature_names:
        if col in df.columns:
            out[col] = df[col]
        else:
            out[col] = reference.get(col, np.nan)
    # Ensure correct dtypes
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].astype(object)
    return out


def prepare_for_training(raw_path=DATA_RAW, processed_path=DATA_PROCESSED):
    """
    Full preparation used by `train.py`.

    Returns (X, y, params) where params carries training-derived
    thresholds needed for consistent inference.
    """
    df = load_raw(raw_path)
    df = clean_data(df)
    df = build_features(df)  # params=None -> thresholds estimated from data

    # Persist the cleaned+engineered file for inspection / reuse.
    processed_path = Path(processed_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)

    y = df[TARGET_COLUMN].map({"Y": 1, "N": 0}).astype(int)
    X = df.drop(columns=[TARGET_COLUMN])

    params = {}
    if "total_claim_amount" in df.columns:
        params["high_value_threshold"] = float(
            df["total_claim_amount"].quantile(0.95)
        )
    return X, y, params


if __name__ == "__main__":
    X, y, params = prepare_for_training()
    print("Feature matrix:", X.shape)
    print("Fraud rate: %.1f%%" % (100 * y.mean()))
    print("Engineered columns:", [c for c in X.columns])
    print("Params:", params)
