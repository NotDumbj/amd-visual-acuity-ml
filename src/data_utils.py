"""Data loading, validation, cleaning, feature engineering and preprocessing pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C


class DataValidationError(ValueError):
    """Raised when a dataset does not have the expected structure."""


# --------------------------------------------------------------------------- loading
def load_csv(path, require_target: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_structure(df, require_target=require_target)
    return df


def validate_structure(df: pd.DataFrame, require_target: bool = True) -> None:
    """Check that the required columns exist and have sensible types/levels."""
    required = [C.ID_COL, *C.INPUT_FEATURES] + ([C.TARGET] if require_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("Dataset is empty")
    for col in C.NUMERIC_FEATURES:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column '{col}' must be numeric")
    for col, levels in C.CATEGORY_LEVELS.items():
        bad = set(df[col].dropna().unique()) - set(levels)
        if bad:
            raise DataValidationError(f"Unexpected levels in '{col}': {sorted(bad)}")
    if require_target:
        bad = set(df[C.TARGET].dropna().unique()) - set(C.CLASS_ORDER)
        if bad:
            raise DataValidationError(f"Unexpected target labels: {sorted(bad)}")


# --------------------------------------------------------------------------- cleaning
def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Rows usable for supervised learning. Returns cleaned frame and a log of what was removed."""
    log = {"rows_in": int(len(df))}
    out = df.copy()
    n = len(out)
    out = out[out[C.TARGET].notna()]
    log["dropped_missing_target"] = int(n - len(out))
    n = len(out)
    out = out[out[C.OCT_FEATURES].notna().any(axis=1)]
    log["dropped_no_oct_measurements"] = int(n - len(out))
    n = len(out)
    neg = (out[C.OCT_FEATURES] < 0).any(axis=1)
    out = out[~neg]
    log["dropped_negative_voxel_counts"] = int(n - len(out))
    n = len(out)
    out = out.drop_duplicates()
    log["dropped_exact_duplicates"] = int(n - len(out))
    log["rows_out"] = int(len(out))
    log["patients_out"] = int(out[C.ID_COL].nunique())
    return out.reset_index(drop=True), log


# --------------------------------------------------------------------------- features
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds IsFirstTreatedEye (1 if the scanned eye is the first treated eye or both eyes were
    treated at baseline) and coerces invalid numeric values to NaN so they are imputed."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col in C.NUMERIC_FEATURES:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        for col in C.OCT_FEATURES:
            X.loc[X[col] < 0, col] = np.nan
        lo, hi = C.DAYS_RANGE
        X.loc[(X["DaysSinceBaseline"] < lo) | (X["DaysSinceBaseline"] > hi), "DaysSinceBaseline"] = np.nan
        same = (X["Eye"] == X["FirstTreatedEye"]) | (X["FirstTreatedEye"] == "Both")
        X["IsFirstTreatedEye"] = np.where(X["FirstTreatedEye"].isna(), np.nan, same.astype(float))
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(C.INPUT_FEATURES) + C.ENGINEERED_FEATURES)


def build_preprocessor(scale: bool = True) -> Pipeline:
    """Leakage-safe preprocessing: every statistic is learned inside fit() on training folds."""
    oct_steps = [("impute", SimpleImputer(strategy="median")),
                 ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]
    day_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        oct_steps.append(("scale", StandardScaler()))
        day_steps.append(("scale", StandardScaler()))
    ct = ColumnTransformer(
        transformers=[
            ("oct", Pipeline(oct_steps), C.OCT_FEATURES),
            ("days", Pipeline(day_steps), ["DaysSinceBaseline"]),
            ("nominal", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(categories=[C.CATEGORY_LEVELS[c] for c in C.NOMINAL_FEATURES],
                                         handle_unknown="ignore", sparse_output=False)),
            ]), C.NOMINAL_FEATURES),
            ("age", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ordinal", OrdinalEncoder(categories=[C.CATEGORY_LEVELS["grouped_age"]],
                                           handle_unknown="use_encoded_value", unknown_value=np.nan)),
                ("impute2", SimpleImputer(strategy="most_frequent")),
            ]), C.ORDINAL_FEATURES),
            ("flag", SimpleImputer(strategy="most_frequent"), C.ENGINEERED_FEATURES),
        ],
        remainder="drop", verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FeatureEngineer()), ("columns", ct)])


def X_y(df: pd.DataFrame):
    X = df[C.INPUT_FEATURES].copy()
    y = df[C.TARGET].copy() if C.TARGET in df else None
    groups = df[C.ID_COL].to_numpy() if C.ID_COL in df else None
    return X, y, groups


def encode_target(y) -> np.ndarray:
    mapping = {c: i for i, c in enumerate(C.CLASS_ORDER)}
    return pd.Series(y).map(mapping).to_numpy()


def decode_target(y_int) -> np.ndarray:
    return np.asarray(C.CLASS_ORDER, dtype=object)[np.asarray(y_int, dtype=int)]
