"""Patient-grouped, class-stratified train/test split -> data/Train.csv and data/test.csv.

Usage:  python -m src.split_data
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C
from .data_utils import clean_dataset, load_csv


def grouped_split(df: pd.DataFrame, n_splits: int = C.TEST_FRACTION_FOLDS, seed: int = C.RANDOM_STATE):
    """Hold out one fold of StratifiedGroupKFold: all rows of a patient ID fall in one partition,
    while the class distribution is kept as close as possible to the full data."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, df[C.TARGET], groups=df[C.ID_COL]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def verify_split(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    overlap = set(train[C.ID_COL]) & set(test[C.ID_COL])
    if overlap:
        raise AssertionError(f"Patient overlap between train and test: {len(overlap)} IDs")
    dist = lambda d: d[C.TARGET].value_counts(normalize=True).reindex(C.CLASS_ORDER).round(4).to_dict()
    return {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_patients": int(train[C.ID_COL].nunique()), "test_patients": int(test[C.ID_COL].nunique()),
        "test_row_fraction": round(len(test) / (len(train) + len(test)), 4),
        "patient_overlap": 0,
        "train_class_distribution": dist(train), "test_class_distribution": dist(test),
    }


def main():
    raw = load_csv(C.RAW_CSV)
    clean, log = clean_dataset(raw)
    train, test = grouped_split(clean)
    summary = verify_split(train, test)
    summary["cleaning"] = log
    train.to_csv(C.TRAIN_CSV, index=False)
    test.to_csv(C.TEST_CSV, index=False)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    (C.RESULTS_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
