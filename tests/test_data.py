"""Dataset loading, validation, cleaning, preprocessing and patient-level splitting."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data_utils import (DataValidationError, X_y, build_preprocessor, clean_dataset, encode_target,
                            decode_target, load_csv, validate_structure)
from src.split_data import grouped_split, verify_split


def test_raw_dataset_loads_with_expected_shape():
    df = load_csv(C.RAW_CSV)
    assert df.shape == (169716, 16)
    assert set(C.RAW_COLUMNS) <= set(df.columns)


def test_raw_dataset_unchanged():
    import hashlib
    expected = (C.DATA_DIR / "raw" / "SHA256SUMS.txt").read_text().split()[0]
    assert hashlib.sha256(C.RAW_CSV.read_bytes()).hexdigest() == expected


def test_train_and_test_csv_exist_and_validate(train_df, test_df):
    validate_structure(train_df)
    validate_structure(test_df)
    assert train_df[C.TARGET].notna().all() and test_df[C.TARGET].notna().all()


def test_validation_rejects_missing_column(train_df):
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_structure(train_df.drop(columns=["IRF"]))


def test_validation_rejects_unknown_category(train_df):
    bad = train_df.head(5).copy()
    bad.loc[0, "Eye"] = "Middle"
    with pytest.raises(DataValidationError, match="Unexpected levels"):
        validate_structure(bad)


def test_validation_rejects_unknown_label(train_df):
    bad = train_df.head(5).copy()
    bad.loc[0, C.TARGET] = "20/20"
    with pytest.raises(DataValidationError, match="Unexpected target"):
        validate_structure(bad)


def test_cleaning_removes_unlabelled_and_no_oct_rows():
    raw = pd.read_csv(C.RAW_CSV)
    clean, log = clean_dataset(raw)
    assert clean[C.TARGET].notna().all()
    assert clean[C.OCT_FEATURES].notna().all(axis=1).all()
    assert log["rows_out"] == len(clean) == 115332
    assert clean.duplicated().sum() == 0


def test_no_patient_overlap_between_train_and_test(train_df, test_df):
    assert set(train_df[C.ID_COL]).isdisjoint(set(test_df[C.ID_COL]))


def test_split_is_reproducible_and_stratified():
    clean, _ = clean_dataset(pd.read_csv(C.RAW_CSV))
    tr1, te1 = grouped_split(clean)
    tr2, te2 = grouped_split(clean)
    assert te1[C.ID_COL].equals(te2[C.ID_COL])
    s = verify_split(tr1, te1)
    assert 0.17 < s["test_row_fraction"] < 0.23
    for c in C.CLASS_ORDER:
        assert abs(s["train_class_distribution"][c] - s["test_class_distribution"][c]) < 0.02


def test_saved_split_matches_regenerated_split(test_df):
    clean, _ = clean_dataset(pd.read_csv(C.RAW_CSV))
    _, te = grouped_split(clean)
    assert set(te[C.ID_COL]) == set(test_df[C.ID_COL])


def test_verify_split_detects_overlap(train_df):
    with pytest.raises(AssertionError):
        verify_split(train_df, train_df.head(10))


def test_preprocessor_output_is_finite_and_fit_on_train_only(small_train, test_df):
    X, y, _ = X_y(small_train)
    prep = build_preprocessor().fit(X)
    Xt = prep.transform(test_df[C.INPUT_FEATURES].head(500))
    assert np.isfinite(Xt).all()
    # 8 OCT + days + one-hot(2+3+2+4) + age + flag = 22 columns
    assert Xt.shape[1] == 22


def test_preprocessor_handles_missing_and_invalid_values(small_train):
    X, _, _ = X_y(small_train)
    prep = build_preprocessor().fit(X)
    bad = X.head(3).copy()
    bad.loc[bad.index[0], "IRF"] = -5           # invalid negative voxel count -> imputed
    bad.loc[bad.index[1], "Gender"] = np.nan     # missing categorical -> imputed
    bad.loc[bad.index[2], "DaysSinceBaseline"] = 10 ** 7  # out-of-range -> imputed
    assert np.isfinite(prep.transform(bad)).all()


def test_target_encoding_roundtrip():
    labels = np.array(C.CLASS_ORDER * 2, dtype=object)
    assert (decode_target(encode_target(labels)) == labels).all()
