"""Model training, saving, loading, prediction consistency and the testing workflow."""
import json

import joblib
import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from src import config as C
from src.data_utils import X_y, encode_target
from src.models import candidate_models
from src.predict import VAPredictor

needs_model = pytest.mark.skipif(not C.BEST_MODEL_PATH.exists(), reason="run `python -m src.train` first")


def test_all_candidate_models_train_and_predict(small_train):
    X, y, _ = X_y(small_train)
    y = encode_target(y)
    for key, (name, factory, *_rest) in candidate_models().items():
        model = factory().fit(X, y)
        pred = model.predict(X.head(50))
        assert set(np.unique(pred)) <= set(range(4)), name


def test_grouped_cv_runs(small_train):
    X, y, g = X_y(small_train)
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=0)
    scores = cross_val_score(candidate_models()["logreg"][1](), X, encode_target(y), groups=g, cv=cv,
                             scoring="f1_macro")
    assert len(scores) == 3 and np.all(scores > 0.2)


def test_model_save_and_load_roundtrip(small_train, tmp_path):
    X, y, _ = X_y(small_train)
    model = candidate_models()["logreg"][1]().fit(X, encode_target(y))
    p = tmp_path / "m.joblib"
    joblib.dump(model, p)
    again = joblib.load(p)
    assert (model.predict(X) == again.predict(X)).all()


@needs_model
def test_checkpoint_loads_and_metadata_consistent():
    pred = VAPredictor()
    meta = json.loads(C.MODEL_META_PATH.read_text())
    assert meta["input_features"] == C.INPUT_FEATURES
    assert meta["class_order"] == C.CLASS_ORDER
    assert meta["quick_mode"] is False
    assert pred.model is not None


@needs_model
def test_predictions_are_deterministic_and_valid(test_df):
    pred = VAPredictor()
    sample = test_df.head(300)
    a, b = pred.predict(sample), pred.predict(sample)
    assert (a == b).all()
    assert set(a) <= set(C.CLASS_ORDER)
    proba = pred.predict_proba(sample)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert (proba.idxmax(axis=1).to_numpy() == a).all()


@needs_model
def test_single_record_prediction_matches_batch(test_df):
    pred = VAPredictor()
    rec = test_df.iloc[7][C.INPUT_FEATURES].to_dict()
    assert pred.predict(rec)[0] == pred.predict(test_df.iloc[[7]])[0]


@needs_model
def test_prediction_requires_all_features(test_df):
    with pytest.raises(ValueError, match="Missing input features"):
        VAPredictor().predict(test_df[C.INPUT_FEATURES].drop(columns=["SRF"]).head(2))


def test_missing_checkpoint_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run `python -m src.train`"):
        VAPredictor(tmp_path / "nope.joblib")


@needs_model
def test_testing_workflow_produces_outputs(tmp_path):
    from src import test as test_wf
    mtime = C.BEST_MODEL_PATH.stat().st_mtime
    metrics = test_wf.main(out_dir=tmp_path / "res", fig_dir=tmp_path / "fig")
    for f in ["classification_report.txt", "confusion_matrix.csv", "test_metrics.json", "test_predictions.csv"]:
        assert (tmp_path / "res" / f).exists()
    assert (tmp_path / "fig" / "test_confusion_matrix.png").exists()
    assert 0 <= metrics["f1_macro"] <= 1
    assert C.BEST_MODEL_PATH.stat().st_mtime == mtime   # testing must not retrain/overwrite the model
