"""POST-SELECTION benchmark: refit every candidate configuration on Train.csv and score it on test.csv.

Run only after `src.train` has selected and saved the final model. These numbers are reported for
transparency and were NOT used for model selection or tuning.

Usage:  python -m src.benchmark_test
"""
from __future__ import annotations

import ast
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from .data_utils import X_y, clean_dataset, encode_target, load_csv
from .models import candidate_models
from .test import compute_metrics


def main():
    train, _ = clean_dataset(load_csv(C.TRAIN_CSV))
    test, _ = clean_dataset(load_csv(C.TEST_CSV))
    Xtr, ytr, _ = X_y(train)
    Xte, yte, _ = X_y(test)
    ytr, yte = encode_target(ytr), encode_target(yte)
    tuned = pd.read_csv(C.RESULTS_DIR / "tuned_model_comparison.csv").set_index("key")
    rows = []
    for key, (name, factory, _cx, needs_w, has_proba) in candidate_models().items():
        variants = [("default", {})]
        if key in tuned.index:
            variants.append(("tuned", ast.literal_eval(tuned.loc[key, "best_params"])))
        for variant, params in variants:
            est = clone(factory()).set_params(**params)
            t0 = time.perf_counter()
            fit_kw = {"clf__sample_weight": compute_sample_weight("balanced", ytr)} if needs_w else {}
            est.fit(Xtr, ytr, **fit_kw)
            proba = est.predict_proba(Xte) if has_proba else None
            m = compute_metrics(yte, est.predict(Xte), proba)
            rows.append({"model": name, "variant": variant, **m, "fit_time_s": round(time.perf_counter() - t0, 1)})
            print(f"{name:<30} {variant:<8} macroF1={m['f1_macro']:.4f} acc={m['accuracy']:.4f}")
    out = pd.DataFrame(rows)
    (C.RESULTS_DIR / "test").mkdir(parents=True, exist_ok=True)
    out.to_csv(C.RESULTS_DIR / "test" / "all_models_test_benchmark.csv", index=False)
    return out


if __name__ == "__main__":
    main()
