"""Training workflow: validate Train.csv -> compare candidate models with patient-grouped CV ->
tune the most promising models -> select the final model -> refit on all training data -> save.

The test set (data/test.csv) is never read here.

Usage:  python -m src.train [--quick]
"""
from __future__ import annotations

import argparse
import json
import warnings
import platform
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.utils.class_weight import compute_sample_weight

from . import config as C
from .data_utils import X_y, clean_dataset, encode_target, load_csv
from .models import PRIMARY_METRIC, SCORING, SEARCH_ITERS, SEARCH_SPACES, candidate_models
from .plot_style import PRIMARY, apply_style, plt, save, sns

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*ill-defined.*")
SELECTION_TOLERANCE = 0.005
TUNING_PATIENT_FRACTION = 0.4  # random search runs on a patient-grouped 40 % subsample (compute budget);
                               # the selected configuration is then refit on 100 % of Train.csv   # models within this macro-F1 of the best are treated as ties -> prefer simpler


def _scoring(has_proba):
    return SCORING if has_proba else {k: v for k, v in SCORING.items() if k != "roc_auc_ovr"}


def _fit_params(needs_weight, y):
    return {"clf__sample_weight": compute_sample_weight("balanced", y)} if needs_weight else {}


def compare_baselines(X, y, groups, models, cv, log):
    rows, fold_scores = [], {}
    for key, (name, factory, complexity, needs_w, has_proba) in models.items():
        t0 = time.perf_counter()
        res = cross_validate(factory(), X, y, groups=groups, cv=cv, scoring=_scoring(has_proba),
                             params=_fit_params(needs_w, y), return_train_score=True, n_jobs=1)
        elapsed = time.perf_counter() - t0
        row = {"key": key, "model": name, "complexity_rank": complexity, "cv_time_s": round(elapsed, 1),
               "mean_fit_time_s": round(float(np.mean(res["fit_time"])), 2)}
        for m in SCORING:
            if f"test_{m}" in res:
                row[f"cv_{m}_mean"] = float(np.mean(res[f"test_{m}"]))
                row[f"cv_{m}_std"] = float(np.std(res[f"test_{m}"]))
                row[f"train_{m}_mean"] = float(np.mean(res[f"train_{m}"]))
        fold_scores[name] = res[f"test_{PRIMARY_METRIC}"].tolist()
        rows.append(row)
        log(f"[baseline] {name:<30} macroF1={row['cv_f1_macro_mean']:.4f}±{row['cv_f1_macro_std']:.4f} "
            f"acc={row['cv_accuracy_mean']:.4f} ({elapsed:.0f}s)")
    return pd.DataFrame(rows), fold_scores


def tune(X, y, groups, models, keys, cv, log, n_iter_scale=1.0):
    tuned = {}
    for key in keys:
        name, factory, complexity, needs_w, has_proba = models[key]
        n_iter = max(2, int(SEARCH_ITERS[key] * n_iter_scale))
        search = RandomizedSearchCV(factory(), SEARCH_SPACES[key], n_iter=n_iter, scoring=_scoring(has_proba),
                                    refit=PRIMARY_METRIC, cv=cv, random_state=C.RANDOM_STATE, n_jobs=1,
                                    return_train_score=True)
        t0 = time.perf_counter()
        search.fit(X, y, groups=groups, **_fit_params(needs_w, y))
        elapsed = time.perf_counter() - t0
        cvr = pd.DataFrame(search.cv_results_)
        cvr.to_csv(C.RESULTS_DIR / f"tuning_{key}.csv", index=False)
        b = search.best_index_
        tuned[key] = {
            "model": name, "best_params": {k: (v.item() if hasattr(v, "item") else v)
                                           for k, v in search.best_params_.items()},
            "n_iter": n_iter, "search_time_s": round(elapsed, 1), "complexity_rank": complexity,
            **{f"cv_{m}_mean": float(cvr.loc[b, f"mean_test_{m}"]) for m in _scoring(has_proba)},
            **{f"cv_{m}_std": float(cvr.loc[b, f"std_test_{m}"]) for m in _scoring(has_proba)},
            "train_f1_macro_mean": float(cvr.loc[b, "mean_train_f1_macro"]),
            "estimator": search.best_estimator_,
        }
        log(f"[tuned]    {name:<30} macroF1={tuned[key]['cv_f1_macro_mean']:.4f}±{tuned[key]['cv_f1_macro_std']:.4f} "
            f"params={tuned[key]['best_params']} ({elapsed:.0f}s)")
    return tuned


def select_final(tuned):
    best = max(v["cv_f1_macro_mean"] for v in tuned.values())
    ties = {k: v for k, v in tuned.items() if v["cv_f1_macro_mean"] >= best - SELECTION_TOLERANCE}
    # among statistically indistinguishable models prefer the simpler one, then the more stable one
    key = sorted(ties, key=lambda k: (ties[k]["complexity_rank"], -ties[k]["cv_f1_macro_mean"]))[0]
    return key, best


def make_figures(baseline_df, fold_scores, tuned, oof_cm, importances, final_name):
    apply_style()
    d = C.MODEL_FIG_DIR
    # comparison of CV macro-F1 / balanced accuracy / QWK
    df = baseline_df.sort_values("cv_f1_macro_mean")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(df["model"], df["cv_f1_macro_mean"], xerr=df["cv_f1_macro_std"], color=PRIMARY, height=0.6,
            error_kw={"elinewidth": 1, "capsize": 3})
    for i, v in enumerate(df["cv_f1_macro_mean"]):
        ax.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set(title="Baseline models: 5-fold patient-grouped CV macro-F1 (Train)", xlabel="Macro-F1 (mean ± SD)",
           ylabel="", xlim=(0, max(df["cv_f1_macro_mean"]) * 1.2))
    save(fig, d / "01_baseline_cv_macro_f1.png")

    # fold-level distribution
    fs = pd.DataFrame(fold_scores).melt(var_name="Model", value_name="Macro-F1")
    order = df["model"].tolist()[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.stripplot(data=fs, y="Model", x="Macro-F1", order=order, color=PRIMARY, size=6, ax=ax, jitter=0.15)
    sns.pointplot(data=fs, y="Model", x="Macro-F1", order=order, color="#191919", linestyle="none",
                  markers="|", markersize=14, errorbar=None, ax=ax)
    ax.set(title="Per-fold macro-F1 across the 5 patient-grouped CV folds", xlabel="Macro-F1", ylabel="")
    save(fig, d / "02_cv_fold_scores.png")

    # train vs validation (overfitting check)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    y = np.arange(len(df))
    ax.barh(y + 0.2, df["train_f1_macro_mean"], height=0.4, color="#f47230", label="Training folds")
    ax.barh(y - 0.2, df["cv_f1_macro_mean"], height=0.4, color=PRIMARY, label="Validation folds")
    ax.set_yticks(y, df["model"])
    ax.set(title="Training vs validation macro-F1 (generalisation gap)", xlabel="Macro-F1", xlim=(0, 1.05))
    ax.legend(loc="lower right")
    save(fig, d / "03_train_vs_validation.png")

    # tuned comparison
    td = pd.DataFrame([{**{k: v for k, v in t.items() if k != "estimator"}, "key": k} for k, t in tuned.items()])
    td = td.sort_values("cv_f1_macro_mean")
    metrics = [("cv_f1_macro_mean", "Macro-F1"), ("cv_balanced_accuracy_mean", "Balanced acc."),
               ("cv_qwk_mean", "Quadratic kappa"), ("cv_accuracy_mean", "Accuracy")]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    width = 0.2
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    for i, (m, lab) in enumerate(metrics):
        ax.barh(np.arange(len(td)) + (i - 1.5) * width, td[m], height=width, color=cols[i], label=lab)
    ax.set_yticks(np.arange(len(td)), td["model"])
    ax.set(title="Tuned models: 3-fold patient-grouped CV (Train)", xlabel="Score", xlim=(0, 1))
    ax.legend(loc="lower right", fontsize=8)
    save(fig, d / "04_tuned_models_comparison.png")

    # OOF confusion matrix
    cmn = oof_cm / oof_cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    sns.heatmap(cmn, annot=np.array([[f"{p:.2f}\n({n:,})" for p, n in zip(rp, rn)] for rp, rn in zip(cmn, oof_cm)]),
                fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=C.CLASS_ORDER, yticklabels=C.CLASS_ORDER, ax=ax,
                cbar_kws={"label": "Row-normalised share"}, annot_kws={"size": 8})
    ax.set(title=f"{final_name}: out-of-fold confusion matrix (Train CV)", xlabel="Predicted grouped_VA",
           ylabel="True grouped_VA")
    save(fig, d / "05_final_oof_confusion_matrix.png")

    # permutation importance
    imp = importances.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(imp["feature"], imp["importance_mean"], xerr=imp["importance_std"], color=PRIMARY, height=0.6,
            error_kw={"elinewidth": 1, "capsize": 2})
    ax.set(title=f"{final_name}: permutation importance (held-out CV fold)",
           xlabel="Mean decrease in macro-F1", ylabel="Input feature")
    save(fig, d / "06_permutation_importance.png")


def main(quick: bool = False):
    if quick:   # never overwrite the real experiment outputs with a smoke-test run
        C.RESULTS_DIR = C.RESULTS_DIR / "quick"
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    C.MODELS_DIR.mkdir(exist_ok=True)
    logf = open(C.RESULTS_DIR / ("train_log_quick.txt" if quick else "train_log.txt"), "w")

    def log(msg):
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t_start = time.perf_counter()
    train = load_csv(C.TRAIN_CSV)
    train, clog = clean_dataset(train)
    log(f"Loaded Train.csv: {len(train)} rows, {train[C.ID_COL].nunique()} patients; cleaning log {clog}")
    if quick:   # smoke-test mode: subsample patients
        ids = pd.Series(train[C.ID_COL].unique()).sample(frac=0.15, random_state=C.RANDOM_STATE)
        train = train[train[C.ID_COL].isin(ids)].reset_index(drop=True)
        log(f"QUICK mode: {len(train)} rows")
    X, y_lbl, groups = X_y(train)
    y = encode_target(y_lbl)

    models = candidate_models()
    if quick:
        models = {k: models[k] for k in ["dummy", "logreg", "hgb"]}
    cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    baseline_df, fold_scores = compare_baselines(X, y, groups, models, cv, log)
    baseline_df.to_csv(C.RESULTS_DIR / "cv_baseline_comparison.csv", index=False)

    # tune the three most promising non-trivial models
    ranked = baseline_df[baseline_df.key != "dummy"].sort_values("cv_f1_macro_mean", ascending=False)
    to_tune = ranked["key"].tolist()[: (1 if quick else 3)]
    # always tune logistic regression too, as the interpretable reference model
    if "logreg" not in to_tune and "logreg" in models:
        to_tune.append("logreg")
    log(f"Tuning: {to_tune}")
    tune_cv = StratifiedGroupKFold(n_splits=C.TUNING_CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    sub_ids = pd.Series(np.unique(groups)).sample(frac=TUNING_PATIENT_FRACTION, random_state=C.RANDOM_STATE)
    sub = np.isin(groups, sub_ids)
    log(f"Tuning subsample: {sub.sum()} rows / {len(sub_ids)} patients")
    tuned = tune(X[sub].reset_index(drop=True), y[sub], groups[sub], models, to_tune, tune_cv, log,
                 n_iter_scale=0.2 if quick else 1.0)
    # Re-score each tuned configuration with the SAME full 5-fold grouped CV used for the baselines,
    # so tuned and default settings are compared on equal terms (the search ran on a subsample).
    candidates = {}
    for key, t in tuned.items():
        has_proba = models[key][4]
        for k in [k for k in list(t) if k.startswith("cv_") or k.startswith("train_")]:
            t["search_" + k] = t.pop(k)
        res = cross_validate(clone(t["estimator"]), X, y, groups=groups, cv=cv, scoring=_scoring(has_proba),
                             params=_fit_params(models[key][3], y), return_train_score=True, n_jobs=1)
        for m in _scoring(has_proba):
            t[f"cv_{m}_mean"] = float(np.mean(res[f"test_{m}"]))
            t[f"cv_{m}_std"] = float(np.std(res[f"test_{m}"]))
        t["train_f1_macro_mean"] = float(np.mean(res["train_f1_macro"]))
        log(f"[tuned, full CV] {t['model']:<25} macroF1={t['cv_f1_macro_mean']:.4f}±{t['cv_f1_macro_std']:.4f}")
        b = baseline_df.set_index("key").loc[key]
        candidates[f"{key}:tuned"] = {**t, "key": key, "variant": "tuned"}
        candidates[f"{key}:default"] = {"key": key, "variant": "default", "model": t["model"],
                                        "complexity_rank": t["complexity_rank"], "best_params": {},
                                        "cv_f1_macro_mean": float(b["cv_f1_macro_mean"]),
                                        "cv_f1_macro_std": float(b["cv_f1_macro_std"]),
                                        "estimator": models[key][1]()}

    final_cand, best_score = select_final(candidates)
    final = candidates[final_cand]
    final_key = final["key"]
    log(f"Selected final model: {final['model']} ({final['variant']} settings; CV macro-F1 "
        f"{final['cv_f1_macro_mean']:.4f}; best {best_score:.4f})")
    needs_w = models[final_key][3]
    best_est = clone(final["estimator"]).fit(X, y, **_fit_params(needs_w, y))   # refit on ALL of Train.csv
    if final["variant"] == "default":
        final = {**baseline_df.set_index("key").loc[final_key].to_dict(), **final}

    # out-of-fold predictions of the final configuration (validation confusion matrix)
    oof = cross_val_predict(clone(best_est), X, y, groups=groups, cv=cv, params=_fit_params(needs_w, y))
    oof_cm = confusion_matrix(y, oof, labels=range(len(C.CLASS_ORDER)))
    np.savetxt(C.RESULTS_DIR / "final_oof_confusion_matrix.csv", oof_cm, fmt="%d", delimiter=",")

    # permutation importance on one held-out patient-grouped fold
    tr_idx, va_idx = next(cv.split(X, y, groups))
    est_fold = clone(best_est).fit(X.iloc[tr_idx], y[tr_idx], **_fit_params(needs_w, y[tr_idx]))
    va_sub = np.random.RandomState(C.RANDOM_STATE).choice(va_idx, size=min(8000, len(va_idx)), replace=False)
    pi = permutation_importance(est_fold, X.iloc[va_sub], y[va_sub], scoring="f1_macro", n_repeats=5,
                                random_state=C.RANDOM_STATE, n_jobs=1)
    importances = pd.DataFrame({"feature": X.columns, "importance_mean": pi.importances_mean,
                                "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    importances.to_csv(C.RESULTS_DIR / "permutation_importance.csv", index=False)

    # save checkpoint + metadata
    joblib.dump(best_est, C.BEST_MODEL_PATH if not quick else C.MODELS_DIR / "quick_model.joblib", compress=3)
    tuned_rows = [{"key": k, **{kk: vv for kk, vv in v.items() if kk != "estimator"}} for k, v in tuned.items()]
    pd.DataFrame(tuned_rows).to_csv(C.RESULTS_DIR / "tuned_model_comparison.csv", index=False)
    meta = {
        "final_model_key": final_key, "final_model": final["model"], "variant": final["variant"],
        "best_params": final["best_params"],
        "classifier_params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                              for k, v in best_est.named_steps["clf"].get_params().items()},
        "tuning": f"RandomizedSearchCV, {C.TUNING_CV_FOLDS}-fold StratifiedGroupKFold on a "
                  f"{int(TUNING_PATIENT_FRACTION*100)}% patient subsample of Train.csv, refit on all of Train.csv",
        "selection_rule": f"highest mean patient-grouped CV macro-F1; models within {SELECTION_TOLERANCE} "
                          "are treated as tied and the simpler model is preferred",
        "cv_scores": {k: v for k, v in final.items() if k.startswith("cv_")},
        "input_features": C.INPUT_FEATURES, "class_order": C.CLASS_ORDER,
        "class_descriptions": C.CLASS_DESCRIPTIONS, "category_levels": C.CATEGORY_LEVELS,
        "trained_on": {"rows": int(len(train)), "patients": int(train[C.ID_COL].nunique())},
        "random_state": C.RANDOM_STATE,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "quick_mode": quick,
    }
    try:
        import xgboost
        meta["versions"]["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    (C.MODEL_META_PATH if not quick else C.MODELS_DIR / "quick_model_metadata.json").write_text(json.dumps(meta, indent=2))
    if not quick:
        make_figures(baseline_df, fold_scores, tuned, oof_cm, importances, final["model"])
    log(f"Done in {(time.perf_counter() - t_start) / 60:.1f} min")
    logf.close()
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fast smoke test on 15%% of patients")
    main(ap.parse_args().quick)
