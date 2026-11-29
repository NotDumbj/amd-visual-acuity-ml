"""Testing workflow: load test.csv and the saved checkpoint, predict, evaluate and save reports.
The model is NOT retrained here.

Usage:  python -m src.test [--model models/best_model.joblib] [--test data/test.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             classification_report, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize

from . import config as C
from .data_utils import clean_dataset, encode_target, load_csv
from .plot_style import CLASS_COLORS, apply_style, plt, save, sns
from .predict import VAPredictor


def compute_metrics(y_true, y_pred, proba=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }
    if proba is not None:
        Y = label_binarize(y_true, classes=range(len(C.CLASS_ORDER)))
        m["roc_auc_ovr_macro"] = roc_auc_score(Y, proba, average="macro", multi_class="ovr")
        m["pr_auc_macro"] = average_precision_score(Y, proba, average="macro")
    return {k: float(v) for k, v in m.items()}


def plot_confusion(cm, title, path):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    annot = np.array([[f"{p:.2f}\n({n:,})" for p, n in zip(rp, rn)] for rp, rn in zip(cmn, cm)])
    sns.heatmap(cmn, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=C.CLASS_ORDER,
                yticklabels=C.CLASS_ORDER, ax=ax, cbar_kws={"label": "Row-normalised share (recall)"},
                annot_kws={"size": 8})
    ax.set(title=title, xlabel="Predicted grouped_VA", ylabel="True grouped_VA")
    return save(fig, path)


def plot_curves(y_true, proba, out_dir, name):
    Y = label_binarize(y_true, classes=range(len(C.CLASS_ORDER)))
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(C.CLASS_ORDER):
        fpr, tpr, _ = roc_curve(Y[:, i], proba[:, i])
        ax.plot(fpr, tpr, lw=2, color=CLASS_COLORS[c], label=f"{c} (AUC = {roc_auc_score(Y[:, i], proba[:, i]):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#8a8a8a", lw=1, label="Chance")
    ax.set(title=f"{name}: one-vs-rest ROC curves (test set)", xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(title="grouped_VA", loc="lower right", fontsize=8)
    save(fig, out_dir / "test_roc_curves.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, c in enumerate(C.CLASS_ORDER):
        p, r, _ = precision_recall_curve(Y[:, i], proba[:, i])
        ap = average_precision_score(Y[:, i], proba[:, i])
        ax.plot(r, p, lw=2, color=CLASS_COLORS[c], label=f"{c} (AP = {ap:.3f}; prevalence {Y[:, i].mean():.2f})")
        ax.axhline(Y[:, i].mean(), color=CLASS_COLORS[c], ls=":", lw=1)
    ax.set(title=f"{name}: precision-recall curves (test set)", xlabel="Recall", ylabel="Precision",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(title="grouped_VA (dotted = prevalence)", loc="upper right", fontsize=7)
    save(fig, out_dir / "test_precision_recall_curves.png")


def main(model_path=C.BEST_MODEL_PATH, test_path=C.TEST_CSV, out_dir=None, fig_dir=None):
    out_dir = Path(out_dir or C.RESULTS_DIR / "test")
    fig_dir = Path(fig_dir or C.MODEL_FIG_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    apply_style()
    test = load_csv(test_path)
    test, clog = clean_dataset(test)
    meta_path = Path(model_path).with_name("model_metadata.json")
    predictor = VAPredictor(model_path, meta_path)
    name = predictor.meta.get("final_model", "Final model")

    # leakage guard: patient IDs of the test set must not appear in the training data
    if C.TRAIN_CSV.exists():
        overlap = set(pd.read_csv(C.TRAIN_CSV, usecols=[C.ID_COL])[C.ID_COL]) & set(test[C.ID_COL])
        if overlap:
            raise AssertionError(f"{len(overlap)} test patients also appear in Train.csv")

    y_true = encode_target(test[C.TARGET])
    y_pred = encode_target(predictor.predict(test))
    try:
        proba = predictor.predict_proba(test).to_numpy()
    except AttributeError:
        proba = None
    metrics = compute_metrics(y_true, y_pred, proba)
    metrics.update({"model": name, "test_rows": int(len(test)), "test_patients": int(test[C.ID_COL].nunique()),
                    "cleaning": clog})

    # per-patient (majority-vote) accuracy as a secondary view
    per_pt = pd.DataFrame({"id": test[C.ID_COL], "ok": y_true == y_pred}).groupby("id")["ok"].mean()
    metrics["per_patient_accuracy_mean"] = float(per_pt.mean())
    metrics["per_patient_accuracy_std"] = float(per_pt.std())

    report = classification_report(y_true, y_pred, target_names=C.CLASS_ORDER, digits=4)
    report_dict = classification_report(y_true, y_pred, target_names=C.CLASS_ORDER, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(C.CLASS_ORDER)))

    (out_dir / "classification_report.txt").write_text(f"Model: {name}\nTest rows: {len(test)}\n\n{report}")
    pd.DataFrame(report_dict).T.to_csv(out_dir / "classification_report.csv")
    pd.DataFrame(cm, index=[f"true_{c}" for c in C.CLASS_ORDER],
                 columns=[f"pred_{c}" for c in C.CLASS_ORDER]).to_csv(out_dir / "confusion_matrix.csv")
    (out_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    preds = test[[C.ID_COL, "DaysSinceBaseline", "Eye", C.TARGET]].copy()
    preds["predicted_VA"] = np.asarray(C.CLASS_ORDER, dtype=object)[y_pred]
    preds["correct"] = preds["predicted_VA"] == preds[C.TARGET]
    if proba is not None:
        for i, c in enumerate(C.CLASS_ORDER):
            preds[f"prob_{c}"] = proba[:, i].round(4)
    preds.to_csv(out_dir / "test_predictions.csv", index=False)

    plot_confusion(cm, f"{name}: confusion matrix (held-out test set)", fig_dir / "test_confusion_matrix.png")
    if proba is not None:
        plot_curves(y_true, proba, fig_dir, name)
    print(report)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=2))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(C.BEST_MODEL_PATH))
    ap.add_argument("--test", default=str(C.TEST_CSV))
    a = ap.parse_args()
    main(a.model, a.test)
