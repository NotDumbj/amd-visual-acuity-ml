"""Exploratory data analysis. Raw-data quality checks use the full raw file; distributional
analysis that could inform modelling decisions uses Train.csv only (the test set stays unseen).

Usage:  python -m src.eda
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .plot_style import CLASS_COLORS, PRIMARY, apply_style, plt, save, sns


def raw_overview(raw: pd.DataFrame) -> dict:
    per_patient = raw.groupby(C.ID_COL).size()
    labelled = raw.dropna(subset=[C.TARGET])
    labels_per_patient = labelled.groupby(C.ID_COL)[C.TARGET].nunique()
    return {
        "shape": list(raw.shape),
        "columns": {c: str(t) for c, t in raw.dtypes.items()},
        "unique_patients": int(raw[C.ID_COL].nunique()),
        "records_per_patient": per_patient.describe().round(2).to_dict(),
        "missing_values": raw.isna().sum().astype(int).to_dict(),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_rows_ignoring_id": int(raw.drop(columns=C.ID_COL).duplicated().sum()),
        "rows_with_all_oct_missing": int(raw[C.OCT_FEATURES].isna().all(axis=1).sum()),
        "rows_with_some_but_not_all_oct_missing": int((raw[C.OCT_FEATURES].isna().any(axis=1)
                                                       & ~raw[C.OCT_FEATURES].isna().all(axis=1)).sum()),
        "patients_with_both_eyes": int((raw.groupby(C.ID_COL)["Eye"].nunique() == 2).sum()),
        "patients_with_changing_age_group": int((raw.groupby(C.ID_COL)["grouped_age"].nunique() > 1).sum()),
        "target_distribution_raw": raw[C.TARGET].value_counts(dropna=False).rename(str).astype(int).to_dict(),
        "patients_with_more_than_one_VA_class": int((labels_per_patient > 1).sum()),
        "share_patients_with_more_than_one_VA_class": round(float((labels_per_patient > 1).mean()), 4),
        "multiple_scans_same_patient_day_eye": int(raw.groupby([C.ID_COL, "DaysSinceBaseline", "Eye"]).size().gt(1).sum()),
        "days_since_baseline": raw["DaysSinceBaseline"].describe().round(1).to_dict(),
    }


def iqr_outliers(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        x = df[c].dropna()
        q1, q3 = x.quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1)
        lx = np.log1p(x)
        lq1, lq3 = lx.quantile([0.25, 0.75])
        lhi, llo = lq3 + 1.5 * (lq3 - lq1), lq1 - 1.5 * (lq3 - lq1)
        rows.append({"feature": c, "median": x.median(), "max": x.max(), "zero_share": round((x == 0).mean(), 4),
                     "skewness": round(x.skew(), 2), "iqr_outliers_raw": int((x > hi).sum()),
                     "iqr_outliers_raw_share": round((x > hi).mean(), 4),
                     "iqr_outliers_log1p": int(((lx > lhi) | (lx < llo)).sum())})
    return pd.DataFrame(rows)


def run(save_dir=C.EDA_FIG_DIR):
    apply_style()
    raw = pd.read_csv(C.RAW_CSV)
    train = pd.read_csv(C.TRAIN_CSV)
    test = pd.read_csv(C.TEST_CSV)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    summary = {"raw": raw_overview(raw)}
    figs = []

    # 1 missing values (raw)
    miss = raw.isna().mean().mul(100).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(miss.index, miss.values, color=PRIMARY, height=0.6)
    for i, v in enumerate(miss.values):
        if v > 0:
            ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=8)
    ax.set(title="Missing values per column (raw dataset, n = %d rows)" % len(raw),
           xlabel="Missing (% of rows)", ylabel="Column")
    figs.append(save(fig, save_dir / "01_missing_values.png"))

    # 2 records per patient
    per_patient = raw.groupby(C.ID_COL).size()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(per_patient, bins=40, color=PRIMARY, edgecolor="white")
    ax.axvline(per_patient.median(), color="#191919", ls="--", lw=1.2, label=f"median = {per_patient.median():.0f}")
    ax.set(title=f"Records per patient ID (raw, {per_patient.size} patients)",
           xlabel="Number of records for the patient", ylabel="Number of patients")
    ax.legend()
    figs.append(save(fig, save_dir / "02_records_per_patient.png"))

    # 3 target distribution (train) + split comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    counts = train[C.TARGET].value_counts().reindex(C.CLASS_ORDER)
    axes[0].bar(C.CLASS_ORDER, counts.values, color=[CLASS_COLORS[c] for c in C.CLASS_ORDER], width=0.6)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom", fontsize=8)
    axes[0].set(title="grouped_VA class distribution (Train.csv)", xlabel="grouped_VA (ETDRS letters)",
                ylabel="Number of records", ylim=(0, counts.max() * 1.18))
    dist = pd.DataFrame({"Train": train[C.TARGET].value_counts(normalize=True),
                         "Test": test[C.TARGET].value_counts(normalize=True)}).reindex(C.CLASS_ORDER) * 100
    dist.plot.bar(ax=axes[1], color=[PRIMARY, "#f47230"], width=0.7, rot=0)
    axes[1].set(title="Class proportions after patient-grouped split", xlabel="grouped_VA (ETDRS letters)",
                ylabel="Share of partition (%)")
    axes[1].legend(title="Partition")
    figs.append(save(fig, save_dir / "03_target_distribution.png"))

    # 4 distinct VA classes per patient (train)
    nunq = train.groupby(C.ID_COL)[C.TARGET].nunique().value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(nunq.index.astype(str), nunq.values, color=PRIMARY, width=0.6)
    ax.set(title="Distinct grouped_VA classes observed per patient (Train)",
           xlabel="Number of different VA classes for the same patient", ylabel="Number of patients")
    figs.append(save(fig, save_dir / "04_va_classes_per_patient.png"))

    # 5 OCT feature distributions (log1p)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5))
    for ax, c in zip(axes.ravel(), C.OCT_FEATURES):
        ax.hist(np.log1p(train[c]), bins=50, color=PRIMARY, edgecolor="white", linewidth=0.3)
        ax.set(title=c, xlabel="log(1 + voxel count)", ylabel="Records")
    fig.suptitle("Distributions of OCT segmentation volumes (Train, log1p scale)", fontweight="bold")
    fig.tight_layout()
    figs.append(save(fig, save_dir / "05_oct_distributions_log.png"))

    # 6 OCT features by class (boxplots, log1p)
    long = train.melt(id_vars=[C.TARGET], value_vars=C.OCT_FEATURES, var_name="feature", value_name="v")
    long["log1p(voxels)"] = np.log1p(long["v"])
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, c in zip(axes.ravel(), C.OCT_FEATURES):
        sns.boxplot(data=long[long.feature == c], x=C.TARGET, y="log1p(voxels)", hue=C.TARGET, order=C.CLASS_ORDER,
                    palette=CLASS_COLORS, ax=ax, fliersize=0.5, linewidth=0.8, legend=False)
        ax.set(title=c, xlabel="grouped_VA", ylabel="log(1 + voxel count)")
    fig.suptitle("OCT biomarker volumes by visual-acuity group (Train)", fontweight="bold")
    fig.tight_layout()
    figs.append(save(fig, save_dir / "06_oct_by_class_boxplots.png"))

    # 7 categorical distributions and class mix
    cats = C.NOMINAL_FEATURES + C.ORDINAL_FEATURES
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, c in zip(axes.ravel(), cats):
        ct = pd.crosstab(train[c], train[C.TARGET], normalize="index").reindex(columns=C.CLASS_ORDER) * 100
        ct = ct.reindex([l for l in C.CATEGORY_LEVELS[c] if l in ct.index])
        ct.plot.barh(stacked=True, ax=ax, color=[CLASS_COLORS[k] for k in C.CLASS_ORDER], width=0.7,
                     edgecolor="white", linewidth=1, legend=False)
        n = train[c].value_counts()
        ax.set_yticks(range(len(ct)), [f"{l} (n={n.get(l, 0):,})" for l in ct.index])
        ax.set(title=c, xlabel="Share of records (%)", ylabel="", xlim=(0, 100))
    axes.ravel()[-1].axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    axes.ravel()[-1].legend(handles, labels, title="grouped_VA", loc="center", fontsize=11, title_fontsize=12)
    fig.suptitle("Categorical features: counts and grouped_VA mix (Train)", fontweight="bold")
    fig.tight_layout()
    figs.append(save(fig, save_dir / "07_categorical_vs_target.png"))

    # 8 correlation (Spearman) incl. ordinal target
    num = train[C.NUMERIC_FEATURES].copy()
    num["grouped_age (ordinal)"] = train["grouped_age"].map({l: i for i, l in enumerate(C.CATEGORY_LEVELS["grouped_age"])})
    num["grouped_VA (ordinal)"] = train[C.TARGET].map({l: i for i, l in enumerate(C.CLASS_ORDER)})
    corr = num.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"label": "Spearman rho", "shrink": 0.8})
    ax.set_title("Spearman correlation of numeric features and ordinal VA (Train)")
    figs.append(save(fig, save_dir / "08_correlation_heatmap.png"))
    summary["spearman_with_VA"] = corr["grouped_VA (ordinal)"].drop("grouped_VA (ordinal)").round(3).sort_values().to_dict()

    # 9 days since baseline by class
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in C.CLASS_ORDER:
        sns.kdeplot(train.loc[train[C.TARGET] == k, "DaysSinceBaseline"], ax=ax, color=CLASS_COLORS[k], lw=2, label=k,
                    common_norm=False)
    ax.set(title="DaysSinceBaseline by grouped_VA (Train)", xlabel="Days since first injection", ylabel="Density")
    ax.legend(title="grouped_VA")
    figs.append(save(fig, save_dir / "09_days_since_baseline_by_class.png"))

    # 10 zero share / outliers
    out = iqr_outliers(train, C.OCT_FEATURES)
    out.to_csv(C.RESULTS_DIR / "eda_outliers.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(out))
    ax.bar(x - 0.2, out["iqr_outliers_raw_share"] * 100, width=0.4, color=PRIMARY, label="Raw scale")
    ax.bar(x + 0.2, out["iqr_outliers_log1p"] / len(train) * 100, width=0.4, color="#f47230", label="log1p scale")
    ax.set_xticks(x, out["feature"], rotation=30, ha="right")
    ax.set(title="Share of records flagged as outliers by the 1.5xIQR rule (Train)", ylabel="Records flagged (%)",
           xlabel="OCT feature")
    ax.legend()
    figs.append(save(fig, save_dir / "10_outlier_share.png"))

    # tables
    summary["train_numeric_summary"] = train[C.NUMERIC_FEATURES].describe().T.round(1).to_dict(orient="index")
    summary["oct_median_by_class"] = train.groupby(C.TARGET)[C.OCT_FEATURES].median().reindex(C.CLASS_ORDER).round(1).to_dict(orient="index")
    summary["zero_share"] = (train[C.OCT_FEATURES] == 0).mean().round(4).to_dict()
    summary["outliers"] = out.to_dict(orient="records")
    (C.RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"Saved {len(figs)} figures to {save_dir}")
    return summary, figs


if __name__ == "__main__":
    run()
