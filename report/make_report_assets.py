"""Generates LaTeX tables/macros for the report directly from the saved experiment outputs,
so every number in the report comes from an actual run.  Usage: python report/make_report_assets.py"""
import ast
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

OUT = ROOT / "report" / "generated"
FIG = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
R = C.RESULTS_DIR


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace(">=", r"$\geq$")


def f(x, d=3):
    return f"{x:.{d}f}"


split = json.loads((R / "split_summary.json").read_text())
eda = json.loads((R / "eda_summary.json").read_text())
meta = json.loads(C.MODEL_META_PATH.read_text())
test = json.loads((R / "test" / "test_metrics.json").read_text())
base = pd.read_csv(R / "cv_baseline_comparison.csv")
tuned = pd.read_csv(R / "tuned_model_comparison.csv")
bench_p = R / "test" / "all_models_test_benchmark.csv"
bench = pd.read_csv(bench_p) if bench_p.exists() else None
cls = pd.read_csv(R / "test" / "classification_report.csv", index_col=0)
imp = pd.read_csv(R / "permutation_importance.csv")
tests_p = ROOT / "docs" / "test_results.json"
tests = json.loads(tests_p.read_text()) if tests_p.exists() else None

# ---------------------------------------------------------------- macros
cv = meta["cv_scores"]
macros = {
    "rawRows": f"{eda['raw']['shape'][0]:,}", "rawPatients": f"{eda['raw']['unique_patients']:,}",
    "cleanRows": f"{split['cleaning']['rows_out']:,}", "cleanPatients": f"{split['cleaning']['patients_out']:,}",
    "dropTarget": f"{split['cleaning']['dropped_missing_target']:,}",
    "dropOCT": f"{split['cleaning']['dropped_no_oct_measurements']:,}",
    "trainRows": f"{split['train_rows']:,}", "testRows": f"{split['test_rows']:,}",
    "trainPatients": f"{split['train_patients']:,}", "testPatients": f"{split['test_patients']:,}",
    "multiVAshare": f"{eda['raw']['share_patients_with_more_than_one_VA_class'] * 100:.1f}",
    "finalModel": meta["final_model"], "finalVariant": meta["variant"],
    "cvMacroF": f(cv["cv_f1_macro_mean"]), "cvMacroFsd": f(cv["cv_f1_macro_std"]),
    "cvBalAcc": f(cv["cv_balanced_accuracy_mean"]), "cvAcc": f(cv["cv_accuracy_mean"]), "cvQWK": f(cv["cv_qwk_mean"]),
    "testAcc": f(test["accuracy"]), "testBalAcc": f(test["balanced_accuracy"]), "testMacroF": f(test["f1_macro"]),
    "testWeightedF": f(test["f1_weighted"]), "testQWK": f(test["qwk"]), "testAUC": f(test.get("roc_auc_ovr_macro", float("nan"))),
    "testPRAUC": f(test.get("pr_auc_macro", float("nan"))), "testPrecMacro": f(test["precision_macro"]),
    "testRecMacro": f(test["recall_macro"]),
    "majorityAcc": f(base.set_index("key").loc["dummy", "cv_accuracy_mean"]),
    "nTests": str(tests["total"]) if tests else "?", "nPassed": str(tests["passed"]) if tests else "?",
}
(OUT / "macros.tex").write_text("\n".join(rf"\newcommand{{\{k}}}{{{esc(v)}}}" for k, v in macros.items()) + "\n")

# ---------------------------------------------------------------- baseline table
b = base.sort_values("cv_f1_macro_mean", ascending=False)
rows = []
for _, r in b.iterrows():
    auc = "--" if pd.isna(r.get("cv_roc_auc_ovr_mean")) else f(r["cv_roc_auc_ovr_mean"])
    rows.append(f"{esc(r['model'])} & {f(r['cv_accuracy_mean'])} & {f(r['cv_balanced_accuracy_mean'])} & "
                f"{f(r['cv_f1_macro_mean'])}$\\pm${f(r['cv_f1_macro_std'])} & {f(r['cv_f1_weighted_mean'])} & "
                f"{f(r['cv_qwk_mean'])} & {auc} & {f(r['train_f1_macro_mean'])} \\\\")
(OUT / "table_baseline.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- tuned table
rows, prow = [], []
for _, r in tuned.sort_values("cv_f1_macro_mean", ascending=False).iterrows():
    dflt = base.set_index("key").loc[r["key"]]
    rows.append(f"{esc(r['model'])} & {int(r['n_iter'])} & {f(r['search_cv_f1_macro_mean'])} & "
                f"{f(dflt['cv_f1_macro_mean'])} & {f(r['cv_f1_macro_mean'])}$\\pm${f(r['cv_f1_macro_std'])} & "
                f"{f(r['cv_qwk_mean'])} & {f(r['train_f1_macro_mean'])} \\\\")
    params = ast.literal_eval(r["best_params"])
    ps = ", ".join(f"{k.replace('clf__', '')}={v:.3g}" if isinstance(v, float) else f"{k.replace('clf__', '')}={v}"
                   for k, v in params.items())
    prow.append(f"{esc(r['model'])} & {esc(ps)} \\\\")
(OUT / "table_tuned.tex").write_text("\n".join(rows) + "\n")
(OUT / "table_params.tex").write_text("\n".join(prow) + "\n")

# ---------------------------------------------------------------- per-class test table
rows = []
for c in C.CLASS_ORDER:
    r = cls.loc[c]
    rows.append(f"{esc(c)} & {f(r['precision'])} & {f(r['recall'])} & {f(r['f1-score'])} & {int(r['support']):,} \\\\")
for c, lab in [("macro avg", "Macro avg."), ("weighted avg", "Weighted avg.")]:
    r = cls.loc[c]
    rows.append(f"{lab} & {f(r['precision'])} & {f(r['recall'])} & {f(r['f1-score'])} & {int(r['support']):,} \\\\")
(OUT / "table_perclass.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- benchmark
if bench is not None:
    rows = []
    for _, r in bench.sort_values("f1_macro", ascending=False).iterrows():
        auc = "--" if pd.isna(r.get("roc_auc_ovr_macro")) else f(r["roc_auc_ovr_macro"])
        rows.append(f"{esc(r['model'])} ({r['variant']}) & {f(r['accuracy'])} & {f(r['balanced_accuracy'])} & "
                    f"{f(r['f1_macro'])} & {f(r['qwk'])} & {auc} \\\\")
    (OUT / "table_benchmark.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- importance
rows = [f"{esc(r['feature'])} & {r['importance_mean']:.4f} & {r['importance_std']:.4f} \\\\" for _, r in imp.head(8).iterrows()]
(OUT / "table_importance.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- testing summary
if tests:
    rows = [f"{esc(g)} & {v['passed']} & {v['total']} \\\\" for g, v in tests["groups"].items()]
    (OUT / "table_tests.tex").write_text("\n".join(rows) + "\n")

# ---------------------------------------------------------------- figures
for src in list(C.EDA_FIG_DIR.glob("*.png")) + list(C.MODEL_FIG_DIR.glob("*.png")) + list((ROOT / "docs").glob("gui_screenshot*.png")):
    shutil.copy(src, FIG / src.name)
print("report assets written:", sorted(p.name for p in OUT.iterdir()))
print(json.dumps(macros, indent=1))
