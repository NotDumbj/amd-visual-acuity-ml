"""Tkinter GUI: enter patient and OCT biomarker values and get the predicted grouped_VA class.

Run from the project root:  python gui/app.py
"""
from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from datetime import datetime
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from gui.validation import FIELD_LABELS, InputError, parse_inputs  # noqa: E402
from src import config as C  # noqa: E402
from src.predict import VAPredictor  # noqa: E402

BG = "#f6f7f9"
CARD = "#ffffff"
TEXT = "#191919"
MUTED = "#666666"
ERROR = "#c62828"
HEADER = "#14305a"
ACCENT = "#257de0"
VOXEL_MM3 = C.VOXEL_UM[0] * C.VOXEL_UM[1] * C.VOXEL_UM[2] * 1e-9   # one voxel in mm^3
CLASS_COLORS = dict(zip(C.CLASS_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
DISCLAIMER = ("This tool gives a machine-learning prediction for coursework purposes only. "
              "It is NOT a clinical diagnosis and must not be used for patient care.")


class VAApp(tk.Tk):
    def __init__(self, model_path=C.BEST_MODEL_PATH, show_dialogs: bool = True):
        super().__init__()
        self.show_dialogs = show_dialogs
        self.title("Visual Acuity Group Predictor (grouped_VA)")
        self.configure(bg=BG)
        self.minsize(1220, 800)
        self._style()
        self.vars: dict[str, tk.StringVar] = {}
        self.err_labels: dict[str, ttk.Label] = {}
        self.entries: dict[str, ttk.Widget] = {}
        self.mm3_labels: dict[str, ttk.Label] = {}
        self._pending_true = None
        try:
            self.predictor = VAPredictor(model_path, Path(model_path).with_name("model_metadata.json"))
        except Exception as exc:  # model missing or unreadable
            self.predictor = None
            self._load_error = str(exc)
        else:
            self._load_error = None
        self._examples = None
        self._build()
        if self._load_error:
            self.status.set(f"Model could not be loaded: {self._load_error}")
            self.predict_btn.state(["disabled"])
            if show_dialogs:
                self.after(200, lambda: messagebox.showerror("Model not found", self._load_error))

    # ------------------------------------------------------------------ layout
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=("DejaVu Sans", 10))
        s.configure("Card.TFrame", background=CARD)
        s.configure("Card.TLabelframe", background=CARD, bordercolor="#dddddd")
        s.configure("Card.TLabelframe.Label", background=CARD, foreground=TEXT, font=("DejaVu Sans", 11, "bold"))
        s.configure("Card.TLabel", background=CARD)
        s.configure("Hint.TLabel", background=CARD, foreground=MUTED, font=("DejaVu Sans", 8))
        s.configure("Err.TLabel", background=CARD, foreground=ERROR, font=("DejaVu Sans", 8))
        s.configure("Title.TLabel", background=BG, font=("DejaVu Sans", 16, "bold"))
        s.configure("Sub.TLabel", background=BG, foreground=MUTED)
        s.configure("Warn.TLabel", background="#fff4e5", foreground="#7a4b00", font=("DejaVu Sans", 9),
                    padding=8)
        s.configure("Accent.TButton", font=("DejaVu Sans", 10, "bold"), padding=(18, 7), foreground="white",
                    background=ACCENT, bordercolor=ACCENT)
        s.map("Accent.TButton", background=[("disabled", "#9bbbe6"), ("active", "#1b63b5")])
        s.configure("TButton", padding=(12, 6))
        s.configure("Error.TEntry", fieldbackground="#fdecea", bordercolor=ERROR)
        s.configure("Error.TCombobox", fieldbackground="#fdecea", bordercolor=ERROR)
        s.configure("Treeview", rowheight=22, font=("DejaVu Sans", 9), background=CARD, fieldbackground=CARD)
        s.configure("Treeview.Heading", font=("DejaVu Sans", 9, "bold"))

    def _build(self):
        head = tk.Frame(self, bg=HEADER, padx=18, pady=12)
        head.pack(fill="x")
        left = tk.Frame(head, bg=HEADER)
        left.pack(side="left")
        tk.Label(left, text="Visual Acuity Group Predictor", bg=HEADER, fg="white",
                 font=("DejaVu Sans", 17, "bold")).pack(anchor="w")
        tk.Label(left, text="Neovascular AMD  |  OCT biomarkers + demographics  ->  predicted grouped_VA "
                            "(ETDRS letter band)", bg=HEADER, fg="#c9d6ea", font=("DejaVu Sans", 10)).pack(anchor="w")
        badge = "model not loaded"
        if self.predictor:
            m = self.predictor.meta
            badge = (f"{m.get('final_model', 'model')}\nCV macro-F1 "
                     f"{m.get('cv_scores', {}).get('cv_f1_macro_mean', float('nan')):.3f}")
        tk.Label(head, text=badge, bg="#24467a", fg="white", font=("DejaVu Sans", 9), justify="right",
                 padx=10, pady=4).pack(side="right")
        ttk.Label(self, text=DISCLAIMER, style="Warn.TLabel", wraplength=1150).pack(fill="x", padx=16, pady=(10, 8))

        body = ttk.Frame(self, padding=(16, 0, 16, 8))
        body.pack(fill="x")
        body.columnconfigure(0, weight=1, minsize=360)
        body.columnconfigure(1, weight=1, minsize=430)
        body.columnconfigure(2, weight=1, minsize=330)

        pat = ttk.LabelFrame(body, text="Patient and visit", style="Card.TLabelframe", padding=10)
        pat.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        pat.columnconfigure(0, weight=1)
        self._entry(pat, "DaysSinceBaseline", 0, hint="e.g. 365")
        for i, col in enumerate(C.CATEGORY_LEVELS, start=1):
            self._combo(pat, col, i, C.CATEGORY_LEVELS[col])

        octf = ttk.LabelFrame(body, text="OCT biomarkers (segmented voxel counts)", style="Card.TLabelframe",
                              padding=10)
        octf.grid(row=0, column=1, sticky="nsew", padx=(0, 8))
        octf.columnconfigure(0, weight=1)
        for i, col in enumerate(C.OCT_FEATURES):
            self._entry(octf, col, i, hint=">= 0; 0 if absent", mm3=True)

        res = ttk.LabelFrame(body, text="Prediction", style="Card.TLabelframe", padding=10)
        res.grid(row=0, column=2, sticky="nsew")
        self.pred_var = tk.StringVar(value="-")
        self.desc_var = tk.StringVar(value="Enter values and press Predict.")
        self.pred_lbl = tk.Label(res, textvariable=self.pred_var, font=("DejaVu Sans", 30, "bold"), bg=CARD, fg=TEXT)
        self.pred_lbl.pack(anchor="w")
        ttk.Label(res, textvariable=self.desc_var, style="Card.TLabel", wraplength=300).pack(anchor="w", pady=(0, 8))
        ttk.Label(res, text="Class probabilities", style="Card.TLabel",
                  font=("DejaVu Sans", 10, "bold")).pack(anchor="w")
        self.canvas = tk.Canvas(res, width=290, height=150, bg=CARD, highlightthickness=0)
        self.canvas.pack(anchor="w", pady=4)
        self._draw_probs(None)
        self.err_box = tk.Label(res, text="", fg=ERROR, bg=CARD, justify="left", wraplength=300,
                                font=("DejaVu Sans", 9))
        self.err_box.pack(anchor="w", pady=(6, 0))
        ttk.Label(res, text="Position on the VA scale", style="Card.TLabel",
                  font=("DejaVu Sans", 10, "bold")).pack(anchor="w", pady=(4, 0))
        self.scale = tk.Canvas(res, width=300, height=46, bg=CARD, highlightthickness=0)
        self.scale.pack(anchor="w", pady=4)
        self._draw_scale(None)

        hist = ttk.LabelFrame(self, text="Recent predictions (this session)", style="Card.TLabelframe", padding=8)
        self._hist_frame = hist
        cols = ("time", "pred", "conf", "true", "key")
        self.history = ttk.Treeview(hist, columns=cols, show="headings", height=4)
        for c_, t_, w_ in zip(cols, ["Time", "Predicted grouped_VA", "Confidence", "True label (examples)",
                                      "Key inputs"], [80, 160, 100, 160, 560]):
            self.history.heading(c_, text=t_)
            self.history.column(c_, width=w_, anchor="w")
        self.history.pack(fill="x")

        btns = ttk.Frame(self, padding=(16, 2, 16, 8))
        btns.pack(fill="x")
        self.predict_btn = ttk.Button(btns, text="Predict", style="Accent.TButton", command=self.on_predict)
        self.predict_btn.pack(side="left")
        ttk.Button(btns, text="Load test-set example", command=self.load_example).pack(side="left", padx=8)
        ttk.Button(btns, text="Clear", command=self.clear).pack(side="left")
        ttk.Button(btns, text="About the model", command=self.show_about).pack(side="right")
        ttk.Label(btns, text="Enter = Predict   Ctrl+L = example   Esc = clear", style="Sub.TLabel").pack(
            side="right", padx=12)
        self.bind("<Return>", lambda e: self.on_predict())
        self.bind("<Control-l>", lambda e: self.load_example())
        self.bind("<Escape>", lambda e: self.clear())
        self._hist_frame.pack(fill="x", padx=16, pady=(0, 4))

        self.status = tk.StringVar()
        if self.predictor:
            m = self.predictor.meta
            self.status.set(f"Model: {m.get('final_model', 'loaded')}  |  CV macro-F1 "
                            f"{m.get('cv_scores', {}).get('cv_f1_macro_mean', float('nan')):.3f}  |  "
                            f"checkpoint: {C.BEST_MODEL_PATH.name}")
        ttk.Label(self, textvariable=self.status, style="Sub.TLabel", padding=(16, 2, 16, 8)).pack(fill="x")

    def _row(self, parent, col, r):
        ttk.Label(parent, text=FIELD_LABELS[col], style="Card.TLabel").grid(row=2 * r, column=0, sticky="w",
                                                                           pady=(4, 0))
        err = ttk.Label(parent, text="", style="Err.TLabel")
        err.grid(row=2 * r + 1, column=0, sticky="w")
        self.err_labels[col] = err

    def _entry(self, parent, col, r, hint="", mm3=False):
        self._row(parent, col, r)
        v = tk.StringVar()
        e = ttk.Entry(parent, textvariable=v, width=14)
        e.grid(row=2 * r, column=1, sticky="e", padx=(8, 0), pady=(4, 0))
        lbl = ttk.Label(parent, text=hint, style="Hint.TLabel")
        lbl.grid(row=2 * r + 1, column=1, sticky="e")
        self.vars[col] = v
        self.entries[col] = e
        if mm3:
            self.mm3_labels[col] = lbl
            v.trace_add("write", lambda *_a, c=col, h=hint: self._update_mm3(c, h))

    def _update_mm3(self, col, hint):
        txt = self.vars[col].get().strip().replace(",", "")
        try:
            val = float(txt)
            out = f"= {val * VOXEL_MM3:.4f} mm\u00b3" if val >= 0 else hint
        except ValueError:
            out = hint
        self.mm3_labels[col].configure(text=out)

    def _combo(self, parent, col, r, values):
        self._row(parent, col, r)
        v = tk.StringVar()
        cb = ttk.Combobox(parent, textvariable=v, values=values, state="readonly", width=15)
        cb.grid(row=2 * r, column=1, sticky="e", padx=(8, 0), pady=(4, 0))
        self.vars[col] = v
        self.entries[col] = cb

    # ------------------------------------------------------------------ actions
    def form_values(self) -> dict:
        return {k: v.get() for k, v in self.vars.items()}

    def set_values(self, values: dict):
        for k, v in values.items():
            if k in self.vars:
                self.vars[k].set("" if pd.isna(v) else str(v))

    def clear(self):
        for v in self.vars.values():
            v.set("")
        for lbl in self.err_labels.values():
            lbl.configure(text="")
        self.err_box.configure(text="")
        self.pred_var.set("-")
        self.pred_lbl.configure(fg=TEXT)
        self.desc_var.set("Enter values and press Predict.")
        self._draw_probs(None)
        self._draw_scale(None)
        self._mark_errors({})
        self._pending_true = None

    def _mark_errors(self, errors):
        for col, w in self.entries.items():
            base = "TCombobox" if isinstance(w, ttk.Combobox) else "TEntry"
            w.configure(style=("Error." + base) if col in errors else base)

    def show_about(self):
        m = self.predictor.meta if self.predictor else {}
        cv = m.get("cv_scores", {})
        txt = (f"Model: {m.get('final_model', 'not loaded')} ({m.get('variant', '-')} settings)\n"
               f"Trained on {m.get('trained_on', {}).get('rows', '?')} scans from "
               f"{m.get('trained_on', {}).get('patients', '?')} patients (Train.csv).\n\n"
               f"5-fold patient-grouped CV: macro-F1 {cv.get('cv_f1_macro_mean', float('nan')):.3f}, "
               f"accuracy {cv.get('cv_accuracy_mean', float('nan')):.3f}, QWK {cv.get('cv_qwk_mean', float('nan')):.3f}.\n\n"
               "Classes (ETDRS letters): 0-35, 36-52, 53-69, >=70.\n"
               "OCT inputs are voxel counts from the segmentation model; one voxel = "
               f"{VOXEL_MM3:.3e} mm\u00b3.\n\n{DISCLAIMER}")
        if self.show_dialogs:
            messagebox.showinfo("About the model", txt)
        return txt

    def load_example(self):
        try:
            if self._examples is None:
                self._examples = pd.read_csv(C.TEST_CSV)
            row = self._examples.sample(1).iloc[0]
        except Exception as exc:
            self._show_error(f"Could not load an example from test.csv: {exc}")
            return None
        self.clear()
        self.set_values({c: row[c] for c in C.INPUT_FEATURES})
        self.desc_var.set(f"Example loaded (true label in test.csv: {row[C.TARGET]}). Press Predict.")
        self._pending_true = row[C.TARGET]
        return row

    def on_predict(self):
        for lbl in self.err_labels.values():
            lbl.configure(text="")
        self.err_box.configure(text="")
        if self.predictor is None:
            self._show_error(f"No model loaded: {self._load_error}")
            return None
        try:
            rec = parse_inputs(self.form_values())
        except InputError as exc:
            for k, msg in exc.errors.items():
                if k in self.err_labels:
                    self.err_labels[k].configure(text=msg)
            self.err_box.configure(text=f"Please correct {len(exc.errors)} highlighted field(s).")
            self._mark_errors(exc.errors)
            self._draw_scale(None)
            self.pred_var.set("-")
            self.pred_lbl.configure(fg=TEXT)
            self._draw_probs(None)
            return None
        try:
            label = str(self.predictor.predict(rec)[0])
            proba = self.predictor.predict_proba(rec).iloc[0].to_dict()
        except Exception as exc:
            self._show_error(f"Prediction failed: {exc}")
            return None
        self.pred_var.set(label)
        self.pred_lbl.configure(fg=CLASS_COLORS.get(label, TEXT))
        self.desc_var.set(f"Predicted grouped_VA: {C.CLASS_DESCRIPTIONS.get(label, label)}. "
                          f"Model confidence {proba[label]:.0%}. Not a clinical diagnosis.")
        self._mark_errors({})
        self._draw_probs(proba, label)
        self._draw_scale(label)
        key = (f"SHRM {rec['SHRM']:,.0f}, IRF {rec['IRF']:,.0f}, SRF {rec['SRF']:,.0f}, "
               f"RPE {rec['RPE']:,.0f}, age {rec['grouped_age']}")
        self.history.insert("", 0, values=(datetime.now().strftime("%H:%M:%S"), label, f"{proba[label]:.0%}",
                                           self._pending_true or "-", key))
        for extra in self.history.get_children()[8:]:
            self.history.delete(extra)
        self._pending_true = None
        return label, proba

    def _show_error(self, msg):
        self.err_box.configure(text=msg)
        if self.show_dialogs:
            messagebox.showerror("Error", msg)

    def _draw_scale(self, label):
        c = self.scale
        c.delete("all")
        w = 70
        for i, k in enumerate(C.CLASS_ORDER):
            x = 4 + i * (w + 4)
            sel = k == label
            c.create_rectangle(x, 4, x + w, 26, fill=CLASS_COLORS[k] if sel else "#e8ecf2",
                               outline=CLASS_COLORS[k], width=2 if sel else 1)
            c.create_text(x + w / 2, 15, text=k, fill="white" if sel else MUTED,
                          font=("DejaVu Sans", 9, "bold" if sel else "normal"))
        c.create_text(4, 38, text="poorer vision", anchor="w", fill=MUTED, font=("DejaVu Sans", 8))
        c.create_text(4 + 4 * (w + 4) - 4, 38, text="better vision", anchor="e", fill=MUTED, font=("DejaVu Sans", 8))

    def _draw_probs(self, proba, label=None):
        c = self.canvas
        c.delete("all")
        x0, bar_w, h, gap = 60, 180, 24, 12
        for i, k in enumerate(C.CLASS_ORDER):
            y = 8 + i * (h + gap)
            c.create_text(x0 - 8, y + h / 2, text=k, anchor="e", fill=TEXT,
                          font=("DejaVu Sans", 9, "bold" if k == label else "normal"))
            c.create_rectangle(x0, y, x0 + bar_w, y + h, fill="#eeeeee", outline="")
            p = 0.0 if proba is None else float(proba.get(k, 0.0))
            if p > 0:
                c.create_rectangle(x0, y, x0 + max(2, bar_w * p), y + h, fill=CLASS_COLORS[k], outline="")
            if k == label:
                c.create_rectangle(x0 - 1, y - 1, x0 + bar_w + 1, y + h + 1, outline=TEXT, width=1)
            c.create_text(x0 + bar_w + 6, y + h / 2, text="-" if proba is None else f"{p:.0%}", anchor="w",
                          font=("DejaVu Sans", 9, "bold" if k == label else "normal"), fill=TEXT)


def main():
    app = VAApp()
    app.mainloop()


if __name__ == "__main__":
    main()
