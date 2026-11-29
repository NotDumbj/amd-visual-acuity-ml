"""Streamlit web version of the Visual Acuity Group Predictor (same model and input checks as the Tkinter GUI).

Run locally from the project root:   streamlit run web/app.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from gui.validation import FIELD_LABELS, InputError, parse_inputs  # noqa: E402
from src import config as C  # noqa: E402
from src.predict import VAPredictor  # noqa: E402

CLASS_COLORS = dict(zip(C.CLASS_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
VOXEL_MM3 = C.VOXEL_UM[0] * C.VOXEL_UM[1] * C.VOXEL_UM[2] * 1e-9
DISCLAIMER = ("This tool gives a machine-learning prediction for coursework purposes only. "
              "It is **not** a clinical diagnosis and must not be used for patient care.")

st.set_page_config(page_title="Visual Acuity Group Predictor", page_icon="👁️", layout="wide")


@st.cache_resource
def load_predictor():
    return VAPredictor()


@st.cache_data
def load_examples():
    return pd.read_csv(C.TEST_CSV)


def key(col):
    return f"in_{col}"


def init_state():
    for col in C.INPUT_FEATURES:
        st.session_state.setdefault(key(col), None if col in C.CATEGORY_LEVELS else "")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("true_label", None)
    st.session_state.setdefault("result", None)


def load_example():
    try:
        row = load_examples().sample(1).iloc[0]
    except Exception as exc:  # test.csv missing
        st.session_state["result"] = {"error": f"Could not load an example from test.csv: {exc}"}
        return
    for col in C.INPUT_FEATURES:
        st.session_state[key(col)] = row[col] if col in C.CATEGORY_LEVELS else str(row[col])
    st.session_state["true_label"] = row[C.TARGET]
    st.session_state["result"] = None


def clear_form():
    for col in C.INPUT_FEATURES:
        st.session_state[key(col)] = None if col in C.CATEGORY_LEVELS else ""
    st.session_state["true_label"] = None
    st.session_state["result"] = None


def predict(predictor):
    raw = {col: ("" if st.session_state[key(col)] is None else st.session_state[key(col)]) for col in C.INPUT_FEATURES}
    try:
        rec = parse_inputs(raw)
    except InputError as exc:
        st.session_state["result"] = {"errors": exc.errors}
        return
    label = str(predictor.predict(rec)[0])
    proba = predictor.predict_proba(rec).iloc[0].to_dict()
    st.session_state["result"] = {"label": label, "proba": proba}
    st.session_state["history"].insert(0, {
        "Time": datetime.now().strftime("%H:%M:%S"), "Predicted grouped_VA": label,
        "Confidence": f"{proba[label]:.0%}", "True label (examples)": st.session_state["true_label"] or "-",
        "SHRM": rec["SHRM"], "IRF": rec["IRF"], "SRF": rec["SRF"], "RPE": rec["RPE"], "Age group": rec["grouped_age"]})
    st.session_state["history"] = st.session_state["history"][:10]
    st.session_state["true_label"] = None


def mm3_hint(col):
    try:
        v = float(str(st.session_state[key(col)]).replace(",", ""))
        return f"= {v * VOXEL_MM3:.4f} mm³" if v >= 0 else None
    except ValueError:
        return None


def main():
    init_state()
    try:
        predictor = load_predictor()
    except FileNotFoundError as exc:
        st.error(f"Model could not be loaded: {exc}")
        st.stop()
    meta = predictor.meta
    cv = meta.get("cv_scores", {})

    with st.sidebar:
        st.header("About the model")
        st.markdown(f"**{meta.get('final_model', 'model')}** ({meta.get('variant', '-')} settings)")
        st.markdown(f"Trained on **{meta.get('trained_on', {}).get('rows', '?'):,}** scans from "
                    f"**{meta.get('trained_on', {}).get('patients', '?'):,}** patients.")
        c1, c2 = st.columns(2)
        c1.metric("CV macro-F1", f"{cv.get('cv_f1_macro_mean', float('nan')):.3f}")
        c2.metric("CV accuracy", f"{cv.get('cv_accuracy_mean', float('nan')):.3f}")
        st.caption("5-fold cross-validation grouped by patient ID. Classes are ETDRS letter bands: "
                   "0-35, 36-52, 53-69, >=70. OCT inputs are voxel counts from the segmentation model "
                   f"(1 voxel = {VOXEL_MM3:.3e} mm³).")
        st.warning(DISCLAIMER)

    st.title("👁️ Visual Acuity Group Predictor")
    st.caption("Neovascular AMD · OCT biomarkers + demographics → predicted grouped_VA (ETDRS letter band)")

    errors = (st.session_state["result"] or {}).get("errors", {})
    b1, b2, _ = st.columns([1.4, 0.8, 3.8])
    b1.button("🎲 Load test-set example", on_click=load_example, use_container_width=True)
    b2.button("Clear", on_click=clear_form, use_container_width=True)

    left, mid, right = st.columns([1, 1.15, 1.1], gap="large")
    with left:
        st.subheader("Patient and visit")
        st.text_input(FIELD_LABELS["DaysSinceBaseline"], key=key("DaysSinceBaseline"), placeholder="e.g. 365",
                      help="Days from the first injection (negative = before treatment started)")
        if "DaysSinceBaseline" in errors:
            st.error(errors["DaysSinceBaseline"], icon="⚠️")
        for col, levels in C.CATEGORY_LEVELS.items():
            st.selectbox(FIELD_LABELS[col], levels, key=key(col), index=None, placeholder="Select...")
            if col in errors:
                st.error(errors[col], icon="⚠️")
    with mid:
        st.subheader("OCT biomarkers (voxel counts)")
        for col in C.OCT_FEATURES:
            st.text_input(FIELD_LABELS[col], key=key(col), placeholder=">= 0; 0 if absent")
            if col in errors:
                st.error(errors[col], icon="⚠️")
            elif (h := mm3_hint(col)):
                st.caption(h)
    with right:
        st.subheader("Prediction")
        st.button("Predict", type="primary", on_click=predict, args=(predictor,), use_container_width=True)
        res = st.session_state["result"]
        if res is None:
            st.info("Enter values (or load an example) and press **Predict**.")
            if st.session_state["true_label"]:
                st.caption(f"Example loaded. True label in test.csv: **{st.session_state['true_label']}**")
        elif "error" in res:
            st.error(res["error"])
        elif "errors" in res:
            st.error(f"Please correct {len(res['errors'])} highlighted field(s).")
        else:
            label, proba = res["label"], res["proba"]
            st.markdown(f"<div style='font-size:3rem;font-weight:700;color:{CLASS_COLORS[label]}'>{label}</div>",
                        unsafe_allow_html=True)
            st.markdown(f"**{C.CLASS_DESCRIPTIONS[label]}** · model confidence {proba[label]:.0%}")
            st.markdown("**Class probabilities**")
            for k in C.CLASS_ORDER:
                p = proba[k]
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;margin:2px 0'>"
                    f"<span style='width:48px;font-weight:{700 if k == label else 400}'>{k}</span>"
                    f"<div style='flex:1;background:#eeeeee;height:18px;border-radius:4px'>"
                    f"<div style='width:{p * 100:.1f}%;background:{CLASS_COLORS[k]};height:18px;border-radius:4px'></div>"
                    f"</div><span style='width:40px;text-align:right'>{p:.0%}</span></div>", unsafe_allow_html=True)
            cells = "".join(
                f"<div style='flex:1;text-align:center;padding:4px;border-radius:4px;"
                f"background:{CLASS_COLORS[k] if k == label else '#e8ecf2'};color:{'white' if k == label else '#666'};"
                f"font-weight:{700 if k == label else 400}'>{k}</div>" for k in C.CLASS_ORDER)
            st.markdown("**Position on the VA scale**")
            st.markdown(f"<div style='display:flex;gap:4px'>{cells}</div>"
                        "<div style='display:flex;justify-content:space-between;font-size:0.8rem;color:#666'>"
                        "<span>poorer vision</span><span>better vision</span></div>", unsafe_allow_html=True)
            st.caption("Machine-learning prediction, not a clinical diagnosis.")

    if st.session_state["history"]:
        st.subheader("Recent predictions (this session)")
        st.dataframe(pd.DataFrame(st.session_state["history"]), hide_index=True, use_container_width=True)


main()
