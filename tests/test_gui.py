"""GUI input validation (headless) and GUI functionality (needs a display, e.g. xvfb-run)."""
import os

import pytest

from gui.validation import MAX_VOXELS, InputError, parse_inputs
from src import config as C


def test_valid_form_parses(valid_form):
    rec = parse_inputs(valid_form)
    assert set(rec) == set(C.INPUT_FEATURES)
    assert isinstance(rec["DaysSinceBaseline"], int)


@pytest.mark.parametrize("field,value,msg", [
    ("DaysSinceBaseline", "", "required"),
    ("DaysSinceBaseline", "abc", "whole number"),
    ("DaysSinceBaseline", "12.5", "whole number"),
    ("DaysSinceBaseline", "99999", "between"),
    ("IRF", "", "required"),
    ("IRF", "-1", "negative"),
    ("SRF", "ten", "number"),
    ("SHRM", "nan", "finite"),
    ("RPE", str(MAX_VOXELS + 1), "exceeds"),
    ("Eye", "", "select"),
    ("Gender", "Other", "must be one of"),
])
def test_invalid_inputs_are_reported(valid_form, field, value, msg):
    valid_form[field] = value
    with pytest.raises(InputError) as e:
        parse_inputs(valid_form)
    assert field in e.value.errors and msg in e.value.errors[field]


def test_all_errors_reported_together(valid_form):
    valid_form.update({"IRF": "-3", "Eye": "", "DaysSinceBaseline": "x"})
    with pytest.raises(InputError) as e:
        parse_inputs(valid_form)
    assert {"IRF", "Eye", "DaysSinceBaseline"} <= set(e.value.errors)


def test_thousands_separators_accepted(valid_form):
    valid_form["Neurosensory"] = "6,234,296"
    assert parse_inputs(valid_form)["Neurosensory"] == 6234296.0


has_display = pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="needs a display (run with xvfb-run)")
needs_model = pytest.mark.skipif(not C.BEST_MODEL_PATH.exists(), reason="run `python -m src.train` first")


@has_display
@needs_model
def test_gui_launches_and_predicts(valid_form):
    from gui.app import VAApp
    app = VAApp(show_dialogs=False)
    try:
        app.update()
        app.set_values(valid_form)
        label, proba = app.on_predict()
        assert label in C.CLASS_ORDER and app.pred_var.get() == label
        assert abs(sum(proba.values()) - 1) < 1e-6
        from src.predict import VAPredictor
        assert label == VAPredictor().predict(parse_inputs(valid_form))[0]   # GUI == direct model call
    finally:
        app.destroy()


@has_display
@needs_model
def test_gui_shows_validation_errors(valid_form):
    from gui.app import VAApp
    app = VAApp(show_dialogs=False)
    try:
        valid_form["SRF"] = "-10"
        app.set_values(valid_form)
        assert app.on_predict() is None
        assert "negative" in app.err_labels["SRF"].cget("text")
        assert app.pred_var.get() == "-"
    finally:
        app.destroy()


@has_display
@needs_model
def test_gui_example_and_clear():
    from gui.app import VAApp
    app = VAApp(show_dialogs=False)
    try:
        row = app.load_example()
        assert row is not None and app.vars["Eye"].get() in C.CATEGORY_LEVELS["Eye"]
        assert app.on_predict() is not None
        app.clear()
        assert all(v.get() == "" for v in app.vars.values()) and app.pred_var.get() == "-"
    finally:
        app.destroy()


@has_display
def test_gui_handles_missing_model(tmp_path):
    from gui.app import VAApp
    app = VAApp(model_path=tmp_path / "missing.joblib", show_dialogs=False)
    try:
        assert app.predictor is None
        assert "not found" in app.status.get()
        assert app.on_predict() is None
    finally:
        app.destroy()
