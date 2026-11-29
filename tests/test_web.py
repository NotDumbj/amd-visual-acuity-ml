"""Streamlit web app: runs headlessly with streamlit's AppTest."""
import pytest

from src import config as C

st_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(C.ROOT / "web" / "app.py")
needs_model = pytest.mark.skipif(not C.BEST_MODEL_PATH.exists(), reason="run `python -m src.train` first")


def _fill(at, values):
    for col in C.INPUT_FEATURES:
        w = at.selectbox(key=f"in_{col}") if col in C.CATEGORY_LEVELS else at.text_input(key=f"in_{col}")
        w.set_value(values[col])


@needs_model
def test_web_app_starts_without_errors():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "Visual Acuity Group Predictor" in at.title[0].value


@needs_model
def test_web_app_predicts_same_as_model(valid_form):
    from gui.validation import parse_inputs
    from src.predict import VAPredictor
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    _fill(at, valid_form)
    at.button[2].click().run()   # Predict
    assert not at.exception
    res = at.session_state["result"]
    assert res["label"] == VAPredictor().predict(parse_inputs(valid_form))[0]
    assert len(at.session_state["history"]) == 1


@needs_model
def test_web_app_shows_validation_errors(valid_form):
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    valid_form["IRF"] = "-5"
    _fill(at, valid_form)
    at.button[2].click().run()
    assert "IRF" in at.session_state["result"]["errors"]
    assert any("negative" in e.value for e in at.error)


@needs_model
def test_web_app_example_and_clear():
    at = st_testing.AppTest.from_file(APP, default_timeout=60).run()
    at.button[0].click().run()   # load example
    assert at.session_state["true_label"] in C.CLASS_ORDER
    at.button[1].click().run()   # clear
    assert at.session_state["in_IRF"] == ""
