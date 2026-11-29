"""Opens the real GUI, fills it with a test-set example (and an invalid form), and saves screenshots.
Used to document the GUI. Needs a display (e.g. `xvfb-run -s "-screen 0 1280x800x24" python gui/screenshot_demo.py`).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
from PIL import ImageGrab  # noqa: E402

from gui.app import VAApp  # noqa: E402
from src import config as C  # noqa: E402


def grab(app, path):
    app.update()
    app.update_idletasks()
    x, y = app.winfo_rootx(), app.winfo_rooty()
    w, h = app.winfo_width(), app.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=None).save(path)
    print("saved", path)


def main():
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    test = pd.read_csv(C.TEST_CSV)
    # first test row of the poorest-vision class that the model classifies correctly (documented in the caption)
    pred = pd.read_csv(C.RESULTS_DIR / "test" / "test_predictions.csv")
    idx = pred.index[(pred["correct"]) & (pred[C.TARGET] == "0-35")][0]
    row = test.iloc[idx]
    app = VAApp(show_dialogs=False)
    app.geometry("1240x840+0+0")
    app.update()
    # two earlier real predictions so the history table is populated
    for j in (5, 40):
        app.set_values({c: test.iloc[j][c] for c in C.INPUT_FEATURES})
        app._pending_true = test.iloc[j][C.TARGET]
        app.on_predict()
    app.set_values({c: row[c] for c in C.INPUT_FEATURES})
    app._pending_true = row[C.TARGET]
    label, proba = app.on_predict()
    app.desc_var.set(app.desc_var.get() + f" (true label in test.csv: {row[C.TARGET]})")
    grab(app, out / "gui_screenshot_1_prediction.png")
    print("predicted", label, "true", row[C.TARGET], {k: round(v, 3) for k, v in proba.items()})
    vals = {c: row[c] for c in C.INPUT_FEATURES}
    vals.update({"IRF": "-25", "SRF": "abc", "DaysSinceBaseline": "12.5", "Gender": ""})
    app.clear()
    app.set_values(vals)
    app.on_predict()
    grab(app, out / "gui_screenshot_2_validation.png")
    app.destroy()


if __name__ == "__main__":
    main()
