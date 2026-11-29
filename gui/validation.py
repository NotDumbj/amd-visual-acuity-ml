"""Input validation for the GUI (kept free of Tkinter so it can be unit-tested headlessly)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

FIELD_LABELS = {
    "DaysSinceBaseline": "Days since baseline",
    "Eye": "Eye scanned",
    "FirstTreatedEye": "First treated eye",
    "Gender": "Gender",
    "grouped_ethnicity": "Ethnic group",
    "grouped_age": "Age group",
    "Neurosensory": "Neurosensory retina (NSR)",
    "RPE": "Retinal pigment epithelium (RPE)",
    "IRF": "Intraretinal fluid (IRF)",
    "SRF": "Subretinal fluid (SRF)",
    "SHRM": "Subretinal hyperreflective (SHRM)",
    "Drusenoid_PED": "Drusenoid PED",
    "Serous_PED": "Serous PED",
    "Fibrovascular_PED": "Fibrovascular PED",
}
# Upper plausibility bound per OCT feature: total voxels in one scan (512 x 885 x 128)
MAX_VOXELS = 512 * 885 * 128


class InputError(ValueError):
    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("; ".join(f"{FIELD_LABELS.get(k, k)}: {v}" for k, v in errors.items()))


def parse_inputs(raw: dict[str, str]) -> dict:
    """Validate raw string inputs from the form; returns a record ready for VAPredictor.
    Raises InputError listing every problem so the user can fix them all at once."""
    errors, rec = {}, {}
    val = str(raw.get("DaysSinceBaseline", "")).strip()
    if val == "":
        errors["DaysSinceBaseline"] = "required (whole number of days; negative = before first injection)"
    else:
        try:
            f = float(val)
            if not math.isfinite(f) or f != int(f):
                raise ValueError
            lo, hi = C.DAYS_RANGE
            if not lo <= f <= hi:
                errors["DaysSinceBaseline"] = f"must be between {lo} and {hi}"
            rec["DaysSinceBaseline"] = int(f)
        except ValueError:
            errors["DaysSinceBaseline"] = "must be a whole number"
    for col, levels in C.CATEGORY_LEVELS.items():
        v = str(raw.get(col, "")).strip()
        if v == "":
            errors[col] = "please select a value"
        elif v not in levels:
            errors[col] = f"must be one of {levels}"
        else:
            rec[col] = v
    for col in C.OCT_FEATURES:
        v = str(raw.get(col, "")).strip().replace(",", "")
        if v == "":
            errors[col] = "required (voxel count, 0 if the feature is absent)"
            continue
        try:
            f = float(v)
        except ValueError:
            errors[col] = "must be a number"
            continue
        if not math.isfinite(f):
            errors[col] = "must be a finite number"
        elif f < 0:
            errors[col] = "cannot be negative"
        elif f > MAX_VOXELS:
            errors[col] = f"exceeds the number of voxels in one OCT volume ({MAX_VOXELS:,})"
        else:
            rec[col] = f
    if errors:
        raise InputError(errors)
    return rec
