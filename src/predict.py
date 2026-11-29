"""Inference helpers shared by the testing workflow and the GUI (no training happens here)."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data_utils import decode_target


class VAPredictor:
    def __init__(self, model_path: Path = C.BEST_MODEL_PATH, meta_path: Path = C.MODEL_META_PATH):
        model_path, meta_path = Path(model_path), Path(meta_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}. Run `python -m src.train` first.")
        self.model = joblib.load(model_path)
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.features = self.meta.get("input_features", C.INPUT_FEATURES)
        self.classes = self.meta.get("class_order", C.CLASS_ORDER)

    def _frame(self, records) -> pd.DataFrame:
        df = pd.DataFrame([records]) if isinstance(records, dict) else pd.DataFrame(records)
        missing = [f for f in self.features if f not in df.columns]
        if missing:
            raise ValueError(f"Missing input features: {missing}")
        return df[self.features]

    def predict(self, records) -> np.ndarray:
        return decode_target(self.model.predict(self._frame(records)))

    def predict_proba(self, records) -> pd.DataFrame:
        X = self._frame(records)
        if not hasattr(self.model, "predict_proba"):
            raise AttributeError("The selected model does not provide class probabilities")
        return pd.DataFrame(self.model.predict_proba(X), columns=self.classes)
