import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402


@pytest.fixture(scope="session")
def train_df():
    return pd.read_csv(C.TRAIN_CSV)


@pytest.fixture(scope="session")
def test_df():
    return pd.read_csv(C.TEST_CSV)


@pytest.fixture(scope="session")
def small_train(train_df):
    ids = pd.Series(train_df[C.ID_COL].unique()).sample(n=250, random_state=0)
    return train_df[train_df[C.ID_COL].isin(ids)].reset_index(drop=True)


@pytest.fixture()
def valid_form(test_df):
    row = test_df.iloc[0]
    return {c: str(row[c]) for c in C.INPUT_FEATURES}
