"""Central configuration for the Visual Acuity (grouped_VA) classification project."""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "AMD_longitudinal_MEH_v4.csv"
TRAIN_CSV = DATA_DIR / "Train.csv"
TEST_CSV = DATA_DIR / "test.csv"
MODELS_DIR = ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_META_PATH = MODELS_DIR / "model_metadata.json"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
EDA_FIG_DIR = FIG_DIR / "eda"
MODEL_FIG_DIR = FIG_DIR / "models"

# ---------------------------------------------------------------- reproducibility
RANDOM_STATE = 42
TEST_FRACTION_FOLDS = 5          # 1 of 5 stratified-group folds -> ~20 % test set
CV_FOLDS = 5                     # StratifiedGroupKFold folds for model comparison
TUNING_CV_FOLDS = 3              # StratifiedGroupKFold folds for hyper-parameter search

# ---------------------------------------------------------------- columns
ID_COL = "ID"
TARGET = "grouped_VA"
OCT_FEATURES = [
    "Neurosensory", "RPE", "IRF", "SRF", "SHRM",
    "Drusenoid_PED", "Serous_PED", "Fibrovascular_PED",
]
NUMERIC_FEATURES = ["DaysSinceBaseline"] + OCT_FEATURES
NOMINAL_FEATURES = ["Eye", "FirstTreatedEye", "Gender", "grouped_ethnicity"]
ORDINAL_FEATURES = ["grouped_age"]
ENGINEERED_FEATURES = ["IsFirstTreatedEye"]
INPUT_FEATURES = NUMERIC_FEATURES + NOMINAL_FEATURES + ORDINAL_FEATURES
RAW_COLUMNS = [ID_COL, "DaysSinceBaseline", "Eye", "FirstTreatedEye", "Gender",
               *OCT_FEATURES, "grouped_ethnicity", "grouped_age", TARGET]

# Allowed categorical levels (taken from the actual dataset)
CATEGORY_LEVELS = {
    "Eye": ["Left", "Right"],
    "FirstTreatedEye": ["Left", "Right", "Both"],
    "Gender": ["Female", "Male"],
    "grouped_ethnicity": ["White", "Black", "Asian", "Other or unknown"],
    "grouped_age": ["50-59", "60-69", "70-79", "ge80"],
}
# grouped_VA classes in ascending order of visual acuity (ETDRS letter bands)
CLASS_ORDER = ["0-35", "36-52", "53-69", "ge70"]
CLASS_DESCRIPTIONS = {
    "0-35": "0-35 ETDRS letters (poorest vision)",
    "36-52": "36-52 ETDRS letters",
    "53-69": "53-69 ETDRS letters",
    "ge70": ">= 70 ETDRS letters (best vision)",
}
# Physical voxel size documented in the dataset README (micrometres)
VOXEL_UM = (2.60, 11.72, 47.24)
DAYS_RANGE = (-5000, 6000)       # generous validity range for DaysSinceBaseline
