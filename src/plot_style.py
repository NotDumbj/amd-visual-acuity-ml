"""Shared Matplotlib/Seaborn style so every figure looks consistent."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from . import config as C

# Categorical slots (validated default palette): blue, orange, aqua, yellow
CLASS_COLORS = dict(zip(C.CLASS_ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
PRIMARY = "#257de0"
ACCENT = "#f47230"
NEUTRAL = "#8a8a8a"


def apply_style():
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 11,
        "grid.color": "#e6e6e6", "axes.edgecolor": "#bbbbbb", "legend.frameon": False,
        "font.family": "DejaVu Sans",
    })


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
