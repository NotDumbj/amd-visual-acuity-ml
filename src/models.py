"""Candidate classifiers, their search spaces and the scoring set."""
from __future__ import annotations

from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, make_scorer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config as C
from .data_utils import build_preprocessor

RS = C.RANDOM_STATE

qwk_scorer = make_scorer(cohen_kappa_score, weights="quadratic")

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted",
    "qwk": qwk_scorer,
    "roc_auc_ovr": "roc_auc_ovr",
}
PRIMARY_METRIC = "f1_macro"


def _pipe(clf, scale=True):
    return Pipeline([("prep", build_preprocessor(scale=scale)), ("clf", clf)])


# name -> (display name, factory, complexity rank (1 = simplest/most interpretable), needs sample_weight,
#          has predict_proba)
def candidate_models():
    return {
        "dummy": ("Majority-class baseline", lambda: _pipe(DummyClassifier(strategy="most_frequent")), 0, False, True),
        "logreg": ("Logistic Regression", lambda: _pipe(LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000, random_state=RS)), 1, False, True),
        "dtree": ("Decision Tree", lambda: _pipe(DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=20, class_weight="balanced", random_state=RS), scale=False), 2, False, True),
        "knn": ("K-Nearest Neighbours", lambda: _pipe(KNeighborsClassifier(
            n_neighbors=25, weights="distance", n_jobs=-1)), 3, False, True),
        "svm_rbf": ("SVM (RBF, Nystroem approx.)", lambda: _pipe(Pipeline([
            ("rbf", Nystroem(kernel="rbf", gamma=0.1, n_components=300, random_state=RS)),
            ("svc", LinearSVC(C=1.0, dual=False, class_weight="balanced", random_state=RS, max_iter=2000))])), 4, False, False),
        "rf": ("Random Forest", lambda: _pipe(RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, max_features="sqrt", class_weight="balanced_subsample",
            n_jobs=-1, random_state=RS), scale=False), 5, False, True),
        "hgb": ("Hist. Gradient Boosting", lambda: _pipe(HistGradientBoostingClassifier(
            class_weight="balanced", early_stopping=False, random_state=RS), scale=False), 5, False, True),
        "xgb": ("XGBoost", lambda: _pipe(XGBClassifier(
            n_estimators=400, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", objective="multi:softprob", eval_metric="mlogloss",
            n_jobs=4, random_state=RS), scale=False), 6, True, True),
    }


SEARCH_SPACES = {
    "logreg": {"clf__C": loguniform(1e-3, 1e2)},
    "dtree": {"clf__max_depth": randint(4, 25), "clf__min_samples_leaf": randint(5, 200),
              "clf__criterion": ["gini", "entropy"]},
    "knn": {"clf__n_neighbors": randint(5, 150), "clf__weights": ["uniform", "distance"]},
    "svm_rbf": {"clf__rbf__gamma": loguniform(1e-2, 1.0), "clf__svc__C": loguniform(1e-2, 1e1)},
    "rf": {"clf__n_estimators": randint(150, 400), "clf__max_depth": [None, 12, 18, 25],
           "clf__min_samples_leaf": randint(1, 40), "clf__max_features": ["sqrt", 0.5, 0.8]},
    "hgb": {"clf__learning_rate": loguniform(0.02, 0.3), "clf__max_iter": randint(100, 400),
            "clf__max_leaf_nodes": randint(15, 127), "clf__min_samples_leaf": randint(20, 300),
            "clf__l2_regularization": loguniform(1e-3, 10.0), "clf__max_features": uniform(0.5, 0.5)},
    "xgb": {"clf__n_estimators": randint(150, 500), "clf__learning_rate": loguniform(0.02, 0.3),
            "clf__max_depth": randint(3, 10), "clf__min_child_weight": loguniform(1, 50),
            "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.5, 0.5),
            "clf__reg_lambda": loguniform(0.1, 20.0)},
}
SEARCH_ITERS = {"logreg": 10, "dtree": 15, "knn": 8, "svm_rbf": 6, "rf": 8, "hgb": 15, "xgb": 15}
