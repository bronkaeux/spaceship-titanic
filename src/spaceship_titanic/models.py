"""Candidate classifiers, each wrapped in the same preprocessing pipeline, and the CV helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .preprocessing import make_preprocessor

SEED = 42


def get_models() -> dict[str, object]:
    """Return named pipelines. Hyperparameters are modest, hand-tuned values."""
    scaled = make_preprocessor(scale=True)
    trees = make_preprocessor(scale=False)
    return {
        "LogisticRegression": make_pipeline(clone(scaled), LogisticRegression(C=0.5, max_iter=2000)),
        "KNN": make_pipeline(clone(scaled), KNeighborsClassifier(n_neighbors=25, weights="distance")),
        "SVC": make_pipeline(clone(scaled), CalibratedClassifierCV(SVC(C=1.0), ensemble=False)),
        "DecisionTree": make_pipeline(
            clone(trees), DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, random_state=SEED)
        ),
        "RandomForest": make_pipeline(
            clone(trees),
            RandomForestClassifier(
                n_estimators=500, max_depth=12, min_samples_leaf=2, n_jobs=-1, random_state=SEED
            ),
        ),
        "AdaBoost": make_pipeline(clone(trees), AdaBoostClassifier(n_estimators=300, random_state=SEED)),
        "GradientBoosting": make_pipeline(
            clone(trees),
            GradientBoostingClassifier(
                n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=SEED
            ),
        ),
        "XGBoost": make_pipeline(
            clone(trees),
            XGBClassifier(
                n_estimators=600, learning_rate=0.03, max_depth=5, subsample=0.8,
                colsample_bytree=0.7, random_state=SEED, n_jobs=-1,
            ),
        ),
        "LightGBM": make_pipeline(
            clone(trees),
            LGBMClassifier(
                n_estimators=600, learning_rate=0.03, num_leaves=24, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, random_state=SEED, verbose=-1,
            ),
        ),
        "CatBoost": make_pipeline(
            clone(trees),
            CatBoostClassifier(
                iterations=1500, learning_rate=0.03, depth=6,
                random_seed=SEED, verbose=False, allow_writing_files=False,
            ),
        ),
    }


class AveragingEnsemble(BaseEstimator, ClassifierMixin):
    """Soft voting: averages the predicted probabilities of several pipelines."""

    def __init__(self, models: dict[str, object]):
        self.models = models

    def fit(self, X, y):
        self.fitted_ = {name: clone(m).fit(X, y) for name, m in self.models.items()}
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.fitted_.values()], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def cv_folds() -> StratifiedGroupKFold:
    """5 folds that keep each travel group together and balance the target."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)


def accuracy(y_true, proba) -> float:
    return float(np.mean(np.asarray(y_true) == (np.asarray(proba) >= 0.5)))


def evaluate(models: dict[str, object], X: pd.DataFrame, y: pd.Series, groups: pd.Series):
    """Out-of-fold probabilities for every model on the same 5 folds.

    Returns a results table (accuracy, mean and std over folds) and the
    out-of-fold probabilities, so ensembles can be scored without refitting.
    """
    folds = list(cv_folds().split(X, y, groups))
    oof = pd.DataFrame(index=y.index)
    rows = []
    for name, model in models.items():
        oof[name] = cross_val_predict(model, X, y, cv=folds, method="predict_proba")[:, 1]
        per_fold = [accuracy(y.iloc[val], oof[name].iloc[val]) for _, val in folds]
        rows.append({"model": name, "cv_accuracy": np.mean(per_fold), "cv_std": np.std(per_fold)})
        print(f"{name:20s} {np.mean(per_fold):.4f} ± {np.std(per_fold):.4f}", flush=True)
    results = pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False).reset_index(drop=True)
    return results, oof
