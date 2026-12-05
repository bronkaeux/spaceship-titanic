"""Data loading, cleaning and feature engineering for the Spaceship Titanic data.

The rules come from the exploratory analysis in ``notebooks/01_eda.ipynb``.

Two kinds of steps are kept apart:

* ``engineer_features`` applies fixed, rule-based logic (splitting ``Cabin`` and
  ``PassengerId``, filling a passenger's home planet from their travel group, and
  so on). It never looks at the target, so it is run once on train and test together.
* Everything learned from data statistics (medians, most frequent values, one-hot
  categories, scaling) sits inside a scikit-learn pipeline built by
  ``make_preprocessor``, so it is fitted on the training folds only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TARGET = "Transported"

SPEND_COLUMNS = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
CATEGORICAL = ["HomePlanet", "Destination", "Deck", "Side", "AgeGroup"]
BINARY = ["CryoSleep", "VIP", "NoSpend", "Solo"]
NUMERIC = ["Age", "CabinNum", "GroupSize", "FamilySize", "TotalSpend"] + SPEND_COLUMNS
# Columns that get a log1p transform: spending is heavily right-skewed with many zeros.
LOG_COLUMNS = SPEND_COLUMNS + ["TotalSpend"]
FEATURES = NUMERIC + BINARY + CATEGORICAL


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the Kaggle train and test tables."""
    return pd.read_csv(raw_dir / "train.csv"), pd.read_csv(raw_dir / "test.csv")


def _fill_from_group(df: pd.DataFrame, column: str, key: str) -> pd.Series:
    """Fill missing values with the value shared by the rest of the passenger's group/family."""
    known = df.dropna(subset=[column]).groupby(key)[column].agg(lambda s: s.mode().iloc[0])
    return df[column].fillna(df[key].map(known))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Split compound columns, apply rule-based fills and add new features.

    Expects train and test concatenated, because group and family sizes are
    counted across both. The target column is never used.
    """
    df = df.copy()

    # PassengerId is "gggg_pp": gggg is the travel group (often a family).
    df["Group"] = df["PassengerId"].str.split("_").str[0].astype(int)
    df["GroupSize"] = df.groupby("Group")["PassengerId"].transform("count")
    df["Solo"] = (df["GroupSize"] == 1).astype(float)

    # Cabin is "deck/num/side".
    cabin = df["Cabin"].str.split("/", expand=True)
    df["Deck"], df["CabinNum"], df["Side"] = cabin[0], cabin[1].astype(float), cabin[2]

    df["Surname"] = df["Name"].str.split().str[-1]
    df["FamilySize"] = df.groupby("Surname")["PassengerId"].transform("count")

    # Everyone in a group comes from the same planet (checked in the EDA), and
    # usually a family shares a cabin deck and side as well.
    df["HomePlanet"] = _fill_from_group(df, "HomePlanet", "Group")
    df["HomePlanet"] = _fill_from_group(df, "HomePlanet", "Surname")
    for col in ["Deck", "Side"]:
        df[col] = _fill_from_group(df, col, "Group")

    # Passengers in cryosleep are confined to their cabins and spend nothing,
    # so missing spending of a sleeping passenger is 0, and a passenger who
    # spent something cannot have been asleep.
    asleep = df["CryoSleep"] == True  # noqa: E712 - column holds True/False/NaN
    df.loc[asleep, SPEND_COLUMNS] = df.loc[asleep, SPEND_COLUMNS].fillna(0)
    spent = df[SPEND_COLUMNS].sum(axis=1, min_count=1)
    df.loc[df["CryoSleep"].isna() & (spent > 0), "CryoSleep"] = False
    df.loc[df["CryoSleep"].isna() & (spent == 0), "CryoSleep"] = True
    # Children under 13 never spend money.
    df.loc[df["Age"] < 13, SPEND_COLUMNS] = df.loc[df["Age"] < 13, SPEND_COLUMNS].fillna(0)

    df["TotalSpend"] = df[SPEND_COLUMNS].sum(axis=1)  # NaN counted as 0
    df["NoSpend"] = (df["TotalSpend"] == 0).astype(float)
    df["AgeGroup"] = pd.cut(
        df["Age"], bins=[-1, 12, 17, 25, 40, 60, 200],
        labels=["0-12", "13-17", "18-25", "26-40", "41-60", "60+"],
    ).astype(object)

    for col in ["CryoSleep", "VIP"]:
        df[col] = df[col].map({True: 1.0, False: 0.0})
    return df


def make_dataset(raw_dir: Path = RAW_DIR):
    """Return ``X, y, groups, X_test, test_ids``.

    ``groups`` is the travel group of each training passenger; cross-validation
    keeps a group inside one fold, because group members usually share the outcome.
    """
    train, test = load_raw(raw_dir)
    full = engineer_features(pd.concat([train, test], ignore_index=True))
    tr, te = full.iloc[: len(train)], full.iloc[len(train):]
    X = tr[FEATURES].reset_index(drop=True)
    y = train[TARGET].astype(int).reset_index(drop=True)
    groups = tr["Group"].reset_index(drop=True)
    return X, y, groups, te[FEATURES].reset_index(drop=True), test["PassengerId"]


def make_preprocessor(scale: bool) -> ColumnTransformer:
    """Imputation + log transform (+ scaling) for numbers, one-hot for categories.

    ``scale=True`` is for distance-based and linear models (KNN, SVC, logistic
    regression); tree models do not need it.
    """
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
    num_steps = [SimpleImputer(strategy="median")]
    log_steps = [SimpleImputer(strategy="median"), log]
    if scale:
        num_steps.append(StandardScaler())
        log_steps.append(StandardScaler())
    plain_numeric = [c for c in NUMERIC if c not in LOG_COLUMNS]
    return ColumnTransformer(
        [
            ("num", make_pipeline(*num_steps), plain_numeric),
            ("log", make_pipeline(*log_steps), LOG_COLUMNS),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
