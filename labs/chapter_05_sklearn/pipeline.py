"""End-to-end classification pipeline: raw frame to evaluated model.

Chapter 5 lab. Every fitted step lives inside the Pipeline, which is what makes
the cross-validated score honest and what makes the saved artefact a complete
model rather than half of one.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
CATEGORICAL = ["species", "island"]
RANDOM_STATE = 42


def build_preprocessor() -> ColumnTransformer:
    """Impute and scale numerics; impute and one-hot encode categoricals."""
    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # handle_unknown keeps inference alive when a new category appears.
            ("encode", OneHotEncoder(handle_unknown="ignore", drop="first")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)]
    )


def build_search(cv: int = 5) -> GridSearchCV:
    """Tune the model AND the preprocessing, honestly, inside cross-validation."""
    pipe = Pipeline(
        [
            ("pre", build_preprocessor()),
            ("model", LogisticRegression(max_iter=5000)),
        ]
    )
    return GridSearchCV(
        pipe,
        param_grid={
            "model__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "pre__num__impute__strategy": ["median", "mean"],
        },
        scoring="roc_auc",
        cv=cv,
        refit=True,
        n_jobs=-1,
    )


@dataclass
class Evaluation:
    cv_auc: float
    test_auc: float
    report: str


def run(frame: pd.DataFrame, cv: int = 5) -> tuple[Pipeline, Evaluation]:
    """Split, tune, refit, and evaluate exactly once on the held-out set."""
    frame = frame.dropna(subset=["sex"])
    X = frame[NUMERIC + CATEGORICAL]
    y = (frame["sex"] == "Male").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    search = build_search(cv=cv).fit(X_train, y_train)
    model = search.best_estimator_

    proba = model.predict_proba(X_test)[:, 1]
    evaluation = Evaluation(
        cv_auc=float(search.best_score_),
        test_auc=float(roc_auc_score(y_test, proba)),
        report=classification_report(
            y_test,
            (proba >= 0.5).astype(int),
            target_names=["Female", "Male"],
            digits=3,
        ),
    )
    return model, evaluation
