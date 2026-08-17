"""Chapter 5 lab tests."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from labs.chapter_05_sklearn.pipeline import (
    CATEGORICAL,
    NUMERIC,
    build_preprocessor,
    build_search,
    run,
)


def _frame(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    species = rng.choice(["Adelie", "Gentoo"], n)
    mass = np.where(species == "Gentoo", 5000, 3700) + rng.normal(0, 300, n)
    return pd.DataFrame(
        {
            "bill_length_mm": rng.normal(44, 5, n),
            "bill_depth_mm": rng.normal(17, 2, n),
            "flipper_length_mm": rng.normal(200, 14, n),
            "body_mass_g": mass,
            "species": species,
            "island": rng.choice(["Biscoe", "Dream"], n),
            "sex": np.where(mass > 4200, "Male", "Female"),
        }
    )


def test_preprocessor_output_width_and_names():
    pre = build_preprocessor().fit(_frame()[NUMERIC + CATEGORICAL])
    names = list(pre.get_feature_names_out())
    # 4 numeric + 2 categoricals with 2 levels each, first level dropped
    assert len(names) == 4 + 1 + 1
    assert names[0] == "num__bill_length_mm"


def test_unknown_category_at_inference_does_not_raise():
    train = _frame()
    pre = build_preprocessor().fit(train[NUMERIC + CATEGORICAL])
    unseen = train.head(1).copy()
    unseen.loc[:, "island"] = "Torgersen"        # never seen in training
    assert pre.transform(unseen[NUMERIC + CATEGORICAL]).shape[0] == 1


def test_missing_numeric_value_is_imputed_not_dropped():
    train = _frame()
    pre = build_preprocessor().fit(train[NUMERIC + CATEGORICAL])
    with_nan = train.head(1).copy()
    with_nan.loc[:, "body_mass_g"] = np.nan
    out = pre.transform(with_nan[NUMERIC + CATEGORICAL])
    assert out.shape[0] == 1 and np.isfinite(out).all()


def test_pipeline_is_a_single_serialisable_object(tmp_path):
    import joblib

    model, _ = run(_frame(), cv=3)
    assert isinstance(model, Pipeline)
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    reloaded = joblib.load(path)

    sample = _frame().head(5)[NUMERIC + CATEGORICAL]
    np.testing.assert_allclose(
        reloaded.predict_proba(sample), model.predict_proba(sample)
    )


def test_no_leakage_the_scaler_is_fitted_inside_the_search():
    frame = _frame()
    search = build_search(cv=3)
    search.fit(
        frame[NUMERIC + CATEGORICAL], (frame["sex"] == "Male").astype(int)
    )
    numeric = search.best_estimator_.named_steps["pre"].named_transformers_["num"]
    assert np.isfinite(numeric.named_steps["scale"].mean_).all()


def test_model_beats_the_majority_class_baseline():
    _, evaluation = run(_frame(n=300, seed=1), cv=3)
    assert evaluation.test_auc > 0.7


def test_cv_and_test_scores_are_both_reported():
    _, evaluation = run(_frame(n=200, seed=2), cv=3)
    assert 0.0 <= evaluation.cv_auc <= 1.0
    assert 0.0 <= evaluation.test_auc <= 1.0
    assert "Female" in evaluation.report and "Male" in evaluation.report
