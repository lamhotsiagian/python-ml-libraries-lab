"""Chapter 1 lab tests.

Every assertion is a property of the mathematics rather than a hard-coded
array, so the suite keeps working when the seed or the sample size changes.
"""

import numpy as np
import pytest

from labs.chapter_01_numpy.pipeline import (
    Standardizer,
    pairwise_sq_dists,
    ridge_fit,
)


def test_standardizer_produces_unit_variance():
    rng = np.random.default_rng(0)
    X = rng.normal(loc=[5.0, -3.0], scale=[2.0, 10.0], size=(500, 2))
    Z = Standardizer.fit(X).transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z.std(axis=0), 1.0, rtol=1e-12)


def test_constant_column_does_not_produce_nan():
    X = np.column_stack([np.arange(10.0), np.ones(10)])
    Z = Standardizer.fit(X).transform(X)
    assert np.isfinite(Z).all()


def test_fit_rejects_a_1d_array():
    with pytest.raises(ValueError, match="2-D feature matrix"):
        Standardizer.fit(np.arange(10.0))


def test_transform_rejects_wrong_width():
    scaler = Standardizer.fit(np.zeros((4, 3)) + np.arange(3.0))
    with pytest.raises(ValueError, match="expected 3 columns"):
        scaler.transform(np.zeros((4, 2)))


def test_distance_matrix_invariants():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((7, 4))
    D = np.maximum(pairwise_sq_dists(A, A), 0.0)
    np.testing.assert_allclose(D, D.T, atol=1e-10)               # symmetry
    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-10)      # zero diagonal


def test_distance_matches_the_naive_double_loop():
    rng = np.random.default_rng(3)
    A, B = rng.standard_normal((5, 3)), rng.standard_normal((8, 3))
    naive = np.array([[np.sum((a - b) ** 2) for b in B] for a in A])
    np.testing.assert_allclose(pairwise_sq_dists(A, B), naive, atol=1e-10)


def test_ridge_shrinks_coefficients():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((200, 3))
    y = X @ np.array([1.0, -2.0, 0.5])
    small = np.linalg.norm(ridge_fit(X, y, 0.1))
    large = np.linalg.norm(ridge_fit(X, y, 1000.0))
    assert large < small


def test_ridge_recovers_known_coefficients_without_noise():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((500, 3))
    w_true = np.array([1.5, -2.0, 0.7])
    w_hat = ridge_fit(X, X @ w_true, alpha=1e-10)
    np.testing.assert_allclose(w_hat, w_true, atol=1e-6)


def test_ridge_rejects_negative_alpha():
    with pytest.raises(ValueError, match="non-negative"):
        ridge_fit(np.eye(3), np.ones(3), alpha=-1.0)
