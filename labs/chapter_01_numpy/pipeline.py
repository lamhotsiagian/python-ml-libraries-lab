"""Vectorised numerical primitives for a tabular ML pipeline.

Chapter 1 lab. Three pieces that sit under every tabular model: a standardiser
that learns its statistics from training data only, a pairwise squared-distance
kernel with no Python loop, and a ridge solver that solves a linear system
instead of inverting a matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Standardizer:
    """Zero-mean, unit-variance scaling with train-time statistics."""

    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Standardizer":
        if X.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got shape {X.shape}")
        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        # A constant column has zero variance; dividing by it yields NaN.
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(mean, scale)

    def transform(self, X: np.ndarray) -> np.ndarray:
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"expected {self.mean_.shape[0]} columns, got {X.shape[1]}"
            )
        return (X - self.mean_) / self.scale_


def pairwise_sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances via ||a||^2 - 2 a.b + ||b||^2.

    The expanded identity turns an O(n m d) triple loop into three BLAS calls.
    It suffers catastrophic cancellation for near-identical points, so callers
    should clamp with np.maximum(D, 0.0) before taking a square root.
    """
    return (A * A).sum(1)[:, None] - 2 * A @ B.T + (B * B).sum(1)[None, :]


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Solve (X'X + alpha I) w = X'y without forming an explicit inverse."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    gram = X.T @ X + alpha * np.eye(X.shape[1])
    return np.linalg.solve(gram, X.T @ y)
