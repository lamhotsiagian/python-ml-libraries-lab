"""Chapter 1 lab runner: python -m labs.chapter_01_numpy.run_pipeline"""

from __future__ import annotations

import numpy as np

from labs.chapter_01_numpy.pipeline import (
    Standardizer,
    pairwise_sq_dists,
    ridge_fit,
)


def main() -> None:
    rng = np.random.default_rng(11)
    X_raw = rng.normal(
        loc=[10.0, 0.5, 100.0], scale=[2.0, 0.1, 25.0], size=(1000, 3)
    )
    X_raw[:, 2] += 5.0 * X_raw[:, 0]      # feature 3 depends on feature 1

    scaler = Standardizer.fit(X_raw)
    Z = scaler.transform(X_raw)
    print("raw  mean/std :", X_raw.mean(0).round(3), X_raw.std(0).round(3))
    print("std  mean/std :", Z.mean(0).round(12), Z.std(0).round(6))

    D = np.maximum(pairwise_sq_dists(Z[:5], Z[:8]), 0.0)   # clamp tiny negatives
    naive = np.array([[np.sum((q - z) ** 2) for z in Z[:8]] for q in Z[:5]])
    print("matches naive loop:", np.allclose(D, naive))

    w_true = np.array([1.5, -2.0, 0.7])
    y = Z @ w_true + rng.normal(scale=0.2, size=Z.shape[0])
    for alpha in (0.0, 1.0, 100.0):
        w = ridge_fit(Z, y, alpha)
        rmse = float(np.sqrt(np.mean((Z @ w - y) ** 2)))
        print(f"alpha={alpha:6.1f}  w={np.round(w, 4)}  train RMSE={rmse:.4f}")


if __name__ == "__main__":
    main()
