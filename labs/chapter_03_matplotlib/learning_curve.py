"""Plot a learning curve with mean and standard deviation bands.

Chapter 3 lab. The helper takes an optional `ax` and returns it, which is what
makes it composable into a report grid and testable without comparing pixels.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import learning_curve

BRONZE, DEEP, ROSE, TEAL = "#9C6239", "#6B3F22", "#9A5A5E", "#4E7C6B"


def plot_learning_curve(
    estimator,
    X,
    y,
    *,
    ax=None,
    cv: int = 5,
    scoring: str = "accuracy",
    random_state: int = 0,
):
    """Draw train and validation scores against training set size.

    Returns (ax, sizes, train_mean, val_mean) so the caller can annotate the
    axes further or assert on the numbers.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 3.2), constrained_layout=True)

    sizes, train_scores, val_scores = learning_curve(
        estimator,
        X,
        y,
        train_sizes=np.linspace(0.15, 1.0, 8),
        cv=cv,
        scoring=scoring,
        shuffle=True,
        random_state=random_state,
    )
    tr_m, tr_s = train_scores.mean(axis=1), train_scores.std(axis=1)
    va_m, va_s = val_scores.mean(axis=1), val_scores.std(axis=1)

    ax.plot(sizes, tr_m, "o-", color=BRONZE, lw=1.8, ms=4, label="training")
    ax.fill_between(sizes, tr_m - tr_s, tr_m + tr_s, color=BRONZE, alpha=0.16)
    ax.plot(sizes, va_m, "s--", color=TEAL, lw=1.8, ms=4, label="validation")
    ax.fill_between(sizes, va_m - va_s, va_m + va_s, color=TEAL, alpha=0.16)

    ax.set_xlabel("training samples")
    ax.set_ylabel(scoring)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right")
    ax.annotate(
        f"final gap = {tr_m[-1] - va_m[-1]:.3f}",
        xy=(sizes[-1], va_m[-1]),
        xytext=(sizes[len(sizes) // 2], 0.78),
        arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.0),
        color=ROSE,
        fontsize=8,
    )
    return ax, sizes, tr_m, va_m
