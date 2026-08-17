"""Chapter 3 lab runner: python -m labs.chapter_03_matplotlib.run"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")                       # headless: no display needed

import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from labs.chapter_03_matplotlib.learning_curve import plot_learning_curve


def main() -> None:
    os.makedirs("figures", exist_ok=True)
    data = load_wine(as_frame=True)
    X, y = data.frame.drop(columns="target"), data.frame["target"]

    model = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=5000, C=0.05)
    )
    ax, sizes, train_mean, val_mean = plot_learning_curve(model, X, y)
    ax.set_ylim(0.70, 1.02)
    ax.set_title("Learning curve, logistic regression (C = 0.05), 5-fold CV")
    ax.figure.savefig("figures/ch03_learning_curve.pdf", bbox_inches="tight")
    plt.close(ax.figure)                    # release the figure

    print("train sizes:", sizes.tolist())
    print("train mean :", train_mean.round(4).tolist())
    print("val   mean :", val_mean.round(4).tolist())
    print("final gap  :", round(float(train_mean[-1] - val_mean[-1]), 4))


if __name__ == "__main__":
    main()
