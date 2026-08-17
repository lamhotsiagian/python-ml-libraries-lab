"""Chapter 3 lab tests.

The assertions read data back out of the artists rather than comparing pixels:
fast, stable across Matplotlib versions, and they catch the failures that
matter, which are wrong data and missing labels.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.dummy import DummyClassifier

from labs.chapter_03_matplotlib.learning_curve import plot_learning_curve


def test_returns_two_lines_with_labels():
    X, y = load_wine(return_X_y=True)
    ax, *_ = plot_learning_curve(DummyClassifier(strategy="prior"), X, y, cv=3)
    labels = [line.get_label() for line in ax.lines]
    assert labels == ["training", "validation"]
    plt.close(ax.figure)


def test_scores_are_valid_probabilities_and_sizes_increase():
    X, y = load_wine(return_X_y=True)
    ax, sizes, train_mean, val_mean = plot_learning_curve(
        DummyClassifier(strategy="prior"), X, y, cv=3
    )
    assert np.all(np.diff(sizes) > 0)
    assert np.all((train_mean >= 0) & (train_mean <= 1))
    assert np.all((val_mean >= 0) & (val_mean <= 1))
    plt.close(ax.figure)


def test_draws_into_a_supplied_axes():
    X, y = load_wine(return_X_y=True)
    fig, ax = plt.subplots()
    returned, *_ = plot_learning_curve(DummyClassifier(), X, y, ax=ax, cv=3)
    assert returned is ax                        # composable into a grid
    plt.close(fig)


def test_axis_labels_and_bands_are_present():
    X, y = load_wine(return_X_y=True)
    ax, *_ = plot_learning_curve(
        DummyClassifier(strategy="prior"), X, y, cv=3, scoring="accuracy"
    )
    assert ax.get_xlabel() == "training samples"
    assert ax.get_ylabel() == "accuracy"
    assert len(ax.collections) >= 2              # two fill_between bands
    plt.close(ax.figure)
