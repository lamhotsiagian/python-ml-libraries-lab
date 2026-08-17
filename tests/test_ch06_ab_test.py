"""Chapter 6 lab tests."""

import numpy as np
import pytest

from labs.chapter_06_scipy.ab_test import analyse_ab, samples_per_arm


def test_no_effect_interval_contains_zero():
    rng = np.random.default_rng(0)
    a, b = rng.normal(50, 12, 2000), rng.normal(50, 12, 2000)
    result = analyse_ab(a, b)
    assert not result.significant
    assert result.ci_95[0] < 0 < result.ci_95[1]


def test_large_effect_is_detected_and_sized():
    rng = np.random.default_rng(1)
    a, b = rng.normal(50, 12, 2000), rng.normal(56, 12, 2000)
    result = analyse_ab(a, b)
    assert result.significant
    assert 0.4 < result.cohens_d < 0.6          # 6 / 12 = 0.5 in the population


def test_reports_both_arm_sizes_and_means():
    rng = np.random.default_rng(5)
    a, b = rng.normal(10, 1, 300), rng.normal(11, 1, 400)
    result = analyse_ab(a, b)
    assert result.n == (300, 400)
    assert result.means[1] > result.means[0]


def test_sample_size_scales_as_inverse_square_of_effect():
    """Halving the detectable effect should roughly quadruple n."""
    small = samples_per_arm(1.0, 10.0)
    large = samples_per_arm(2.0, 10.0)
    assert abs(small - 4 * large) <= 4


def test_empirical_power_matches_the_formula():
    """Simulate: the formula's n should give roughly 80% detection."""
    n = samples_per_arm(effect=2.0, sd=12.0, power=0.8)
    rng = np.random.default_rng(7)
    detections = sum(
        analyse_ab(rng.normal(50, 12, n), rng.normal(52, 12, n)).significant
        for _ in range(400)
    )
    assert 0.72 <= detections / 400 <= 0.88     # 80% +/- Monte Carlo error


def test_rejects_degenerate_input():
    with pytest.raises(ValueError):
        analyse_ab(np.array([1.0]), np.array([2.0, 3.0]))


def test_rejects_non_positive_effect_or_sd():
    with pytest.raises(ValueError):
        samples_per_arm(effect=0.0, sd=10.0)
    with pytest.raises(ValueError):
        samples_per_arm(effect=1.0, sd=0.0)
