"""Analyse a two-arm experiment and compute the sample size for the next one.

Chapter 6 lab. `significant` is defined as "the confidence interval excludes
zero" rather than "p < 0.05", which forces the interval into the conversation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class AbResult:
    n: tuple[int, int]
    means: tuple[float, float]
    t_statistic: float
    p_value: float
    ci_95: tuple[float, float]
    cohens_d: float

    @property
    def significant(self) -> bool:
        """Significant means the interval excludes zero, not p < 0.05 by ritual."""
        return self.ci_95[0] > 0 or self.ci_95[1] < 0


def analyse_ab(
    control: np.ndarray, treatment: np.ndarray, alpha: float = 0.05
) -> AbResult:
    """Welch's t-test with an effect size and a confidence interval."""
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("each arm needs at least two observations")

    result = stats.ttest_ind(treatment, control, equal_var=False)
    interval = result.confidence_interval(1 - alpha)
    pooled_sd = np.sqrt((np.var(control, ddof=1) + np.var(treatment, ddof=1)) / 2)

    return AbResult(
        n=(len(control), len(treatment)),
        means=(float(np.mean(control)), float(np.mean(treatment))),
        t_statistic=float(result.statistic),
        p_value=float(result.pvalue),
        ci_95=(float(interval.low), float(interval.high)),
        cohens_d=float((np.mean(treatment) - np.mean(control)) / pooled_sd),
    )


def samples_per_arm(
    effect: float, sd: float, power: float = 0.8, alpha: float = 0.05
) -> int:
    """Sample size per arm for a two-sided two-sample test."""
    if effect <= 0 or sd <= 0:
        raise ValueError("effect and sd must be positive")
    z_alpha = stats.norm.isf(alpha / 2)
    z_beta = stats.norm.isf(1 - power)
    return int(np.ceil(2 * ((z_alpha + z_beta) * sd / effect) ** 2))
