"""A reusable, opinionated EDA report for a tabular dataset.

Chapter 4 lab. The automated part produces a shortlist: redundant feature pairs
and Simpson's paradox warnings. The conclusions stay a human job.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class EdaReport:
    shape: tuple[int, int]
    missing: pd.Series
    numeric_summary: pd.DataFrame
    redundant_pairs: list[tuple[str, str, float]]
    paradox_warnings: list[str]


def find_redundant_pairs(
    df: pd.DataFrame, threshold: float = 0.9
) -> list[tuple[str, str, float]]:
    """Return numeric column pairs whose absolute correlation exceeds threshold."""
    corr = df.select_dtypes("number").corr().abs()
    pairs: list[tuple[str, str, float]] = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if corr.loc[a, b] >= threshold:
                pairs.append((a, b, float(corr.loc[a, b])))
    return sorted(pairs, key=lambda t: -t[2])


def check_simpson(
    df: pd.DataFrame, x: str, y: str, group: str, min_group: int = 20
) -> str | None:
    """Warn when the pooled correlation sign disagrees with every group's.

    This is the mechanical part of the conditional pass: it cannot tell you
    which variable to condition on, but given a candidate it will tell you
    whether the pooled relationship survives.
    """
    pooled = stats.pearsonr(df[x], df[y]).statistic
    signs = []
    for _, sub in df.groupby(group, observed=True):
        if len(sub) >= min_group:
            signs.append(np.sign(stats.pearsonr(sub[x], sub[y]).statistic))
    if signs and all(s == signs[0] for s in signs) and np.sign(pooled) != signs[0]:
        return (
            f"{x} vs {y}: pooled r = {pooled:+.3f} but every {group} "
            f"group has the opposite sign. Condition on {group}."
        )
    return None


def build_report(df: pd.DataFrame, group: str) -> EdaReport:
    """Run the mechanical checks over every numeric pair."""
    clean = df.dropna()
    numeric = clean.select_dtypes("number")
    warnings: list[str] = []
    cols = list(numeric.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            message = check_simpson(clean, a, b, group)
            if message:
                warnings.append(message)
    return EdaReport(
        shape=df.shape,
        missing=df.isna().sum(),
        numeric_summary=numeric.describe().T,
        redundant_pairs=find_redundant_pairs(df),
        paradox_warnings=warnings,
    )
