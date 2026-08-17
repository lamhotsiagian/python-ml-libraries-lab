"""Chapter 4 lab tests."""

import numpy as np
import pandas as pd

from labs.chapter_04_seaborn.eda import (
    build_report,
    check_simpson,
    find_redundant_pairs,
)


def test_finds_redundant_pair():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(200)
    df = pd.DataFrame({"a": a, "b": a * 2 + 1e-9, "c": rng.standard_normal(200)})
    pairs = find_redundant_pairs(df, threshold=0.9)
    assert [(p[0], p[1]) for p in pairs] == [("a", "b")]


def test_no_redundant_pairs_when_columns_are_independent():
    rng = np.random.default_rng(9)
    df = pd.DataFrame(rng.standard_normal((300, 3)), columns=list("abc"))
    assert find_redundant_pairs(df, threshold=0.9) == []


def _paradox_frame() -> pd.DataFrame:
    """Three groups sloping +0.5 internally whose centres slope downward."""
    rng = np.random.default_rng(1)
    frames = []
    for i, (cx, cy) in enumerate([(0, 10), (5, 6), (10, 2)]):
        x = rng.normal(cx, 1.0, 100)
        y = cy + 0.5 * (x - cx) + rng.normal(0, 0.3, 100)
        frames.append(pd.DataFrame({"x": x, "y": y, "g": f"g{i}"}))
    return pd.concat(frames, ignore_index=True)


def test_detects_a_constructed_simpson_reversal():
    message = check_simpson(_paradox_frame(), "x", "y", "g")
    assert message is not None and "Condition on g" in message


def test_no_warning_when_signs_agree():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(300)
    df = pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(0, 0.5, 300),
            "g": rng.choice(["a", "b"], 300),
        }
    )
    assert check_simpson(df, "x", "y", "g") is None


def test_build_report_surfaces_the_paradox():
    report = build_report(_paradox_frame(), group="g")
    assert report.shape == (300, 3)
    assert len(report.paradox_warnings) == 1
    assert "pooled r" in report.paradox_warnings[0]


def test_build_report_counts_missing_values():
    df = _paradox_frame()
    df.loc[:9, "x"] = np.nan
    report = build_report(df, group="g")
    assert int(report.missing["x"]) == 10
