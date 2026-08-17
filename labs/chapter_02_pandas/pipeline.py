"""Raw orders to a model-ready feature frame, with a quality gate.

Chapter 2 lab. The four stages are deliberately separate functions so each one
can be unit tested with a small hand-built frame, and so the quality gate can be
called independently at any pipeline boundary.
"""

from __future__ import annotations

import pandas as pd

DTYPES = {
    "order_id": "int32",
    "customer_id": "string",
    "country": "category",
    "channel": "category",
    "category": "category",
    "units": "Float64",
    "unit_price": "float64",
    "discount_pct": "Float64",
}


def load_orders(path: str) -> pd.DataFrame:
    """Read with a declared schema rather than trusting dtype inference."""
    return pd.read_csv(path, dtype=DTYPES, parse_dates=["order_ts"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate, normalise categories, and resolve missing values."""
    out = df.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
    out["country"] = (
        out["country"].astype("string").str.strip().str.upper().astype("category")
    )
    out["discount_pct"] = out["discount_pct"].fillna(0.0)   # absent means none
    out["units_imputed"] = out["units"].isna()              # keep the signal
    out["units"] = out["units"].fillna(out["units"].median())
    return out


def engineer(df: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """Add monetary, temporal, and customer features."""
    out = df.copy()
    out["gross"] = out["units"].astype("float64") * out["unit_price"]
    out["net"] = out["gross"] * (1 - out["discount_pct"].astype("float64") / 100)
    out["order_hour"] = out["order_ts"].dt.hour
    out["is_evening"] = out["order_hour"].between(18, 23)

    out = out.merge(customers, on="customer_id", how="left", validate="many_to_one")
    if len(out) != len(df):
        raise AssertionError(f"join changed row count: {len(df)} -> {len(out)}")
    out["tenure_days"] = (out["order_ts"] - out["signup_date"]).dt.days
    return out


def validate(
    df: pd.DataFrame,
    *,
    required: list[str],
    key: list[str],
    non_negative: list[str],
) -> list[str]:
    """Return a list of contract violations. An empty list means it passes.

    Accumulating into a list rather than raising on the first problem means one
    run reports every violation, so an operator fixing an upstream extract does
    not have to rerun the pipeline once per defect.
    """
    problems: list[str] = []

    missing_cols = sorted(set(required) - set(df.columns))
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")

    duplicates = int(df.duplicated(subset=key).sum())
    if duplicates:
        problems.append(f"{duplicates} duplicate rows on key {key}")

    for col in non_negative:
        if col not in df.columns:
            continue
        bad = int((df[col].astype("float64") < 0).sum())
        if bad:
            problems.append(f"{bad} negative values in {col}")

    null_rate = df.isna().mean()
    for col, rate in null_rate[null_rate > 0].items():
        problems.append(f"{col} is {rate:.1%} null")

    return problems
