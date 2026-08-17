"""Chapter 2 lab tests."""

import pandas as pd
import pytest

from labs.chapter_02_pandas.pipeline import clean, engineer, validate


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": pd.array([1, 1, 2], dtype="int32"),
            "customer_id": pd.array(["C1", "C1", "C2"], dtype="string"),
            "order_ts": pd.to_datetime(
                ["2024-01-01 20:00", "2024-01-01 20:00", "2024-01-02 08:00"]
            ),
            "country": pd.Categorical([" id", "ID", "SG"]),
            "units": pd.array([2, 2, None], dtype="Float64"),
            "unit_price": [10.0, 10.0, 20.0],
            "discount_pct": pd.array([None, None, 10], dtype="Float64"),
        }
    )


def test_clean_removes_key_duplicates_and_normalises_country():
    out = clean(_raw())
    assert len(out) == 2
    assert set(out["country"].astype("string")) == {"ID", "SG"}


def test_missing_discount_becomes_zero_and_units_flagged():
    out = clean(_raw())
    # A missing discount is a known zero; a present one is left alone.
    assert out.loc[out["order_id"] == 1, "discount_pct"].item() == 0
    assert out.loc[out["order_id"] == 2, "discount_pct"].item() == 10
    # A missing unit count is imputed to the median AND flagged.
    assert bool(out.loc[out["order_id"] == 2, "units_imputed"].item()) is True
    assert out["discount_pct"].notna().all()


def test_clean_resets_the_index():
    out = clean(_raw())
    assert list(out.index) == list(range(len(out)))


def test_validate_passes_on_clean_frame():
    out = clean(_raw()).assign(net=[20.0, 18.0])
    assert (
        validate(
            out, required=["order_id", "net"], key=["order_id"], non_negative=["net"]
        )
        == []
    )


def test_validate_reports_negative_values():
    out = clean(_raw()).assign(net=[-1.0, 18.0])
    problems = validate(
        out, required=["order_id", "net"], key=["order_id"], non_negative=["net"]
    )
    assert problems == ["1 negative values in net"]


def test_validate_reports_missing_required_column():
    out = clean(_raw())
    problems = validate(
        out, required=["order_id", "net"], key=["order_id"], non_negative=[]
    )
    assert problems == ["missing columns: ['net']"]


def test_validate_reports_duplicate_key():
    out = clean(_raw()).assign(net=[20.0, 18.0])
    doubled = pd.concat([out, out.head(1)], ignore_index=True)
    problems = validate(
        doubled, required=["order_id"], key=["order_id"], non_negative=[]
    )
    assert problems == ["1 duplicate rows on key ['order_id']"]


def _customers(duplicate_key: bool = False) -> pd.DataFrame:
    ids = ["C1", "C1"] if duplicate_key else ["C1", "C2"]
    return pd.DataFrame(
        {
            "customer_id": pd.array(ids, dtype="string"),
            "signup_date": pd.to_datetime(["2023-01-01", "2023-01-02"]),
        }
    )


def test_engineer_computes_net_from_units_price_and_discount():
    out = engineer(clean(_raw()), _customers())
    row = out.loc[out["order_id"] == 2].iloc[0]
    # units imputed to the median (2), price 20.0, 10% off -> 36.0
    assert row["gross"] == pytest.approx(40.0)
    assert row["net"] == pytest.approx(36.0)


def test_engineer_flags_evening_orders():
    out = engineer(clean(_raw()), _customers())
    assert bool(out.loc[out["order_id"] == 1, "is_evening"].item()) is True
    assert bool(out.loc[out["order_id"] == 2, "is_evening"].item()) is False


def test_engineer_rejects_a_fan_out_join():
    """A duplicated dimension key is what silently doubles revenue numbers."""
    with pytest.raises(pd.errors.MergeError):
        engineer(clean(_raw()), _customers(duplicate_key=True))
