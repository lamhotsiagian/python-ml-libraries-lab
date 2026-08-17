"""Chapter 2 (Pandas) -- executes every listing printed in the chapter."""
import io
import numpy as np
import pandas as pd

pd.set_option("display.width", 90)
pd.set_option("display.max_columns", 20)

def sep(t): print("\n===== " + t + " =====")

RAW_CSV = """order_id,customer_id,order_ts,country,channel,category,units,unit_price,discount_pct
1001,C001,2024-01-03 09:14:00,ID,web,electronics,2,149.90,0
1002,C002,2024-01-03 11:02:00,SG,mobile,books,1,18.50,10
1003,C001,2024-01-05 15:40:00,ID,web,books,3,12.00,
1004,C003,2024-01-06 08:05:00,MY,mobile,electronics,1,899.00,5
1005,C002,2024-01-07 19:22:00,SG,web,home,4,32.25,0
1006,C004,2024-01-08 10:10:00,id,web,home,,45.00,0
1007,C003,2024-01-09 13:33:00,MY,mobile,books,2,22.75,15
1008,C005,2024-01-10 21:47:00,SG,mobile,electronics,1,1299.00,20
1008,C005,2024-01-10 21:47:00,SG,mobile,electronics,1,1299.00,20
1009,C001,2024-01-12 07:58:00,ID,web,home,6,15.00,0
1010,C006,2024-01-14 16:20:00,TH,web,books,1,9.99,0
1011,C004,2024-01-15 12:00:00,ID,mobile,electronics,2,249.50,
1012,C007,2024-01-18 09:45:00,SG,web,home,3,88.00,25
"""

sep("1. loading with an explicit schema")
dtypes = {
    "order_id": "int32", "customer_id": "string", "country": "category",
    "channel": "category", "category": "category",
    "units": "Float64", "unit_price": "float64", "discount_pct": "Float64",
}
orders = pd.read_csv(io.StringIO(RAW_CSV), dtype=dtypes, parse_dates=["order_ts"])
print(orders.dtypes)
print(orders.shape)

sep("2. inspection")
print(orders.head(3))
print(orders.describe(include="number").round(2))
print(orders.isna().sum())

sep("3. Series vs DataFrame")
s = orders["unit_price"]
print(type(s), s.shape, s.name)
print(type(orders[["unit_price"]]), orders[["unit_price"]].shape)
print(s.index[:3])

sep("4. duplicates")
print("dupes on full row  :", orders.duplicated().sum())
print("dupes on order_id  :", orders.duplicated(subset=["order_id"]).sum())
orders = orders.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
print("rows after dedupe  :", len(orders))

sep("5. string normalisation")
print(orders["country"].value_counts(dropna=False))
orders["country"] = orders["country"].astype("string").str.strip().str.upper().astype("category")
print(orders["country"].value_counts())

sep("6. missing values")
print(orders[["units", "discount_pct"]].isna().sum())
orders["discount_pct"] = orders["discount_pct"].fillna(0.0)
median_units = orders["units"].median()
print("median units:", median_units)
orders["units_imputed"] = orders["units"].isna()
orders["units"] = orders["units"].fillna(median_units)
print(orders[["units", "discount_pct", "units_imputed"]].head(7))

sep("7. derived columns / feature engineering")
orders["gross"] = orders["units"].astype("float64") * orders["unit_price"]
orders["net"] = orders["gross"] * (1 - orders["discount_pct"].astype("float64") / 100)
orders["order_hour"] = orders["order_ts"].dt.hour
orders["order_dow"] = orders["order_ts"].dt.day_name().str[:3]
orders["is_evening"] = orders["order_hour"].between(18, 23)
print(orders[["order_id", "gross", "net", "order_hour", "order_dow", "is_evening"]])

sep("8. filtering and sorting")
big = orders.loc[orders["net"] > 200, ["order_id", "country", "category", "net"]]
print(big.sort_values("net", ascending=False))
print(orders.query("channel == 'mobile' and net > 100")[["order_id", "net"]])

sep("9. groupby and aggregation")
by_cat = orders.groupby("category", observed=True).agg(
    orders=("order_id", "count"),
    units=("units", "sum"),
    revenue=("net", "sum"),
    avg_ticket=("net", "mean"),
)
print(by_cat.round(2))
print(orders.groupby(["country", "channel"], observed=True)["net"].sum().round(2))

sep("10. transform vs agg")
orders["cat_share"] = orders["net"] / orders.groupby("category", observed=True)["net"].transform("sum")
print(orders[["order_id", "category", "net", "cat_share"]].round(4).head(8))

sep("11. customer table + merge")
customers = pd.DataFrame({
    "customer_id": pd.array(["C001", "C002", "C003", "C004", "C005", "C008"], dtype="string"),
    "signup_date": pd.to_datetime(["2023-06-01", "2023-11-15", "2023-02-20",
                                   "2024-01-02", "2022-09-30", "2024-03-01"]),
    "tier": pd.Categorical(["gold", "silver", "gold", "bronze", "gold", "silver"]),
})
merged = orders.merge(customers, on="customer_id", how="left", indicator=True, validate="many_to_one")
print(merged["_merge"].value_counts())
print(merged.loc[merged["_merge"] == "left_only", "customer_id"].unique())
print(merged.groupby("tier", observed=True)["net"].agg(["count", "sum"]).round(2))

sep("12. concat")
jan = orders.head(4)
feb = orders.tail(4).assign(order_id=lambda d: d["order_id"] + 1000)
print(pd.concat([jan, feb], ignore_index=True)[["order_id", "net"]].shape)

sep("13. pivot table")
pt = orders.pivot_table(index="country", columns="channel", values="net",
                        aggfunc="sum", fill_value=0.0, observed=True, margins=True)
print(pt.round(2))

sep("14. descriptive stats + correlation")
num = orders[["units", "unit_price", "discount_pct", "gross", "net"]].astype("float64")
print(num.describe().round(2))
print(num.corr(numeric_only=True).round(3))

sep("15. outlier detection with IQR")
q1, q3 = num["net"].quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"q1={q1:.2f} q3={q3:.2f} iqr={iqr:.2f} bounds=({lo:.2f}, {hi:.2f})")
print(orders.loc[(orders["net"] < lo) | (orders["net"] > hi), ["order_id", "net"]])

sep("16. memory: object vs category")
big = pd.DataFrame({"country": np.random.default_rng(0).choice(["ID", "SG", "MY", "TH"], 500_000)})
as_obj = big["country"].astype("object").memory_usage(deep=True)
as_cat = big["country"].astype("category").memory_usage(deep=True)
print(f"object   : {as_obj/1e6:6.2f} MB")
print(f"category : {as_cat/1e6:6.2f} MB   ({as_obj/as_cat:.1f}x smaller)")

sep("17. chained assignment / copy-on-write")
print("pandas version:", pd.__version__)
df = orders.copy()
subset = df[df["net"] > 100]
subset["flag"] = True          # under CoW this does NOT touch df
print("flag leaked into df:", "flag" in df.columns)

sep("18. LAB: validation report")
def validate(df, *, required, key, non_negative):
    problems = []
    missing_cols = sorted(set(required) - set(df.columns))
    if missing_cols:
        problems.append(f"missing columns: {missing_cols}")
    dup = int(df.duplicated(subset=key).sum())
    if dup:
        problems.append(f"{dup} duplicate rows on key {key}")
    for col in non_negative:
        bad = int((df[col].astype('float64') < 0).sum())
        if bad:
            problems.append(f"{bad} negative values in {col}")
    null_rate = df.isna().mean()
    for col, rate in null_rate[null_rate > 0].items():
        problems.append(f"{col} is {rate:.1%} null")
    return problems

print(validate(orders, required=["order_id", "customer_id", "net"],
               key=["order_id"], non_negative=["units", "unit_price", "net"]))
dirty = orders.copy()
dirty.loc[0, "net"] = -5.0
dirty.loc[1, "customer_id"] = pd.NA
print(validate(dirty, required=["order_id", "customer_id", "net"],
               key=["order_id"], non_negative=["units", "unit_price", "net"]))

sep("19. final ML-ready frame")
features = merged.assign(
    tenure_days=lambda d: (d["order_ts"] - d["signup_date"]).dt.days,
).loc[:, ["order_id", "country", "channel", "category", "units", "unit_price",
          "discount_pct", "order_hour", "is_evening", "tier", "tenure_days", "net"]]
print(features.head(6))
print(features.dtypes)
print("memory:", features.memory_usage(deep=True).sum(), "bytes")
