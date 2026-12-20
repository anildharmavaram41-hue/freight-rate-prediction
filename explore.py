from pathlib import Path

import pandas as pd


DATA = Path("inputs")

train = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
validation = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])


def inspect_data(df):
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Date range: {df.date.min().date()} to {df.date.max().date()}")
    print(f"Duplicate IDs: {df.load_id.duplicated().sum()}")
    print(f"Negative weights: {(df.weight < 0).sum()}")

    missing = df.isna().sum()
    print("\nMissing values")
    print(missing[missing > 0])


print("Training data")
inspect_data(train)

print("\nValidation data")
inspect_data(validation)

print("\nEquipment distribution")
print(train.equipment.value_counts())

print("\nNumeric summary")
print(train.describe().round(2).T.to_string())

print("\nMonthly quote signal correlation")
monthly = train.groupby(train.date.dt.month)

for month, group in monthly:
    correlation = group.quote_signal.corr(group.posted_rate)
    print(f"{month:02d}: {correlation:.3f}")

known_cities = set(train.pickup) | set(train.delivery)
new_cities = (set(validation.pickup) | set(validation.delivery)) - known_cities

print("\nUnseen cities")
print(sorted(new_cities))
train["rate_per_mile"] = train.posted_rate / train.distance

bands = pd.cut(
    train.distance,
    bins=[0, 100, 250, 500, 1000, 2000, 3000, float("inf")],
)

print("\nRate per mile by distance")
print(
    train.groupby(bands, observed=True)["rate_per_mile"]
    .agg(["count", "median", "mean"])
    .round(3)
)

print("\nRate per mile by equipment")
print(
    train.groupby("equipment")["rate_per_mile"]
    .agg(["count", "median", "mean"])
    .round(3)
)

print("\nRate per mile percentiles")
print(
    train.rate_per_mile.quantile(
        [0.001, 0.01, 0.05, 0.50, 0.95, 0.99, 0.999]
    ).round(3)
)

unseen = (
    ~validation.pickup.isin(known_cities)
    | ~validation.delivery.isin(known_cities)
)

print(f"\nLoads involving unseen cities: {unseen.sum():,}")
print(f"Share of validation loads: {unseen.mean():.2%}")

print("\nWeight distribution by equipment")
print(
    train.loc[train.weight > 0]
    .groupby("equipment")["weight"]
    .agg(["min", "median", "max"])
)