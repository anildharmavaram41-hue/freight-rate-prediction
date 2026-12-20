from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA = Path("inputs")

loads = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])


def baseline(train, test):
    rates = train.posted_rate / train.distance
    equipment_rates = rates.groupby(train.equipment).median()

    estimates = test.equipment.map(equipment_rates)
    estimates = estimates.fillna(rates.median())

    return estimates * test.distance


def evaluate(actual, predicted):
    error = np.abs(actual - predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "Median AE": np.median(error),
        "WAPE (%)": 100 * error.sum() / actual.sum(),
    }


results = []

for cutoff in (4, 6, 8):
    month = loads.date.dt.month

    train = loads[month <= cutoff]
    test = loads[month.between(cutoff + 1, cutoff + 2)]

    predictions = baseline(train, test)

    results.append({
        "Period": test.date.min().strftime("%b")
        + "-"
        + test.date.max().strftime("%b"),
        "Train": len(train),
        "Test": len(test),
        **evaluate(test.posted_rate, predictions),
    })

print(pd.DataFrame(results).round(2).to_string(index=False))