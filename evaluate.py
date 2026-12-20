from pathlib import Path

import numpy as np
import pandas as pd

from model import train, predict


DATA = Path("inputs")

loads = pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])
results = []

for cutoff in (4, 6, 8):
    month = loads.date.dt.month

    history = loads[month <= cutoff]
    test = loads[month.between(cutoff + 1, cutoff + 2)]

    model = train(history)
    predictions = predict(model, test)

    error = predictions - test.posted_rate

    results.append({
        "Period": test.date.min().strftime("%b")
        + "-"
        + test.date.max().strftime("%b"),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error ** 2).mean()),
        "Median AE": error.abs().median(),
        "WAPE (%)": 100 * error.abs().sum() / test.posted_rate.sum(),
    })

print(pd.DataFrame(results).round(2).to_string(index=False))
