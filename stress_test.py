from pathlib import Path

import numpy as np
import pandas as pd

from model import train, predict


DATA = Path("inputs")


def involves_city(df, cities):
    return df.pickup.isin(cities) | df.delivery.isin(cities)


def main():
    loads = pd.read_csv(
        DATA / "train_test.csv",
        parse_dates=["date"],
    )

    history = loads[loads.date.dt.month <= 8]
    future = loads[loads.date.dt.month >= 9]

    cities = sorted(set(history.pickup) | set(history.delivery))
    held_out = cities[::8]

    training = history[~involves_city(history, held_out)]
    testing = future[involves_city(future, held_out)]

    assert not involves_city(training, held_out).any()
    assert training.date.max() < testing.date.min()

    model = train(training)
    predictions = predict(model, testing)

    error = predictions - testing.posted_rate

    print("Held-out cities")
    print(", ".join(held_out))

    print(f"\nTraining loads: {len(training):,}")
    print(f"Testing loads: {len(testing):,}")

    print(f"\nMAE: ${error.abs().mean():.2f}")
    print(f"RMSE: ${np.sqrt((error ** 2).mean()):.2f}")
    print(f"Median AE: ${error.abs().median():.2f}")

    wape = 100 * error.abs().sum() / testing.posted_rate.sum()
    print(f"WAPE: {wape:.2f}%")


if __name__ == "__main__":
    main()