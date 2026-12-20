from pathlib import Path

import numpy as np
import pandas as pd

from model import train, predict


INPUTS = Path("inputs")
OUTPUTS = Path("data")


def prepare_route(route, history, validation):
    route = route.copy()

    for side in ("pickup", "delivery"):
        for coordinate in ("lat", "lon"):
            column = f"{side}_{coordinate}"
            locations = history.groupby(side)[column].median()
            route[column] = route[side].map(locations)

    daily_market = validation.groupby("date").market_index.mean()
    route["market_index"] = route.date.map(daily_market)

    return route


def check_rates(rates):
    if not np.isfinite(rates).all():
        raise ValueError("Missing or invalid predictions")

    if (rates <= 0).any():
        raise ValueError("Non-positive predictions")


def main():
    history = pd.read_csv(
        INPUTS / "train_test.csv",
        parse_dates=["date"],
    )

    validation = pd.read_csv(
        INPUTS / "validation.csv",
        parse_dates=["date"],
    )

    template = pd.read_csv(
        INPUTS / "validation_predictions_template.csv"
    )

    december = pd.read_csv(
        INPUTS / "december_chart_inputs.csv",
        parse_dates=["date"],
    )

    if not validation.load_id.is_unique:
        raise ValueError("Duplicate validation IDs")

    if not template.load_id.is_unique:
        raise ValueError("Duplicate template IDs")

    if set(template.load_id) != set(validation.load_id):
        raise ValueError("Validation and template IDs differ")

    if history.date.max() >= validation.date.min():
        raise ValueError("Overlapping training and validation dates")

    print(f"Training on {len(history):,} loads")

    model = train(history)

    rates = pd.Series(
        predict(model, validation),
        index=validation.load_id,
    )

    template["predicted_rate"] = template.load_id.map(rates)
    check_rates(template.predicted_rate)

    route = prepare_route(december, history, validation)
    december["predicted_rate"] = predict(model, route)
    check_rates(december.predicted_rate)

    OUTPUTS.mkdir(exist_ok=True)

    template.to_csv(
        "validation_predictions.csv",
        index=False,
        float_format="%.2f",
    )

    december.to_csv(
        OUTPUTS / "december_chart_inputs.csv",
        index=False,
        float_format="%.2f",
    )

    print(f"Validation predictions: {len(template):,}")
    print(f"December predictions: {len(december)}")

    print("\nValidation rate summary")
    print(template.predicted_rate.describe().round(2))

    print("\nDecember rate summary")
    print(december.predicted_rate.describe().round(2))


if __name__ == "__main__":
    main()