import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


def cleaned_weight(df):
    return df.weight.abs().replace(0, np.nan)


def features(df, state, fit):
    if fit:
        state["weight"] = cleaned_weight(df).groupby(
            df.equipment
        ).median()

    weight = cleaned_weight(df).fillna(
        df.equipment.map(state["weight"])
    )

    def transform(key, estimator, values):
        if fit:
            state[key] = estimator.fit(values)
        return state[key].transform(values)

    def spline(key, values, knots):
        estimator = SplineTransformer(
            n_knots=knots,
            degree=3,
            extrapolation="constant",
        )
        return transform(
            key, estimator, np.asarray(values).reshape(-1, 1)
        )

    def encode(key, values):
        return transform(
            key,
            OneHotEncoder(handle_unknown="ignore"),
            np.asarray(values).reshape(-1, 1),
        )

    distance = spline("distance", np.log(df.distance), 15)
    weight = spline("weight_curve", weight / 10000, 12)
    equipment = encode("equipment", df.equipment)

    cities = pd.concat([df.pickup, df.delivery], ignore_index=True)
    encoded = encode("cities", cities)

    n = len(df)
    city_effects = encoded[:n] + encoded[n:]

    parts = [distance, weight, equipment, city_effects]

    for side in ("pickup", "delivery"):
        lat = (df[f"{side}_lat"] - 36) / 8
        lon = (df[f"{side}_lon"] + 92) / 20

        parts.append(
            np.column_stack([
                lat,
                lon,
                lat * lon,
                lat**2,
                lon**2,
                lat**3,
                lon**3,
                lat**2 * lon,
                lon**2 * lat,
            ])
        )

    for name in ("Reefer", "Flatbed"):
        flag = df.equipment.eq(name).to_numpy()[:, None]
        parts.extend([flag * distance, flag * weight])

    date = df.date
    trend = date.dt.dayofyear / 365
    days_left = (date + pd.offsets.QuarterEnd(0) - date).dt.days
    quarter_end = np.maximum(0, 1 - days_left / 31)

    if fit:
        state["market_median"] = df.market_index.median()

    daily_market = df.market_index.groupby(date).transform("mean")
    market = df.market_index.fillna(daily_market)
    market = market.fillna(state["market_median"])

    weekday = encode("weekday", date.dt.dayofweek)

    parts.append(weekday)
    parts.append(np.column_stack([trend, market, quarter_end]))

    route = df.pickup + "|" + df.delivery
    route_effects = encode("route", route)

    market_delta = market - daily_market.fillna(
        state["market_median"]
    )

    parts.append(0.5 * route_effects)
    parts.append(market_delta.to_numpy()[:, None])

    return hstack(parts, format="csr")


def train(df):
    state = {}
    X = features(df, state, fit=True)
    y = (df.posted_rate / df.distance).to_numpy()

    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-7)
    weights = np.ones(len(y))

    for _ in range(6):
        model.fit(X, y, sample_weight=weights)
        residuals = np.abs(y - model.predict(X))
        weights = 0.07 / np.maximum(0.07, residuals)

    state["model"] = model
    return state


def predict(state, df):
    X = features(df, state, fit=False)
    return state["model"].predict(X) * df.distance.to_numpy()