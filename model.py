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

    return hstack(
        [distance, weight, equipment, city_effects],
        format="csr",
    )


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