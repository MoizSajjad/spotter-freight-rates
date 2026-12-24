"""Cleaning, features and the model. Everything else in the repo uses these functions."""
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

START = pd.Timestamp("2025-01-01")
RAMP_DAYS = 30  # rates climb over the last 30 days of each quarter
EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
RAMPS = [f"ramp_{e}" for e in EQUIPMENT]
COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
MAX_LOG_ERROR = 0.4  # a rate 1.5x away from the first fit is treated as a corrupted label


def add_features(loads, market_by_day=None):
    """Return a cleaned copy of `loads` with model features. `quote_signal` is deliberately unused."""
    df = loads.copy()
    df["date"] = pd.to_datetime(df["date"])
    if market_by_day is None:
        market_by_day = daily_market(df)

    df["weight"] = df["weight"].abs()  # negative weights are sign errors
    df["weight"] = df["weight"].fillna(31_400)  # training median
    if "market_index" not in df:
        df["market_index"] = np.nan
    df["market_index"] = df["market_index"].fillna(df["date"].map(market_by_day))

    df["log_distance"] = np.log(df["distance"])
    df["trend"] = (df["date"] - START).dt.days / 365
    df["weekday"] = df["date"].dt.day_of_week
    days_left = ((df["date"] + pd.offsets.QuarterEnd(0)) - df["date"]).dt.days
    ramp = (RAMP_DAYS - days_left).clip(lower=0) / RAMP_DAYS
    for equipment, column in zip(EQUIPMENT, RAMPS):
        df[column] = ramp * (df["equipment"] == equipment)
    return df


def daily_market(loads):
    """The market index barely varies within a day, so the day's median fills any gap."""
    return loads.groupby(pd.to_datetime(loads["date"]))["market_index"].median()


def build_model(numeric=("market_index", "trend", *RAMPS)):
    """Linear model on log(rate per mile), with smooth curves for distance, weight and location."""
    return make_pipeline(
        make_column_transformer(
            (SplineTransformer(n_knots=12), ["log_distance"]),
            (SplineTransformer(n_knots=5), ["weight", *COORDINATES]),
            (OneHotEncoder(handle_unknown="ignore"), ["equipment", "weekday", "pickup", "delivery"]),
            (StandardScaler(), list(numeric)),
        ),
        Ridge(alpha=1.0),
    )


def log_rate_per_mile(df):
    return np.log(df["posted_rate"] / df["distance"])


def fit(train, model=None):
    """Fit, drop loads whose rate is far from the first fit (corrupted labels), then fit again."""
    model = model or build_model()
    train = train.dropna(subset=["posted_rate"])
    target = log_rate_per_mile(train)
    typical = target.between(*np.log([1.2, 4.5]))  # rough first pass, so bad labels cannot steer the fit
    model.fit(train[typical], target[typical])
    keep = (target - model.predict(train)).abs() < MAX_LOG_ERROR
    return model.fit(train[keep], target[keep])


def predict(model, df):
    return np.exp(model.predict(df)) * df["distance"].to_numpy()
