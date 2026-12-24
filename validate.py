"""Estimate accuracy on future loads, and show why the simpler choices fail.

Each fold trains on the past, skips 45 days, then tests on the next month or so. That copies the
real task: training data ends on 15 Sep 2025 and the loads to predict start on 1 Nov 2025.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import rates

FOLDS = [  # train until, test from, test until
    ("2025-04-15", "2025-06-01", "2025-06-30"),
    ("2025-05-31", "2025-07-15", "2025-08-15"),
    ("2025-06-30", "2025-08-15", "2025-09-15"),
]
BASIC = ["log_distance", "weight", "market_index", "weekday", *rates.COORDINATES]


def linear(train, test, numeric=("market_index", "trend", *rates.RAMPS)):
    return rates.predict(rates.fit(train, rates.build_model(numeric)), test)


def boosted(train, test, columns=BASIC):
    def inputs(df):
        return df[columns].assign(equipment=df["equipment"].map(rates.EQUIPMENT.index))

    train = train[(train["posted_rate"] / train["distance"]).between(1.2, 4.5)]
    model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.04, num_leaves=31, min_child_samples=40, verbose=-1, n_jobs=4
    )
    model.fit(inputs(train), rates.log_rate_per_mile(train))
    return np.exp(model.predict(inputs(test))) * test["distance"].to_numpy()


CANDIDATES = {
    "LightGBM with quote_signal": lambda a, b: boosted(a, b, [*BASIC, "quote_signal"]),
    "LightGBM": boosted,
    "LightGBM + quarter-end ramp": lambda a, b: boosted(a, b, [*BASIC, *rates.RAMPS]),
    "Linear": lambda a, b: linear(a, b, ["market_index"]),
    "Linear + ramp": lambda a, b: linear(a, b, ["market_index", *rates.RAMPS]),
    "Linear + ramp + trend (chosen)": linear,
}


def score(test, predicted):
    """Percentage error on loads with a believable rate, and dollar error on both sets."""
    actual = test["posted_rate"].to_numpy()
    error = np.abs(predicted - actual)
    ok = (test["posted_rate"] / test["distance"]).between(1.2, 4.5).to_numpy()
    return {
        "MAPE %": 100 * (error / actual)[ok].mean(),
        "MAE $": error[ok].mean(),
        "bias %": 100 * (predicted - actual)[ok].sum() / actual[ok].sum(),
        "MAE $ incl. bad labels": error.mean(),
    }


def main():
    pd.set_option("display.width", 200)
    df = rates.add_features(pd.read_csv("data/train_test.csv")).dropna(subset=["posted_rate"])
    random_train, random_test = next(KFold(5, shuffle=True, random_state=0).split(df))
    rows = []
    for name, run in CANDIDATES.items():
        train, test = df.iloc[random_train], df.iloc[random_test]
        rows.append({"model": name, "split": "random", **score(test, run(train, test))})
        for until, start, end in FOLDS:
            train, test = df[df["date"] <= until], df[df["date"].between(start, end)]
            rows.append({"model": name, "split": f"{start} to {end}", **score(test, run(train, test))})
    results = pd.DataFrame(rows)
    results.round(3).to_csv("results/validation_scores.csv", index=False)
    print(results.round(2).to_string(index=False))
    future = results[results["split"] != "random"].groupby("model", sort=False).mean(numeric_only=True)
    print("\nAverage over the three future periods\n", future.round(2).to_string())

    # The validation file has 8 cities that never appear in training, so test on hidden cities too.
    cities = np.array(sorted(df["pickup"].unique()))
    hidden_scores = []
    for _, index in KFold(8, shuffle=True, random_state=0).split(cities):
        unseen = df["pickup"].isin(cities[index]) | df["delivery"].isin(cities[index])
        hidden_scores.append(score(df[unseen], linear(df[~unseen], df[unseen])))
    print("\nLoads to or from 8 hidden cities\n", pd.DataFrame(hidden_scores).mean().round(2).to_string())


if __name__ == "__main__":
    main()
