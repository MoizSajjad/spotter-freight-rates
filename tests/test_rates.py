import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import rates


def load(**changes):
    row = {
        "pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360.0, "equipment": "Dry Van",
        "weight": 32000.0, "date": "2025-12-31", "market_index": 0.9,
        "pickup_lat": 37.0, "pickup_lon": -85.0, "delivery_lat": 41.3, "delivery_lon": -85.4,
    }
    return pd.DataFrame([row | changes])


def test_negative_and_missing_weights_are_repaired():
    assert rates.add_features(load(weight=-32000.0))["weight"].item() == 32000
    assert rates.add_features(load(weight=np.nan))["weight"].item() > 0


def test_missing_market_index_uses_the_same_day():
    loads = pd.concat([load(market_index=np.nan), load(market_index=0.8), load(date="2025-12-30", market_index=2.0)])
    assert rates.add_features(loads)["market_index"].iloc[0] == 0.8


def test_ramp_runs_over_the_last_30_days_of_a_quarter():
    def ramp(date):
        return rates.add_features(load(date=date))["ramp_Dry Van"].item()

    assert ramp("2025-12-31") == 1
    assert ramp("2025-12-16") == 0.5
    assert ramp("2025-12-01") == ramp("2025-10-01") == 0


def test_model_ignores_corrupted_rates_and_accepts_new_cities():
    rng = np.random.default_rng(0)
    n = 2000
    loads = pd.concat([load()] * n, ignore_index=True)
    loads["distance"] = rng.uniform(100, 2000, n)
    loads["weight"] = rng.uniform(10000, 45000, n)
    loads["date"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 250, n), unit="D")
    loads["posted_rate"] = loads["distance"] * 2.0
    loads.loc[:39, "posted_rate"] *= 5
    model = rates.fit(rates.add_features(loads))
    predicted = rates.predict(model, rates.add_features(load(pickup="Chicago", date="2025-08-01")))
    assert abs(predicted[0] - 720) < 5
