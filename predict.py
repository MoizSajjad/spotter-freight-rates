"""Train on all labelled loads, then write the validation and December predictions."""
import pandas as pd

import rates


def main():
    model = rates.fit(rates.add_features(pd.read_csv("data/train_test.csv")))

    validation = pd.read_csv("data/validation.csv")
    predicted = pd.Series(rates.predict(model, rates.add_features(validation)), index=validation["load_id"])
    template = pd.read_csv("data/validation_predictions_template.csv")
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    template.to_csv("validation_predictions.csv", index=False)

    # The December file has no coordinates or market index. Coordinates come from the city, and the
    # market index is that day's median over the loads in validation.csv, which are known inputs.
    path = "data/december_chart_inputs.csv"
    december = pd.read_csv(path)
    cities = validation.drop_duplicates("pickup").set_index("pickup")
    inputs = december.assign(
        pickup_lat=december["pickup"].map(cities["pickup_lat"]),
        pickup_lon=december["pickup"].map(cities["pickup_lon"]),
        delivery_lat=december["delivery"].map(cities["pickup_lat"]),
        delivery_lon=december["delivery"].map(cities["pickup_lon"]),
    )
    features = rates.add_features(inputs, rates.daily_market(validation))
    december["predicted_rate"] = rates.predict(model, features).round(2)
    december.to_csv(path, index=False)
    print(f"Wrote {len(template):,} validation and {len(december)} December predictions.")


if __name__ == "__main__":
    main()
