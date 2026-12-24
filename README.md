# Freight Rate Prediction

Predicts the posted rate of a truckload from its lane, distance, equipment, weight, date and market index. Average error on future months is about **1.6%** (roughly $38 a load), measured on three periods the model had not seen.

The method, findings and December chart are in [report.pdf](report.pdf).

## Run it

Needs Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python validate.py    # compares models on future periods, about 15 seconds
python predict.py     # writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

Tests: `pip install pytest`, then `python -m pytest`.

## Files

| File | Purpose |
| --- | --- |
| `rates.py` | Cleaning, features and the model |
| `validate.py` | Time-based validation and model comparison |
| `predict.py` | Trains on all labelled loads and writes the predictions |
| `score.py` | Spotter's checker, unchanged |
| `validation_predictions.csv` | Final predictions for the 12,000 loads |
| `results/` | Validation scores and the findings chart |

## The model

A linear model on the log of rate per mile, with smooth curves for distance, weight and location, plus equipment, city, weekday, market index, a slow time trend and a quarter-end ramp.

`quote_signal` is not used. It nearly copies the target in some months, is reversed in others, and carries no signal in August. In November and December it has the same no-signal pattern.
