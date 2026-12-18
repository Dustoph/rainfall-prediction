# Intelligent Rainfall Occurrence Prediction Using Machine Learning

Predict whether it will rain tomorrow (over 1mm) from daily weather
observations: temperature, rainfall, evaporation, sunshine, wind,
humidity, pressure and cloud cover. Built on the public Rain in
Australia dataset (145,460 daily records, 49 stations).

## Results

| Model | Test accuracy (8,000 days) |
|---|---|
| Decision Tree | 0.7176 |
| **Random Forest** | **0.7971** |

Best model (Random Forest) per class F1: No 0.80, Yes 0.80 on the
balanced test split.

Important caveat: the raw data is imbalanced (about 22% rain days).
Training here uses a balanced 40,000-row sample (20,000 rain and
20,000 no-rain days) so accuracy is comparable across models, but it
will look lower than the 78% you get by always predicting "No" on the
raw distribution. Judge rain-day performance by the Yes-class recall
and precision in the report, not accuracy alone.

## Project structure

```
rainfall-prediction/
├── data/
│   └── weather_sample.csv   # 40,000 days, balanced RainTomorrow
├── src/
│   ├── preprocess.py        # Month feature, drops Date and RISK_MM leakage
│   ├── train.py             # trains Decision Tree / Random Forest, saves best
│   └── predict.py           # single-day RainTomorrow CLI
├── examples/
│   ├── rain.json            # actual rain-tomorrow day
│   └── norain.json
├── notebooks/
│   └── rainfall_prediction_notebook.ipynb  # Kaggle-ready pipeline
└── models/                  # created by train.py (model.pkl)
```

## Quickstart

```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py examples/rain.json
```

## How it works

1. Date is reduced to Month for seasonality. RISK_MM, which encodes
   tomorrow's rainfall amount, is excluded to prevent leakage.
2. Numeric weather readings are median imputed (Evaporation,
   Sunshine and Cloud have many gaps). Location, wind directions,
   RainToday and Month are mode imputed and one-hot encoded.
3. Decision Tree and Random Forest train on 32,000 days and are
   compared on 8,000 held-out days; the best pipeline is saved to
   `models/model.pkl`.
4. `predict.py` prints the predicted RainTomorrow class with
   probabilities for one JSON weather record.

The single Decision Tree trails by about 8 points, which is the
expected story: one deep tree memorizes noise, while the forest
averages it away.

## Kaggle notebook

`notebooks/rainfall_prediction_notebook.ipynb` is self-contained
(downloads the public CSV itself, needs no API keys). Upload it via
Kaggle, New Notebook, Upload, then Run All.

## Dataset credit

Rain in Australia (Kaggle, jsphyg), sourced from Australian Bureau
of Meteorology daily weather observations via the Rattle project.
The CSV here is a balanced 40k-row sample of the public 145k-row set.
