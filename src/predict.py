"""Predict whether it will rain tomorrow from a JSON weather record.

Usage:
    python src/predict.py ../examples/rain.json
"""

import json
import sys

import joblib
import pandas as pd

from preprocess import TARGET, clean


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    bundle = joblib.load("models/model.pkl")
    pipe, classes = bundle["pipeline"], bundle["classes"]
    with open(sys.argv[1]) as fh:
        features = json.load(fh)
    features.pop(TARGET, None)
    features.pop("RISK_MM", None)
    record = clean(pd.DataFrame([features]))
    pred_idx = int(pipe.predict(record)[0])
    print(f"Predicted RainTomorrow : {classes[pred_idx]}")
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        proba = pipe.predict_proba(record)[0]
        for name, p in sorted(zip(classes, proba), key=lambda x: -x[1]):
            print(f"  {name:10s} {p:.3f}")


if __name__ == "__main__":
    main()
