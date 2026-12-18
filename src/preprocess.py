"""Preprocessing for intelligent rainfall occurrence prediction.

Target: RainTomorrow (Yes/No, rain over 1mm tomorrow).
Date is reduced to Month for seasonality. RISK_MM is dropped when
present because it leaks tomorrow's rainfall amount into the features.
"""

import pandas as pd

NUMERIC_COLS = [
    "MinTemp",
    "MaxTemp",
    "Rainfall",
    "Evaporation",
    "Sunshine",
    "WindGustSpeed",
    "WindSpeed9am",
    "WindSpeed3pm",
    "Humidity9am",
    "Humidity3pm",
    "Pressure9am",
    "Pressure3pm",
    "Cloud9am",
    "Cloud3pm",
    "Temp9am",
    "Temp3pm",
]

CATEGORICAL_COLS = [
    "Location",
    "WindGustDir",
    "WindDir9am",
    "WindDir3pm",
    "RainToday",
    "Month",
]

TARGET = "RainTomorrow"

DROP_COLS = ["Date", "RISK_MM"]


def clean(df):
    """Return a copy with Month extracted and leakage columns dropped."""
    df = df.copy()
    if "Date" in df.columns:
        df["Month"] = pd.to_datetime(df["Date"], errors="coerce").dt.month
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    keep = [c for c in NUMERIC_COLS + CATEGORICAL_COLS + [TARGET]
            if c in df.columns]
    return df[keep].reset_index(drop=True)
