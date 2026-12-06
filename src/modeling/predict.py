"""Prediction with the saved final model (the latest `models/model_vN.joblib` written by `main.py`)."""

import re

import joblib
import pandas as pd

from src import config


def load_latest_model():
    """Load the saved pipeline with the highest version number N in models/model_vN.joblib."""
    pattern = re.compile(rf"{config.MODEL_FILE.stem}_v(\d+){re.escape(config.MODEL_FILE.suffix)}")
    versions = {
        int(m.group(1)): path
        for path in config.MODEL_FILE.parent.glob(f"{config.MODEL_FILE.stem}_v*{config.MODEL_FILE.suffix}")
        if (m := pattern.fullmatch(path.name))
    }
    if not versions:
        raise FileNotFoundError(
            f"No saved model in {config.MODEL_FILE.parent}: run python main.py first."
        )
    return joblib.load(versions[max(versions)])


def predict(df, model=None):
    """Score raw clean-table rows; return "score" and "flag" (score >= config.THRESHOLD), same index."""
    if model is None:
        model = load_latest_model()
    score = model.predict_proba(df)[:, 1]
    return pd.DataFrame(
        {"score": score, "flag": score >= config.THRESHOLD}, index=df.index
    )
