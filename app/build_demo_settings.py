"""Build app/demo_settings.json for the Gradio demo, from the train and validation CSVs only.

Run once, after `python main.py` has written the CSVs and saved a model:

    python -m app.build_demo_settings

The test set is never read. The file holds no encounter or patient ids, and no race or gender.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.modeling.predict import load_latest_model, predict
from src.preprocessing import UTILIZATION_INPUT_COLS

SETTINGS_FILE = Path(__file__).resolve().parent / "demo_settings.json"
AGE_BANDS = [f"[{10 * i}-{10 * (i + 1)})" for i in range(10)]  # age codes 0-9
NEVER_IN_APP = {"patient_nbr", "race", "gender"}


def required_columns(model):
    """Return (model inputs, all raw clean-table columns the saved pipeline needs), read from it."""
    learned = model.named_steps["learned_preprocessor"]
    columns = model.named_steps["classifier_pipeline"].steps[0][1]
    inputs = [col for name, _, cols in columns.transformers_ if name != "remainder" for col in cols]
    used_by_learned_steps = (
        list(learned.cap_cols)
        + list(learned.rare_cols)
        + ["discharge_disposition_name"]
        + list(UTILIZATION_INPUT_COLS)
    )
    needed = list(dict.fromkeys(inputs + used_by_learned_steps))
    assert not NEVER_IN_APP & set(needed), "the model must not need ids, race or gender"
    return inputs, needed


def read(path):
    """Read one of main.py's CSVs, indexed by encounter_id."""
    return pd.read_csv(path, index_col="encounter_id", keep_default_na=False)


def input_settings(X, needed, inputs):
    """Choices (most frequent first) for categorical columns; min / max / median for numeric ones."""
    settings = {}
    for col in needed:
        s = X[col]
        if col == "age":
            codes = sorted(int(v) for v in s.unique())
            settings[col] = {
                "kind": "age",
                "choices": [[AGE_BANDS[c], c] for c in codes],
                "default": int(s.median()),
            }
        elif s.dtype == object or col == "change":
            counts = s.value_counts()
            values = [v.item() if hasattr(v, "item") else v for v in counts.index]
            settings[col] = {"kind": "category", "choices": values, "default": values[0]}
        else:
            settings[col] = {
                "kind": "number",
                "min": float(s.min()),
                "max": float(s.max()),
                "default": float(s.median()),
                "integer": bool(np.all(s == s.round())),
            }
        settings[col]["model_input"] = col in inputs
    return settings


def build():
    """Write demo_settings.json: input settings, validation score percentiles, 3 examples."""
    model = load_latest_model()
    inputs, needed = required_columns(model)

    X_train = read(config.CLEAN_CSV)
    X_val = read(config.CLEAN_CSV_VALIDATION)
    X_both = pd.concat([X_train[needed], X_val[needed]])

    val_rows = X_val[needed]
    scores = predict(val_rows, model=model)["score"]
    percentiles = np.percentile(scores, np.arange(101)).round(6).tolist()

    examples = []
    for label, q in [("Low score", 0.05), ("Middle score", 0.50), ("High score", 0.95)]:
        target = scores.quantile(q)
        idx = (scores - target).abs().idxmin()
        row = {col: (v.item() if hasattr(v, "item") else v) for col, v in val_rows.loc[idx].items()}
        examples.append({"label": label, "values": row})

    settings = {
        "built_from": "train and validation CSVs written by main.py (never the test set)",
        "model_inputs": inputs,
        "required_columns": needed,
        "inputs": input_settings(X_both, needed, inputs),
        "validation_score_percentiles": percentiles,
        "examples": examples,
    }
    SETTINGS_FILE.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    print(f"{len(inputs)} model inputs, {len(needed)} columns needed; wrote {SETTINGS_FILE}")
    return settings


if __name__ == "__main__":
    build()
