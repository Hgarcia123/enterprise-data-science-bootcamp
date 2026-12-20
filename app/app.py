"""Gradio demo: should this discharge be flagged for follow-up?

Run from the project folder:

    python -m app.app

then open http://127.0.0.1:7860. The model is the latest saved `models/model_vN.joblib`
(written by `main.py`); the input choices, the percentiles and the example discharges come from
`app/demo_settings.json` (see `app/build_demo_settings.py`).
"""

import json
import re
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from src import config
from src.modeling.predict import load_latest_model, predict

SETTINGS = json.loads((Path(__file__).resolve().parent / "demo_settings.json").read_text(encoding="utf-8"))
MODEL = load_latest_model()
PERCENTILES = np.array(SETTINGS["validation_score_percentiles"])

GROUPS = {
    "Patient": ["age"],
    "Admission": [
        "admission_type_name", "admission_source_name", "discharge_disposition_name",
        "medical_specialty", "payer_code", "time_in_hospital",
    ],
    "Diagnoses": ["diag_1_group", "diag_2_group", "diag_3_group"],
    "Utilisation": [
        "number_outpatient", "number_emergency", "number_inpatient",
        "num_procedures", "num_lab_procedures", "num_medications",
    ],
    "Medications & labs": ["metformin", "insulin", "change", "n_meds_taken", "A1Cresult", "max_glu_serum"],
}

LABELS = {
    "age": "Age band",
    "admission_type_name": "Admission type",
    "admission_source_name": "Admission source",
    "discharge_disposition_name": "Discharged to",
    "medical_specialty": "Admitting specialty",
    "payer_code": "Payer code",
    "time_in_hospital": "Days in hospital",
    "diag_1_group": "Primary diagnosis",
    "diag_2_group": "Secondary diagnosis",
    "diag_3_group": "Additional diagnosis",
    "number_outpatient": "Outpatient visits (past year)",
    "number_emergency": "Emergency visits (past year)",
    "number_inpatient": "Inpatient stays (past year)",
    "num_procedures": "Procedures (this stay)",
    "num_lab_procedures": "Lab tests (this stay)",
    "num_medications": "Medications given (this stay)",
    "metformin": "Metformin",
    "insulin": "Insulin",
    "change": "Diabetes medication changed",
    "n_meds_taken": "Number of diabetes drugs taken",
    "A1Cresult": "HbA1c result",
    "max_glu_serum": "Max glucose serum",
}


def model_file_name():
    """Name of the saved model file the app uses: the highest N in models/model_vN.joblib."""
    stem, suffix = config.MODEL_FILE.stem, config.MODEL_FILE.suffix
    pattern = re.compile(rf"{stem}_v(\d+){re.escape(suffix)}")
    names = [p.name for p in config.MODEL_FILE.parent.glob(f"{stem}_v*{suffix}") if pattern.fullmatch(p.name)]
    return max(names, key=lambda name: int(pattern.fullmatch(name).group(1)))


def ordered_columns():
    """The input columns in the order they appear on screen (every column the model needs, once)."""
    cols = [col for group in GROUPS.values() for col in group]
    assert sorted(cols) == sorted(SETTINGS["required_columns"]), "GROUPS must cover the model's columns"
    return cols


COLUMNS = ordered_columns()


def make_input(col):
    """Create the Gradio component for one input column from its settings."""
    s, label = SETTINGS["inputs"][col], LABELS.get(col, col)
    if s["kind"] == "age":
        return gr.Dropdown([tuple(c) for c in s["choices"]], value=s["default"], label=label)
    if col == "change":
        return gr.Dropdown([("No", 0), ("Yes", 1)], value=s["default"], label=label)
    if s["kind"] == "category":
        return gr.Dropdown(s["choices"], value=s["default"], label=label)
    return gr.Number(
        value=s["default"], minimum=s["min"], maximum=s["max"],
        precision=0 if s["integer"] else None, label=f"{label} ({s['min']:g}-{s['max']:g})",
    )


def to_row(values):
    """Turn the on-screen values into a one-row clean-table DataFrame with the model's columns."""
    row = {}
    for col, value in zip(COLUMNS, values):
        s = SETTINGS["inputs"][col]
        if s["kind"] in ("age",) or col == "change" or (s["kind"] == "number" and s["integer"]):
            value = int(value)
        elif s["kind"] == "number":
            value = float(value)
        row[col] = value
    return pd.DataFrame([row])


def percentile_of(score):
    """Share of validation discharges (in %) whose score is lower than this score."""
    return int(np.clip(np.searchsorted(PERCENTILES, score, side="right") - 1, 0, 100))


def score_discharge(*values):
    """Score one discharge and return the result as Markdown (flag, percentile, score, context)."""
    result = predict(to_row(values), model=MODEL).iloc[0]
    score, flag = float(result["score"]), bool(result["flag"])
    decision = "## 🔶 FLAG FOR FOLLOW-UP" if flag else "## ✅ NO FLAG"
    return (
        f"{decision}\n\n"
        f"**Higher than {percentile_of(score)}% of discharges** (validation set).\n\n"
        f"Score: **{score:.3f}** (threshold {config.THRESHOLD}). "
        f"_A ranking score, not a probability of readmission._\n\n"
        "About a third of discharges are flagged, and about 1 in 5 flagged patients is "
        "readmitted within 30 days."
    )


def example_values(index):
    """Return the on-screen values of example discharge number `index`."""
    values = SETTINGS["examples"][index]["values"]
    return [values[col] for col in COLUMNS]


def build_app():
    """Lay out the Gradio Blocks app: grouped inputs, example buttons, Predict, result, footer."""
    with gr.Blocks(title="Early readmission: follow-up flag") as demo:
        gr.Markdown(
            "# Early readmission of diabetic patients\n"
            "Enter a discharge to see whether the model flags it for follow-up "
            "(readmission within 30 days)."
        )
        components = {}
        with gr.Row():
            for group_name, cols in GROUPS.items():
                with gr.Column(min_width=220):
                    gr.Markdown(f"### {group_name}")
                    for col in cols:
                        components[col] = make_input(col)
        inputs = [components[col] for col in COLUMNS]

        with gr.Row():
            buttons = [gr.Button(f"Example: {e['label'].lower()}") for e in SETTINGS["examples"]]
            predict_button = gr.Button("Predict", variant="primary")
        output = gr.Markdown()

        for i, button in enumerate(buttons):
            button.click(lambda i=i: example_values(i), inputs=None, outputs=inputs, api_name=f"example_{i}")
        predict_button.click(score_discharge, inputs=inputs, outputs=output, api_name="predict")

        gr.Markdown(
            f"---\nModel: `{model_file_name()}` (random forest) · threshold {config.THRESHOLD} · "
            "**decision support, not a diagnosis.**"
        )
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=7860)
