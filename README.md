# Early readmission of diabetic patients

Enterprise Data Science Bootcamp (NOVA IMS, 2026-27), group EDSB26_9.

We predict, at discharge, whether a diabetic patient will be readmitted within 30 days,
using the Diabetes 130-US hospitals data (1999-2008). The hospital can then prioritise
follow-up for the patients with the highest risk.

## Folders

```
.
|-- main.py          builds the clean table and the train / validation / test CSVs
|-- requirements.txt the packages the project needs
|-- data/
|   |-- raw/         diabetic_data.csv and IDS_mapping.csv, as received (read only)
|   `-- processed/   the CSVs written by main.py (not in Git)
|-- notebooks/       EDA, feature selection and modelling, one notebook per person / step
|-- src/             the project code, imported by main.py and the notebooks
|   |-- config.py             paths, seed (81) and the column lists
|   |-- preprocessing.py      cleaning, target, split by patient, learned steps
|   |-- feature_selection.py  feature-selection helpers
|   |-- features.py           model pipelines, tuning and evaluation
|   `-- modeling/             placeholders for the final training and prediction
|-- tests/           unit tests for src/preprocessing.py
|-- reports/         the final reports and generated figures
`-- models/          saved models (not in Git)
```

## Setup

Once, in the project folder (Python 3.13):

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Mac and Linux
python -m pip install -r requirements.txt
```

## How to run

1. `python main.py`: cleans the raw data, splits it 60/20/20 by patient (seed 81), fits the
   learned steps on train only, and writes the train / validation / test CSVs to
   `data/processed/`.
2. `python -m unittest`: runs the tests.
3. Open the notebooks in `notebooks/`. The modelling notebooks read the CSVs from step 1.

The test set is used once, for the final model only.

## Team

Henrique Garcia, Paulo Tavares, Sofia Cardoso.
