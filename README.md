# Early readmission of diabetic patients

Enterprise Data Science Bootcamp (NOVA IMS, 2026-27), group EDSB26_9.

We predict, at discharge, whether a diabetic patient will be readmitted within 30 days,
using the Diabetes 130-US hospitals data (1999-2008). The hospital can then prioritise
follow-up for the patients with the highest risk.

## Folders

```
.
|-- main.py                     the full pipeline: clean table, split, learned steps, CSVs,
|                               final random forest, validation, saved model (and test, once)
|-- requirements.txt            the packages the project needs (pinned with ~=)
|-- requirements-installed.txt  exact versions of everything installed (pip freeze)
|-- CODEOWNERS                  who reviews which files
|-- data/
|   |-- raw/                    diabetic_data.csv and IDS_mapping.csv, as received (read only)
|   |-- processed/              the train / validation / test CSVs written by main.py
|   |-- interim/, external/     empty (template folders)
|   (data files are not in Git)
|-- notebooks/
|   |-- diabetes_predictive_model_base.ipynb            team notebook: data import, EDA, preprocessing
|   |-- diabetes_predictive_feature_selection.ipynb     feature selection: drug columns (first version)
|   |-- diabetes_predictive_feature_selection_sofia.ipynb  feature selection: drug columns (Sofia)
|   |-- paulo_feature_selection.ipynb                   feature selection: non-drug categorical columns (Paulo)
|   |-- diabetes_predictive_fs_model_selection_hg.ipynb numeric feature selection, decision tree and
|   |                                                    random forest (Henrique)
|   |-- diabetes_predictive_model_LR_sofia.ipynb        logistic regression (Sofia)
|   |-- paulo_modelling.ipynb                           gradient boosting: baseline, tuning, inputs (Paulo)
|   `-- paulo_model_hgb.ipynb                           gradient boosting in the team's format (Paulo)
|-- src/                        the project code, imported by main.py and the notebooks
|   |-- config.py               paths, seed (81), column lists, final model settings
|   |                           (RF_PARAMS, THRESHOLD, TUNE, RUN_FINAL_TEST)
|   |-- preprocessing.py        cleaning, target, split by patient, learned steps
|   |-- feature_selection.py    feature-selection helpers
|   |-- features.py             model pipelines, tuning and evaluation
|   `-- modeling/
|       |-- predict.py          load_latest_model() and predict(): score + flag for new rows
|       `-- train.py            placeholder: training runs from main.py
|-- tests/                      unit tests for src/preprocessing.py
|-- reports/
|   |-- problem_statement.md    the business problem, target, scope, success measures
|   |-- data_audit.md           every data decision, the models and the final result
|   `-- generated/              profile reports from the EDA (not in Git)
|-- models/                     saved models, models/model_vN.joblib (not in Git)
`-- references/                 empty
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

1. `python main.py`:
   - cleans the raw data (expired / hospice discharges removed) and splits it 60/20/20 by
     patient (seed 81);
   - fits the learned steps on train only and writes the train / validation / test CSVs to
     `data/processed/`;
   - fits the random forest with the fixed settings in `config.RF_PARAMS` (set `TUNE = True`
     to search again) and evaluates it on validation at `config.THRESHOLD` (0.5);
   - refits it on train + validation as one pipeline and saves it as a new
     `models/model_vN.joblib`;
   - scores the test set only if `config.RUN_FINAL_TEST` is True.
2. `python -m unittest`: runs the tests.
3. Open the notebooks in `notebooks/`. The modelling notebooks read the CSVs from step 1.
4. To score new discharges (rows of the clean table):

   ```python
   from src.modeling.predict import predict
   predict(rows)   # DataFrame with "score" and "flag" (score >= 0.5), same index
   ```

The test set is used once, for the final model only.

## Demo

Live demo (Hugging Face Space): https://huggingface.co/spaces/paulojorge97/diabetes-readmission-demo

Enter a discharge and the app says whether the final random forest (`models/model_v4.joblib`,
threshold 0.5) flags it for follow-up, and how its score ranks among validation discharges.
Decision support, not a diagnosis. To run it locally: `python -m app.app`, then open
http://127.0.0.1:7860.

## Team

Henrique Garcia, Paulo Tavares, Sofia Cardoso.
