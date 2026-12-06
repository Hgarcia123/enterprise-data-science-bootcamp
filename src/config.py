"""Paths and settings of the `src` pipeline, in ONE place.

Every file of the pipeline imports what it needs from here, so a path or a setting is
never typed by hand in two places. To change where the data lives, change it here
and the pipeline follows.

Attributes:
    PROJECT (Path): The project folder, the one that holds `src` and `data`.
    RAW_CSV (Path): The data as we received it. Read only.
    IDS_MAPING_CSV (Path): The lookup tables for the admission / discharge ids.
    CLEAN_CSV, CLEAN_CSV_VALIDATION, CLEAN_CSV_TEST (Path): The train / validation /
        test inputs that `main.py` writes.
    CLEAN_CSV_TARGET, CLEAN_CSV_TARGET_VALIDATION, CLEAN_CSV_TARGET_TEST (Path): Their targets.
    CLEAN_CSV_GROUP_COL (Path): `patient_nbr` of the train rows, for grouped CV.
    MODEL_FILE (Path): Where a trained model is saved.
    GENERATED (Path): The folder for reports and charts that the code writes.
    SEED (int): The random seed. One number for the whole project, so that
        results can be reproduced.
    TARGET (str): The target column: 1 = readmitted within 30 days, 0 = not.
    RF_PARAMS (dict): The final random forest's settings, found once by the search.
    THRESHOLD (float): The decision threshold: flag a discharge if its score is >= this.
    TUNE (bool): True re-runs the random forest search in `main.py`; False uses RF_PARAMS.
    RUN_FINAL_TEST (bool): True lets `main.py` score the test set (once, at Step F6).
    NUMERIC, CATEGORICAL_DRUGS, CATEGORICAL_NON_DRUGS, KEEP_CATEGORICAL_NON_DRUGS,
        FAIRNESS_COLUMNS (list[str]): The column lists used by feature selection,
        modelling and the fairness check.
"""

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

RAW_CSV = PROJECT / "data" / "raw" / "diabetic_data.csv"
IDS_MAPING_CSV = PROJECT / "data" / "raw" / "IDS_mapping.csv"
CLEAN_CSV = PROJECT / "data" / "processed" / "diabetic_data.csv"
CLEAN_CSV_VALIDATION = PROJECT / "data" / "processed" / "diabetic_data_validation.csv"
CLEAN_CSV_TEST = PROJECT / "data" / "processed" / "diabetic_data_validation_test.csv"

CLEAN_CSV_TARGET = PROJECT / "data" / "processed" / "diabetic_data_target.csv"
CLEAN_CSV_TARGET_VALIDATION = PROJECT / "data" / "processed" / "diabetic_data_target_val.csv"
CLEAN_CSV_TARGET_TEST = PROJECT / "data" / "processed" / "diabetic_data_target_test.csv"



CLEAN_CSV_GROUP_COL = PROJECT / "data" / "processed" / "diabetic_data_group_col.csv"


MODEL_FILE = PROJECT / "models" / "model.joblib"
GENERATED = PROJECT / "reports" / "generated"

SEED = 81
TARGET = "readmitted"

# Final model: random forest (team decision, 6 Dec).
# Found once on 6 Dec by main.py's search (tune_random_forest: n_iter=20, GroupKFold 5 folds,
# PR-AUC on train): CV PR-AUC 0.2124 +/- 0.0077.
RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": 10,
    "min_samples_leaf": 5,
    "max_features": 0.5,
}
THRESHOLD = 0.5  # team decision, 6 Dec
TUNE = False  # True re-runs the search; False uses RF_PARAMS
RUN_FINAL_TEST = True  # test scored once, 6 Dec, after team approval of PR 1

# CATEGORIZE VARIABLES

## NUMERIC
NUMERIC = [
    # "patient_nbr",
    # "admission_type_id",
    # "discharge_disposition_id",
    # "admission_source_id",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses"
]

CATEGORICAL_DRUGS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

# The 15 non-drug categorical columns, as they are in the clean table (build_clean_table).
CATEGORICAL_NON_DRUGS = [
    "race",
    "gender",
    "age",
    "admission_type_name",
    "admission_source_name",
    "discharge_disposition_name",
    "medical_specialty",
    "payer_code",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
]

# Kept as model inputs (feature selection, Paulo): pass the chi-square test against the
# target on train (Bonferroni, p < 0.05 / 15). Not here:
# - diabetesMed: dropped: identical to n_meds_taken > 0 (agreed in PR review);
# - race, gender: not significant, and sensitive (see FAIRNESS_COLUMNS).
KEEP_CATEGORICAL_NON_DRUGS = [
    "discharge_disposition_name",
    "medical_specialty",
    "age",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "payer_code",
    "admission_source_name",
    "admission_type_name",
    "A1Cresult",
    "max_glu_serum",
    "change",
]

# Sensitive attributes: not model inputs, kept in the data only to audit results by group.
FAIRNESS_COLUMNS = ["race", "gender"]