"""Paths and settings of the `src` pipeline, in ONE place.

Every file of the pipeline imports what it needs from here, so a path or a setting is
never typed by hand in two places. To change where the data lives, change it
here, or in your `.env` file, and the pipeline follows. (`check_data.py` and the
notebook are run on their own, with the Run button, so they find the data by
themselves.)

About FEATURES: the model may only use what is known BEFORE the lender decides.
The five columns below come from the borrower or from the credit file. Columns
that the lender produces while deciding, such as `int_rate`, `sub_grade` and
`installment`, are left out on purpose: using them would be cheating, because
they already contain the lender's own judgment of the risk.

Attributes:
    PROJECT (Path): The project folder, the one that holds `src` and `data`.
    RAW_CSV (Path): The data as we received it. Read only.
    CLEAN_CSV (Path): The cleaned table that `src.dataset` writes.
    MODEL_FILE (Path): The trained model that `src.modeling.train` writes.
    GENERATED (Path): The folder for reports and charts that the code writes.
    SEED (int): The random seed. One number for the whole project, so that
        results can be reproduced.
    TARGET (str): The column the model learns to predict.
        0 = charged off or default, 1 = fully paid.
    FEATURES (list[str]): The columns the model learns from.
"""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def load_env(path=PROJECT / ".env"):
    """Read settings from a `.env` file into the environment variables.

    Each line of the file looks like `NAME=value`. Lines that start with `#`
    and lines without `=` are skipped. A variable that already exists in the
    environment is NOT replaced, so a value set in the terminal wins.

    Args:
        path (Path): The file to read. If it does not exist, nothing happens.

    Returns:
        None. The values are stored in `os.environ`.

    Example:
        With the line `RAW_DATA_FILE=lending-club.csv` in the file, after the
        call `os.environ["RAW_DATA_FILE"]` is `"lending-club.csv"`.
    """
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                name, value = line.split("=", 1)
                os.environ.setdefault(name.strip(), value.strip())


load_env()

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