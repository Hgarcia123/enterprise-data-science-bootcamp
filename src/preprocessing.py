"""Preprocessing for the Diabetes 130-US hospitals readmission project.

Fixed-rule blocks (one function each), `build_clean_table` that applies them in order,
`make_target`, `split_by_patient`, and `LearnedPreprocessor` for the steps fitted on the
training set only. The logic comes from `notebooks/diabetes_predictive_model.ipynb`.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.validation import check_is_fitted

from src.config import SEED

# The 23 drug columns, in the order they appear in the raw file
# (metformin -> metformin-pioglitazone). Each holds "No", "Steady", "Up" or "Down".
DRUG_COLS = [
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

# Drugs taken (not "No") by at least 1% of encounters: kept as their own columns.
# Ordered from most to least used.
MED_KEEP = [
    "insulin",
    "metformin",
    "glipizide",
    "glyburide",
    "pioglitazone",
    "rosiglitazone",
    "glimepiride",
    "repaglinide",
]

# Drugs taken by less than 1% of encounters (examide and citoglipton are "No"
# everywhere): dropped as columns, but still counted in n_meds_taken,
# n_dose_changes and n_other_meds. Ordered from most to least used.
MED_DROP = [
    "glyburide-metformin",
    "nateglinide",
    "acarbose",
    "chlorpropamide",
    "tolazamide",
    "miglitol",
    "tolbutamide",
    "glipizide-metformin",
    "troglitazone",
    "metformin-rosiglitazone",
    "acetohexamide",
    "glimepiride-pioglitazone",
    "metformin-pioglitazone",
    "examide",
    "citoglipton",
]

# The 10 age bands of the raw `age` column, youngest first; position = ordinal code 0-9.
AGE_ORDER = [f"[{i}-{i + 10})" for i in range(0, 100, 10)]

# The 3 diagnosis columns (ICD-9 codes): primary, secondary, additional secondary.
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]

# The 2 lab result columns; "None" (or missing) means the test was not performed.
LAB_COLS = ["max_glu_serum", "A1Cresult"]

# The 2 medication summary columns and their 1/0 coding.
MED_SUMMARY_CODES = {
    "change": {"Ch": 1, "No": 0},
    "diabetesMed": {"Yes": 1, "No": 0},
}

# The 3 id columns decoded with IDS_mapping.csv -> the name column that replaces each.
ADMIN_ID_COLS = {
    "admission_type_id": "admission_type_name",
    "admission_source_id": "admission_source_name",
    "discharge_disposition_id": "discharge_disposition_name",
}

# Raw discharge_disposition_id values for patients who died (11, 19, 20, 21: "Expired...")
# or went to hospice (13, 14). They cannot be readmitted, so keeping them would add
# encounters that are "not readmitted" for a reason unrelated to the care given and
# bias the model. Removing them is the default (team decision pending).
EXPIRED_HOSPICE_IDS = (11, 13, 14, 19, 20, 21)

# The target column of the raw file: "NO", ">30" or "<30".
TARGET_COL = "readmitted"

# The readmitted value that is the positive class (early readmission).
POSITIVE_CLASS = "<30"

def build_med_features(df, drug_cols=DRUG_COLS, med_drop=MED_DROP):
    """Count-and-flag features from the drug columns.

    Returns:
        A DataFrame (same index) with n_meds_taken (drugs not "No"), n_dose_changes
        ("Up" or "Down"), n_other_meds (rare `med_drop` drugs taken) and on_insulin_only.
    """
    taking = df[drug_cols] != "No"
    feats = pd.DataFrame(index=df.index)
    feats["n_meds_taken"] = taking.sum(axis=1)
    feats["n_dose_changes"] = df[drug_cols].isin(["Up", "Down"]).sum(axis=1)
    feats["n_other_meds"] = taking[med_drop].sum(axis=1)
    feats["on_insulin_only"] = taking["insulin"] & (
        taking.drop(columns="insulin").sum(axis=1) == 0
    )
    return feats


def preprocess_medications(df):
    """Add the 4 medication features, then drop the 15 rare drugs (MED_DROP).

    The features use all 23 drugs, so the rare ones still count; the rare drugs are dropped
    as columns because fewer than 1% of encounters take them, too few to learn from. The 8
    MED_KEEP columns stay as text.

    Raises:
        KeyError: if a drug column is missing.
    """
    missing = [col for col in DRUG_COLS if col not in df.columns]
    if missing:
        raise KeyError(f"preprocess_medications: missing drug columns {missing}")

    out:pd.DataFrame = df.copy()
    feats = build_med_features(out)
    for col in feats.columns:
        out[col] = feats[col].astype(int)
    return out.drop(columns=MED_DROP)


def preprocess_demographics(df):
    """Clean race, gender and age; drop weight.

    race missing and gender "Unknown/Invalid" become "Unknown" (a sensitive attribute is
    labelled, not guessed). age band -> ordinal code 0-9, to keep the order. weight is
    dropped: 97% missing, and whether it was recorded showed no link with readmission
    (p = 0.97).

    Raises:
        ValueError: if an age value is not a band label (e.g. already encoded).
    """
    out:pd.DataFrame = df.copy()
    out["race"] = out["race"].fillna("Unknown")
    out["gender"] = out["gender"].replace("Unknown/Invalid", "Unknown")

    codes = out["age"].map({band: code for code, band in enumerate(AGE_ORDER)})
    if codes.isna().any():
        bad = sorted(map(str, out.loc[codes.isna(), "age"].unique()))
        raise ValueError(
            f"preprocess_demographics: age values that are not band labels {bad}; "
            f"expected one of {AGE_ORDER}"
        )
    out["age"] = codes.astype("int8")  # int8, as the notebook's .cat.codes

    return out.drop(columns="weight")


def group_icd9(code):
    """Map one ICD-9 code to its diagnosis group (Strack et al., 2014).

    Circulatory, Respiratory, Digestive, Diabetes, Injury, Musculoskeletal, Genitourinary,
    Neoplasms, otherwise "Other" (also V/E codes); "Missing" for a missing code.
    """
    # Missing code
    if pd.isna(code):
        return "Missing"
    code = str(code)
    # Supplementary codes (V, E) cannot be converted to a number
    if code.startswith(("V", "E")):
        return "Other"
    # Match on the integer part of the code (e.g. 250.83 -> 250)
    match int(float(code)):
        case 250:
            return "Diabetes"
        case n if 390 <= n < 460 or n == 785:
            return "Circulatory"
        case n if 460 <= n < 520 or n == 786:
            return "Respiratory"
        case n if 520 <= n < 580 or n == 787:
            return "Digestive"
        case n if 800 <= n < 1000:
            return "Injury"
        case n if 710 <= n < 740:
            return "Musculoskeletal"
        case n if 580 <= n < 630 or n == 788:
            return "Genitourinary"
        case n if 140 <= n < 240:
            return "Neoplasms"
        case _:
            return "Other"


def preprocess_diagnoses(df):
    """Group diag_1-3 into diag_*_group and cap number_diagnoses at 10.

    700+ ICD-9 codes per column are too many to use directly, so they become 9 clinical
    groups (the raw codes are dropped). Values above 10 are rare (probably a recording
    limit), so 10 means "10 or more".
    """
    out:pd.DataFrame = df.copy()
    for col in DIAG_COLS:
        out[f"{col}_group"] = out[col].apply(group_icd9)
    out:pd.DataFrame = out.drop(columns=DIAG_COLS)
    out["number_diagnoses"] = out["number_diagnoses"].clip(upper=10)
    return out


def preprocess_labs(df):
    """Label tests not performed ("None" or missing) as "Not measured".

    Applies to max_glu_serum and A1Cresult. Labelled rather than imputed, because whether a
    test was ordered may itself be informative.
    """
    out:pd.DataFrame = df.copy()
    for col in LAB_COLS:
        out[col] = out[col].replace("None", "Not measured").fillna("Not measured")
    return out


def preprocess_medication_summary(df):
    """Recode change (Ch/No) and diabetesMed (Yes/No) to 1/0.

    diabetesMed is not a model input: it is identical to n_meds_taken > 0.

    Raises:
        ValueError: on any other value (instead of a silent NaN).
    """
    out:pd.DataFrame = df.copy()
    for col, codes in MED_SUMMARY_CODES.items():
        unexpected = ~out[col].isin(list(codes))
        if unexpected.any():
            bad = sorted(map(str, out.loc[unexpected, col].unique()))
            raise ValueError(
                f"preprocess_medication_summary: unexpected values in {col}: {bad}; "
                f"expected one of {list(codes)}"
            )
        out[col] = out[col].map(codes).astype(int)
    return out


def load_id_maps(path):
    """Read IDS_mapping.csv into one id -> description Series per admin id column.

    Blank separator rows are removed (dropping each table's last row, as the notebook did,
    lost admission source 26). "NULL" descriptions become missing.

    Returns:
        dict with keys "admission_type_id", "discharge_disposition_id" and
        "admission_source_id"; each value is a Series indexed by the integer id.
    """
    raw = pd.read_csv(path, header=None, names=range(2), delimiter=",")
    raw = raw[raw[0].notna()]  # drop the blank separator rows
    is_header = raw[0].isin(ADMIN_ID_COLS)
    maps = {}
    for _, table in raw.groupby(is_header.cumsum()):
        name = table.iloc[0, 0]
        rows = table.iloc[1:]
        maps[name] = pd.Series(
            rows[1].str.strip().values,
            index=rows[0].astype(int).values,
            name="description",
        ).rename_axis(name)
    return maps


def preprocess_admin(df, id_maps):
    """Decode the 3 admin ids into names and apply the fixed groupings.

    - ids -> admission_type_name, admission_source_name, discharge_disposition_name (ids dropped);
    - "Not Mapped", "Not Available" and missing -> "Unknown" (no information);
    - rare admission types, sources and discharges -> "Others", and all transfer sources ->
      one group, so categories are fewer and larger;
    - expired / hospice discharges -> "Expired/Hospice";
    - medical_specialty and payer_code missing -> "Unknown".

    The groupings that depend on the data (<1%, small discharge names) are in
    `LearnedPreprocessor`.

    Args:
        id_maps: the dict from `load_id_maps`.
    """
    out:pd.DataFrame = df.copy()
    for id_col, name_col in ADMIN_ID_COLS.items():
        out[name_col] = out[id_col].map(id_maps[id_col])
    out = out.drop(columns=list(ADMIN_ID_COLS))

    #admission_type_name AND admission_source_name - Unknown
    not_informative = {"Not Mapped": "Unknown", "Not Available": "Unknown"}

    for col in ["admission_type_name", "admission_source_name"]:
        out[col] = out[col].replace(not_informative).fillna("Unknown")

    #Admission Type Name - Others
    is_other_msk = {
        "Trauma Center": "Others",
        "Newborn": "Others"
    }

    out["admission_type_name"] = out["admission_type_name"].replace(is_other_msk).fillna("Unknown")

    #Admision Source Name - Transfer from
    is_transfer = out["admission_source_name"].str.contains("Transfer from", case=False)
    out.loc[is_transfer, "admission_source_name"] = "Transfer from a healthcare facility"

    #Admision Source Name - Others

    is_other_msk = {
        "HMO Referral": "Others",
        "Court/Law Enforcement": "Others",
        "Extramural Birth": "Others",
        "Normal Delivery": "Others",
        "Sick Baby": "Others"
    }

    out["admission_source_name"] = out["admission_source_name"].replace(is_other_msk).fillna("Unknown")

    #Disharge Disposition Name - Others
    col = "discharge_disposition_name"

    is_other_msk = {
        # "Left AMA": "Others",
        "Court/Law Enforcement": "Others",
        "Admitted as an inpatient to this hospital": "Others",
        "Normal Delivery": "Others",
        "Still patient or expected to return for outpatient services": "Others"
    }

    out[col] = out[col].replace(is_other_msk).fillna("Unknown")


    out[col] = out[col].replace("Not Mapped", "Unknown").fillna("Unknown")
    is_expired = out[col].str.contains("expired|hospice", case=False)
    out.loc[is_expired, col] = "Expired/Hospice"

    for col in ["medical_specialty", "payer_code"]:
        out[col] = out[col].fillna("Unknown")
    return out


# Inputs of the utilization features.
UTILIZATION_INPUT_COLS = [
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "num_lab_procedures",
    "time_in_hospital",
]


def add_utilization_features(df):
    """Add total_prior_visits, lab_procedures_per_day and is_prior_inpatient.

    Called after the caps (in `LearnedPreprocessor.transform`), as in the notebook.

    Raises:
        KeyError: if an input column is missing.
        ValueError: if time_in_hospital is 0 or missing (no silent division by zero).
    """
    missing = [col for col in UTILIZATION_INPUT_COLS if col not in df.columns]
    if missing:
        raise KeyError(f"add_utilization_features: missing columns {missing}")
    days = df["time_in_hospital"]
    bad_days = days.isna() | (days == 0)
    if bad_days.any():
        raise ValueError(
            f"add_utilization_features: time_in_hospital is 0 or missing in "
            f"{int(bad_days.sum())} rows (index {df.index[bad_days][:5].tolist()} ...)"
        )

    out:pd.DataFrame = df.copy()
    visits = ["number_outpatient", "number_emergency", "number_inpatient"]
    out["total_prior_visits"] = out[visits].sum(axis=1).astype(int)
    out["lab_procedures_per_day"] = out["num_lab_procedures"] / out["time_in_hospital"]
    out["is_prior_inpatient"] = (out["number_inpatient"] > 0).astype(int)
    return out


def build_clean_table(df_raw, id_maps, drop_expired=True):
    """Apply every fixed-rule block in order and return (X, y).

    y is the raw 3-class readmitted column. If drop_expired, expired / hospice encounters
    are removed first, on the raw ids, because they cannot be readmitted. patient_nbr stays
    in X for the grouped split only; it is not a model input.

    Args:
        df_raw: the raw table (na_values="?", keep_default_na=False), indexed by encounter_id.
        id_maps: the dict from `load_id_maps`.
        drop_expired: remove the expired / hospice encounters (default True).

    Raises:
        ValueError: if the index has duplicates, or X and y end with different indexes.
    """
    if not df_raw.index.is_unique:
        dups = df_raw.index[df_raw.index.duplicated()].unique()[:5].tolist()
        raise ValueError(f"build_clean_table: duplicated index values, e.g. {dups}")

    X = df_raw.drop(columns=TARGET_COL)
    y = df_raw[TARGET_COL].copy()

    if drop_expired:
        keep = ~X["discharge_disposition_id"].isin(EXPIRED_HOSPICE_IDS)
        X, y = X[keep], y[keep]

    X = preprocess_demographics(X)
    X = preprocess_diagnoses(X)
    X = preprocess_labs(X)
    X = preprocess_medication_summary(X)
    X = preprocess_medications(X)
    X = preprocess_admin(X, id_maps)

    if not X.index.equals(y.index):
        raise ValueError("build_clean_table: X and y do not have the same index")
    return X, y


def make_target(y):
    """Binary target: 1 = readmitted within 30 days ("<30"), 0 = ">30" or "NO".

    Raises:
        ValueError: on any other or missing value.
    """
    expected = ["NO", ">30", POSITIVE_CLASS]
    unexpected = ~y.isin(expected)
    if unexpected.any():
        bad = sorted(map(str, y[unexpected].unique()))
        raise ValueError(f"make_target: unexpected values {bad}; expected one of {expected}")
    return (y == POSITIVE_CLASS).astype(int)


def split_by_patient(X, y, groups, val_size=0.2, test_size=0.2, random_state=SEED):
    """Split X and y into train / validation / test (default 60/20/20), grouped by patient.

    Each patient's encounters go to one set only, so the model is never scored on patients
    it has already seen (leakage). The shares are of patients, so row shares are close but
    not exact.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test.

    Raises:
        ValueError: if the indexes differ or the sizes are not valid.
    """
    if not (y.index.equals(X.index) and groups.index.equals(X.index)):
        raise ValueError("split_by_patient: X, y and groups must have the same index")
    if not (0 < val_size < 1 and 0 < test_size < 1 and val_size + test_size < 1):
        raise ValueError(
            f"split_by_patient: need 0 < val_size, test_size and val_size + test_size < 1, "
            f"got {val_size}, {test_size}"
        )

    rows = np.arange(len(X))
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    rest, test = next(outer.split(rows, groups=groups))
    inner = GroupShuffleSplit(
        n_splits=1, test_size=val_size / (1 - test_size), random_state=random_state
    )
    train, val = next(inner.split(rest, groups=groups.iloc[rest]))
    train, val = rest[train], rest[val]
    train, val, test = np.sort(train), np.sort(val), np.sort(test)

    return (
        X.iloc[train], X.iloc[val], X.iloc[test],
        y.iloc[train], y.iloc[val], y.iloc[test],
    )


# The 5 columns the notebook caps at the 99th percentile (Henrique's outlier cell).
CAP_COLS = (
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "num_lab_procedures",
    "num_medications",
)

# Discharge names grouped when rare, and the group they go to (notebook's wording).
DISCHARGE_GROUP_PATTERN = r"discharged|transferred"
DISCHARGE_GROUP_NAME = "Discharged to another health institution"


class LearnedPreprocessor(BaseEstimator, TransformerMixin):
    """Preprocessing steps learned from the training set only.

    1. Caps cap_cols at their 99th percentile, limiting extreme counts without dropping rows.
    2. Categories below 1% of rows in rare_cols -> "Other" (medical_specialty has 70+ values).
    3. Small discharge names matching "discharged|transferred" -> one group (the same share
       as the notebook's "fewer than 3,000 rows").
    4. Adds the utilization features, after the caps.

    Fitted on train only, so validation and test do not influence the cut-offs; a category
    not seen in train is treated as rare. Scaling is left to the model pipelines.

    Attributes (after fit):
        caps_, kept_categories_, discharge_kept_, discharge_grouped_.
    """

    def __init__(
        self,
        cap_cols=CAP_COLS,
        cap_quantile=0.99,
        rare_cols=("medical_specialty", "payer_code"),
        rare_min_share=0.01,
        discharge_min_share=3000 / 101766,
    ):
        self.cap_cols = cap_cols
        self.cap_quantile = cap_quantile
        self.rare_cols = rare_cols
        self.rare_min_share = rare_min_share
        self.discharge_min_share = discharge_min_share

    def fit(self, X, y=None):
        """Learn the caps, the kept categories and the discharge grouping from X (train)."""
        self.caps_ = {col: X[col].quantile(self.cap_quantile) for col in self.cap_cols}

        self.kept_categories_ = {}
        for col in self.rare_cols:
            pct = (X[col].value_counts(dropna=False) / len(X) * 100).round(2)
            self.kept_categories_[col] = sorted(pct[pct >= self.rare_min_share * 100].index)

        share = X["discharge_disposition_name"].value_counts() / len(X)
        matching = share[share.index.str.contains(DISCHARGE_GROUP_PATTERN, case=False)]
        self.discharge_kept_ = sorted(matching[matching >= self.discharge_min_share].index)
        self.discharge_grouped_ = sorted(matching[matching < self.discharge_min_share].index)
        return self

    def transform(self, X):
        """Apply the learned steps to X, then add the utilization features."""
        check_is_fitted(self, "caps_")
        out:pd.DataFrame = X.copy()
        for col, cap in self.caps_.items():
            out[col] = out[col].clip(upper=cap)
        for col, kept in self.kept_categories_.items():
            out.loc[~out[col].isin(kept), col] = "Other"

        col = "discharge_disposition_name"
        rare_name = out[col].str.contains(DISCHARGE_GROUP_PATTERN, case=False) & ~out[col].isin(
            self.discharge_kept_
        )
        out.loc[rare_name, col] = DISCHARGE_GROUP_NAME
        return add_utilization_features(out)
