"""Tests for src/preprocessing.py: one test per function, on small handmade tables.

Run them from the project folder with:

    python -m unittest
"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.preprocessing import (
    CAP_COLS,
    DRUG_COLS,
    MED_DROP,
    MED_KEEP,
    LearnedPreprocessor,
    add_utilization_features,
    build_clean_table,
    load_id_maps,
    make_target,
    preprocess_admin,
    preprocess_demographics,
    preprocess_diagnoses,
    preprocess_labs,
    preprocess_medication_summary,
    preprocess_medications,
    split_by_patient,
)


def raw_encounters():
    """Five raw encounters with every column the pipeline needs, and tiny id maps.

    803 (discharge 11, expired) and 805 (discharge 13, hospice) are the rows
    drop_expired removes. The index is not sorted, so alignment is by encounter_id.
    """
    id_maps = {
        "admission_type_id": pd.Series({1: "Emergency", 6: None}),
        "admission_source_id": pd.Series({7: "Emergency Room", 4: "Transfer from a hospital"}),
        "discharge_disposition_id": pd.Series(
            {1: "Discharged to home", 11: "Expired", 13: "Hospice / home", 18: None}
        ),
    }
    raw = {
        "patient_nbr": [10, 20, 20, 30, 40],
        "race": ["Caucasian", None, "AfricanAmerican", "Asian", "Other"],
        "gender": ["Female", "Male", "Male", "Unknown/Invalid", "Female"],
        "age": ["[70-80)", "[50-60)", "[50-60)", "[0-10)", "[90-100)"],
        "weight": [None, "[75-100)", None, None, None],
        "admission_type_id": [1, 6, 1, 1, 6],
        "discharge_disposition_id": [1, 11, 18, 1, 13],
        "admission_source_id": [7, 4, 7, 7, 4],
        "time_in_hospital": [3, 5, 1, 2, 8],
        "payer_code": ["MC", None, "BC", None, "SP"],
        "medical_specialty": [None, "Cardiology", None, "Surgery-General", None],
        "num_lab_procedures": [40, 60, 10, 30, 70],
        "num_procedures": [0, 1, 2, 0, 3],
        "num_medications": [10, 20, 5, 8, 15],
        "number_outpatient": [0, 1, 0, 2, 0],
        "number_emergency": [0, 0, 1, 0, 0],
        "number_inpatient": [1, 0, 0, 3, 0],
        "diag_1": ["428", "250.83", "V57", None, "E888"],
        "diag_2": ["250", "786", "414", "715", "996"],
        "diag_3": [None, "401", "250.01", "599", "162"],
        "number_diagnoses": [9, 16, 5, 10, 7],
        "max_glu_serum": ["None", ">200", "None", "Norm", "None"],
        "A1Cresult": [">8", "None", "None", "Norm", ">7"],
        "change": ["Ch", "No", "No", "Ch", "No"],
        "diabetesMed": ["Yes", "Yes", "No", "Yes", "Yes"],
        "readmitted": ["<30", "NO", ">30", "<30", "NO"],
    }
    for drug in DRUG_COLS:
        raw[drug] = ["No"] * 5
    raw["insulin"] = ["Up", "Steady", "No", "Down", "Steady"]
    raw["metformin"] = ["Steady", "No", "No", "No", "No"]
    raw["acarbose"] = ["No", "No", "No", "Steady", "No"]  # a MED_DROP drug
    index = pd.Index([804, 803, 801, 802, 805], name="encounter_id")
    return pd.DataFrame(raw, index=index), id_maps


class TestPreprocessing(unittest.TestCase):
    """One test per preprocessing function."""

    def test_preprocess_demographics(self):
        """Age encoded once (0-9); already-encoded ages raise; weight dropped, no weight_recorded."""
        df = pd.DataFrame(
            {
                "race": [None, "Caucasian"],
                "gender": ["Unknown/Invalid", "Male"],
                "age": ["[0-10)", "[90-100)"],
                "weight": ["[50-75)", None],
            },
            index=pd.Index([1, 2], name="encounter_id"),
        )
        out = preprocess_demographics(df)
        self.assertEqual(out["age"].tolist(), [0, 9])
        self.assertEqual(out["race"].tolist(), ["Unknown", "Caucasian"])
        self.assertEqual(out["gender"].tolist(), ["Unknown", "Male"])
        self.assertNotIn("weight", out.columns)
        self.assertNotIn("weight_recorded", out.columns)
        with self.assertRaises(ValueError):
            preprocess_demographics(out.assign(weight=None))  # ages already 0-9

    def test_preprocess_diagnoses(self):
        """ICD-9 codes grouped (missing, V codes, 250.xx), raw columns dropped, cap at 10."""
        df = pd.DataFrame(
            {
                "diag_1": ["428", "250.83", None],
                "diag_2": ["V57", "786", "715"],
                "diag_3": ["E888", "162", "599"],
                "number_diagnoses": [9, 16, 10],
            }
        )
        out = preprocess_diagnoses(df)
        self.assertEqual(out["diag_1_group"].tolist(), ["Circulatory", "Diabetes", "Missing"])
        self.assertEqual(out["diag_2_group"].tolist(), ["Other", "Respiratory", "Musculoskeletal"])
        self.assertEqual(out["diag_3_group"].tolist(), ["Other", "Neoplasms", "Genitourinary"])
        self.assertEqual(out["number_diagnoses"].tolist(), [9, 10, 10])
        for col in ["diag_1", "diag_2", "diag_3"]:
            self.assertNotIn(col, out.columns)

    def test_preprocess_labs(self):
        """"None" and missing -> "Not measured"; measured results unchanged."""
        df = pd.DataFrame({"max_glu_serum": ["None", ">300", None], "A1Cresult": [">7", "None", "Norm"]})
        out = preprocess_labs(df)
        self.assertEqual(out["max_glu_serum"].tolist(), ["Not measured", ">300", "Not measured"])
        self.assertEqual(out["A1Cresult"].tolist(), [">7", "Not measured", "Norm"])

    def test_preprocess_medication_summary(self):
        """Ch/Yes -> 1, No -> 0; an unexpected value raises ValueError naming it."""
        df = pd.DataFrame({"change": ["Ch", "No"], "diabetesMed": ["Yes", "No"]})
        out = preprocess_medication_summary(df)
        self.assertEqual(out["change"].tolist(), [1, 0])
        self.assertEqual(out["diabetesMed"].tolist(), [1, 0])
        with self.assertRaises(ValueError) as ctx:
            preprocess_medication_summary(df.assign(change=["Ch", "Maybe"]))
        self.assertIn("Maybe", str(ctx.exception))

    def test_preprocess_medications(self):
        """4 features from all 23 drugs; the 15 MED_DROP columns gone, MED_KEEP kept."""
        df = pd.DataFrame({drug: ["No", "No"] for drug in DRUG_COLS})
        df.loc[0, ["insulin", "metformin", "acarbose"]] = ["Up", "Steady", "Steady"]
        df.loc[1, "insulin"] = "Steady"
        out = preprocess_medications(df)
        self.assertEqual(out["n_meds_taken"].tolist(), [3, 1])
        self.assertEqual(out["n_dose_changes"].tolist(), [1, 0])
        self.assertEqual(out["n_other_meds"].tolist(), [1, 0])  # acarbose is a MED_DROP drug
        self.assertEqual(out["on_insulin_only"].tolist(), [0, 1])
        self.assertEqual(len(MED_DROP), 15)
        self.assertFalse(set(MED_DROP) & set(out.columns))
        self.assertTrue(set(MED_KEEP) <= set(out.columns))

    def test_load_id_maps(self):
        """The 3 tables are read; the last row of the last table (no blank row after it) is kept."""
        text = (
            "admission_type_id,description\n1,Emergency\n6,NULL\n,\n"
            "discharge_disposition_id,description\n1,Discharged to home\n,\n"
            "admission_source_id,description\n1, Physician Referral\n26,Transfer from Hospice\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ids.csv"
            path.write_text(text)
            maps = load_id_maps(path)
        self.assertEqual(set(maps), {"admission_type_id", "discharge_disposition_id", "admission_source_id"})
        self.assertEqual(maps["admission_source_id"][26], "Transfer from Hospice")
        self.assertEqual(maps["admission_source_id"][1], "Physician Referral")  # stripped
        self.assertTrue(pd.isna(maps["admission_type_id"][6]))  # NULL -> missing

    def test_preprocess_admin(self):
        """encounter_id index kept; ids replaced by names with the fixed rules."""
        raw, id_maps = raw_encounters()
        cols = ["admission_type_id", "admission_source_id", "discharge_disposition_id",
                "medical_specialty", "payer_code"]
        out = preprocess_admin(raw[cols], id_maps)
        pd.testing.assert_index_equal(out.index, raw.index)
        self.assertEqual(out.loc[803, "admission_type_name"], "Unknown")  # NULL description
        self.assertEqual(out.loc[803, "admission_source_name"], "Transfer from a healthcare facility")
        self.assertEqual(out.loc[803, "discharge_disposition_name"], "Expired/Hospice")
        self.assertEqual(out.loc[804, "medical_specialty"], "Unknown")
        self.assertNotIn("admission_type_id", out.columns)

    def test_add_utilization_features(self):
        """The 3 formulas; time_in_hospital 0 raises ValueError."""
        df = pd.DataFrame(
            {
                "number_outpatient": [1, 0],
                "number_emergency": [2, 0],
                "number_inpatient": [3, 0],
                "num_lab_procedures": [40, 9],
                "time_in_hospital": [4, 3],
            }
        )
        out = add_utilization_features(df)
        self.assertEqual(out["total_prior_visits"].tolist(), [6, 0])
        self.assertEqual(out["lab_procedures_per_day"].tolist(), [10.0, 3.0])
        self.assertEqual(out["is_prior_inpatient"].tolist(), [1, 0])
        with self.assertRaises(ValueError):
            add_utilization_features(df.assign(time_in_hospital=[4, 0]))

    def test_build_clean_table(self):
        """Expired/hospice (803, 805) removed from X and y together; X and y aligned; target out of X."""
        raw, id_maps = raw_encounters()
        X, y = build_clean_table(raw, id_maps)
        self.assertEqual(sorted(X.index), [801, 802, 804])
        pd.testing.assert_index_equal(X.index, y.index)
        self.assertEqual(y.loc[804], "<30")
        self.assertEqual(y.loc[801], ">30")
        self.assertNotIn("readmitted", X.columns)
        self.assertEqual(X.loc[804, "age"], 7)  # every block applied: one value from demographics

    def test_make_target(self):
        """<30 -> 1; >30 and NO -> 0."""
        y = pd.Series(["<30", ">30", "NO"], index=[3, 2, 1], name="readmitted")
        self.assertEqual(make_target(y).tolist(), [1, 0, 0])

    def test_split_by_patient(self):
        """No patient in two sets; every row in exactly one set."""
        patients = [1, 1, 1, 2, 3, 3, 4, 5, 5, 5, 5, 6, 7, 7, 8, 9, 9, 10, 10, 2]
        X = pd.DataFrame({"patient_nbr": patients}, index=pd.Index(range(900, 920), name="encounter_id"))
        y = pd.Series([i % 3 == 0 for i in range(20)], index=X.index).astype(int)
        X_tr, X_va, X_te, *_ = split_by_patient(X, y, X["patient_nbr"])
        tr, va, te = (set(part["patient_nbr"]) for part in (X_tr, X_va, X_te))
        self.assertFalse(tr & va or tr & te or va & te)
        self.assertEqual(sorted(list(X_tr.index) + list(X_va.index) + list(X_te.index)), list(X.index))

    def test_learned_preprocessor(self):
        """Caps learned from train only (val's 1000 is clipped to 10); unseen category -> "Other"."""
        n = 10
        train = pd.DataFrame({col: range(1, n + 1) for col in CAP_COLS})  # max 10
        train = train.assign(
            time_in_hospital=2,
            medical_specialty=["Cardiology"] * 6 + ["Surgery"] * 4,
            payer_code=["MC"] * 6 + ["BC"] * 4,
            discharge_disposition_name="Discharged to home",
        )
        val = train.head(1).assign(**{col: 1000 for col in CAP_COLS}, medical_specialty="Oncology")
        prep = LearnedPreprocessor(cap_quantile=1.0, rare_min_share=0.2).fit(train)
        out = prep.transform(val)
        self.assertEqual(prep.caps_, {col: 10 for col in CAP_COLS})
        for col in CAP_COLS:
            self.assertEqual(out[col].iloc[0], 10)
        self.assertEqual(out["medical_specialty"].iloc[0], "Other")


if __name__ == "__main__":
    unittest.main()
