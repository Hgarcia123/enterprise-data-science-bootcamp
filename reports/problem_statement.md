# Problem statement

**Project:** Predicting early hospital readmission of diabetic patients
**Group:** EDSB26_9 — Henrique Garcia (20251984), Paulo Tavares (20250301), Sofia Cardoso (20250311)
**Status:** final, 6 Dec 2026

## 1. Context

We report to the **Director of Care Quality** of a hospital network. The network has
**limited follow-up resources at discharge** (calls, nurse visits, early appointments) and
cannot give them to every patient. It wants to direct them to the patients most likely to
come back soon.

## 2. The question

> At the moment of hospital discharge, how likely is this patient to be readmitted as an
> inpatient in **less than 30 days**, and which patients should receive follow-up first?

## 3. Target

| | |
|---|---|
| Positive class (1) | `readmitted == "<30"`: readmitted in less than 30 days |
| Negative class (0) | `readmitted == ">30"` or `"NO"` |
| Base rate, full data | 11,357 of 101,766 encounters (11.16%) |
| Base rate, modelling data | 11,314 of 99,343 encounters (11.39%), after the exclusion in section 5 |

`>30` is treated as negative because the Director's question is specifically about
30-day readmissions, the window hospitals are measured and penalised on.

## 4. Data

- **Source:** UCI *Diabetes 130-US Hospitals for Years 1999–2008* (`diabetic_data.csv`, `IDS_mapping.csv`), supplied with the course.
- **Unit:** one row per hospital encounter. 101,766 encounters from 71,518 patients; a patient can appear more than once.
- **Only information known at discharge** is used as input. See [`data_audit.md`](data_audit.md) for the column-by-column decisions.

## 5. Scope

- **Patients who died or were discharged to hospice are out of scope** (discharge IDs 11, 13,
  14, 19, 20, 21; 2,423 encounters). They cannot meaningfully be readmitted (1.8% were,
  against 11.16% overall), so they are removed before modelling, as in Strack et al. (2014).
- **In use, these patients are simply not scored.** This is a business rule applied before
  the model, not something the model decides.
- The exclusion is a setting in the code (`drop_expired`), so the model can also be trained
  with these patients kept and the two results compared.
- **Compared on validation:** keeping them gives the same ranking (PR-AUC 0.224 vs 0.223) and
  the kept model flags none of them anyway, so they stay excluded.

## 6. What the model is, and is not

- It **estimates the risk** of an observed outcome: a recorded return within 30 days.
- It does **not** show that extra follow-up *causes* fewer readmissions. Proving that would need an experiment.
- Readmissions to hospitals outside the source records are not observed.
- **Gender: a gap seen on validation, not confirmed on test.** Gender is not an input. On
  validation the model flagged more women than men (36.5% vs 31.3%) and caught more of their
  early readmissions (recall 59.7% vs 50.0%). On the test set, scored once, recall is the same
  for both (54.7% vs 55.0%) and the gap in the share flagged is smaller (34.2% vs 31.7%). It is
  reported as a result to keep monitoring in use, not as a property of the model.

## 7. How success is measured

The measures were fixed before training. No numeric target was set in advance, so the
results are reported against the dummy baseline and in the hospital's terms.

| Measure | Definition | How it is used |
|---|---|---|
| Business metric | Share of all <30-day readmissions caught among the discharges the model flags (recall), and follow-ups per readmission caught, at the agreed threshold (0.5, about a third of discharges) | Reported on validation to agree the threshold, then once on test |
| Technical metric | PR-AUC (suits an 11% positive class better than accuracy); ROC-AUC for reference | Models compared and settings chosen on validation; reported once on test |
| Baseline | `DummyClassifier(strategy="prior")`: every patient gets the base rate (PR-AUC = the base rate) | Must be beaten |

Accuracy is not used: a model that flags nobody is already about 88.6% accurate.

**Final results** (random forest, test set scored once on 6 Dec, threshold 0.5): PR-AUC **0.223**
against **0.117** for the dummy baseline (about 1.9×), ROC-AUC **0.672** against 0.5. It flags
**6,568 discharges (33.0%)** and catches **54.8%** of early readmissions (1,279 of 2,332), with a
precision of **19.5%** against the 11.7% base rate (F1 0.287): **5.1 follow-ups per readmission
caught**. On validation it scored ROC-AUC 0.665 and PR-AUC 0.223, so the model generalises.

## 8. Assumptions and constraints

- **Final model:** random forest (team decision, 6 Dec).
- **Decision threshold: 0.5** (team decision, 6 Dec). On validation it flags **34.1%** of
  discharges (6,785 of 19,894) and catches **55.3%** of early readmissions (1,259 of 2,275)
  with a precision of **18.6%** (5.4 follow-ups per readmission caught). **Assumption:** the
  hospital network can follow up about a third of discharges. The forest is not calibrated, so its scores rank patients but are not
  a real risk percentage.
- **Evaluation:** train / validation / test split of 60 / 20 / 20, grouped by `patient_nbr`
  so no patient is in two sets (seed 81). The model is chosen on validation; the test set is
  used once, at the end.

  | Set | Encounters | Patients | <30 rate |
  |---|---|---|---|
  | Train | 59,564 | 41,994 | 11.26% |
  | Validation | 19,894 | 13,998 | 11.44% |
  | Test | 19,885 | 13,998 | 11.73% |

- **No look-ahead:** every value learned from data (outlier caps, frequent-category lists)
  is learned on the training set only, and so is feature selection.
- **Fairness:** `race` and `gender` are **not model inputs**. Neither is associated with
  early readmission on train (p = 0.033 and 0.46, above the Bonferroni cut-off), and both are
  sensitive. They stay in the data so that the model's results (e.g. the business metric and
  PR-AUC) can be **checked by group** (results in [`data_audit.md`](data_audit.md), section 15).

## 9. Deliverables

- A model and its decision threshold, with the business metric above.
- A Gradio demo: for one discharge, whether the model flags it for follow-up (the forest's scores rank patients but are not a calibrated risk %).
- A presentation for the Director (≤ 30 slides, IBCS style).
