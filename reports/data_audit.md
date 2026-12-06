# Data audit

Every decision taken on the data, by block: what we found, what we did, and why.
Automated profiles are in [`generated/`](generated/) (created by the EDA notebooks; not in Git).

**Status:** final, 6 Dec 2026. Sections 1–4 and 13 cover the whole pipeline; sections 5–12
cover each block of columns; section 14 the feature selection; section 15 the models, the
final random forest and its test result.

Rule used throughout: **fixed rules** (a mapping, a formula, a filter) may run on all rows;
**learned steps** (a percentile, a list of frequent categories, an encoder, a scaler) are
fitted on the training set only and then applied, unchanged, to validation and test.

---

## 1. Data loading

| Decision | Why |
|---|---|
| `pd.read_csv(..., na_values="?", keep_default_na=False)` | `?` marks missing values in the source. `keep_default_na=False` stops pandas reading the text `None` (in `A1Cresult`, `max_glu_serum`) as missing: there it means "test not done" |
| `encounter_id` as the index, checked unique | One row per encounter; keeps every block joinable by the same key |
| Target held apart in `y` (a Series) | Prevents it being transformed or leaking into the features by accident; scikit-learn expects a one-dimensional target |
| `IDS_mapping.csv` read as its 3 tables, all rows kept | The file holds 3 lookup tables separated by blank rows. The notebook's reader dropped the last row of the last table (admission source 26); no encounter uses it |

## 2. Rows removed

| Rows | Count | Why |
|---|---|---|
| `discharge_disposition_id` in 11, 13, 14, 19, 20, 21 (expired / hospice) | 2,423 (11: 1,642 · 13: 399 · 14: 372 · 19: 8 · 20: 2 · 21: 0) | These patients died or went to hospice: they cannot meaningfully be readmitted (43 were, 1.8%). Keeping them teaches the model an outcome that cannot happen. Team decision |

- Removed **first**, from the raw IDs, before any other step, so the learned steps and the
  split only see rows that stay.
- Effect: 101,766 → 99,343 encounters, 71,518 → 69,990 patients; <30 rate 11.16% → 11.39%.
- It is a setting (`drop_expired=True`), so the model can be retrained with these rows kept
  and the results compared.

## 3. Leakage check

| Column | Risk | Decision |
|---|---|---|
| `readmitted` | It is the outcome | Held apart as `y` |
| `patient_nbr` | Repeats across encounters; as a feature the model would memorise patients | Kept only to group the split; not a feature |
| `encounter_id` | Unique per row | Index, not a feature |

All other columns describe the patient, the current stay or the year before it, so they are known at discharge; none records anything that happens after it.

## 4. Train / validation / test split

- **60 / 20 / 20, grouped by `patient_nbr`** (`GroupShuffleSplit`, seed 81): every patient's
  encounters land in one set only, so the model is never tested on a patient it has seen.
  Team decision.
- The 60/20/20 is by patient, so the row shares are close to it but not exact.

| Set | Encounters | Patients | % of rows | <30 rate |
|---|---|---|---|---|
| Train | 59,564 | 41,994 | 59.96% | 11.26% |
| Validation | 19,894 | 13,998 | 20.03% | 11.44% |
| Test | 19,885 | 13,998 | 20.02% | 11.73% |

Patients in two sets: 0. Every set is within 0.5 pp of the overall rate.

**Learned on train only** (`LearnedPreprocessor`): the outlier caps, the frequent-category
lists for `medical_specialty` and `payer_code`, and the discharge grouping. Check: fitted on
all rows, it reproduces the original notebook exactly; fitted on train only, one cap moves
(`num_lab_procedures` 85 → 84) and every category list is the same. Feature selection
followed the same rule (train only, or cross-validation inside train).

---

## 5. Identifiers — _owner: Sofia_

| Column | Decision | Why |
|---|---|---|
| `encounter_id` | Index, not a feature | Unique per row; no predictive meaning |
| `patient_nbr` | Kept only for the grouped split | Repeats across encounters; as a feature it would let the model memorise patients |

## 6. Sociodemographic — _owner: Sofia_

| Column | Decision | Why |
|---|---|---|
| `race` | Missing (2.2%) → `Unknown` | Sensitive attribute; not imputed |
| `gender` | `Unknown/Invalid` (3 rows) → `Unknown`, kept | Gender is not inferred from other columns |
| `age` | Ordered codes 0–9, encoded once (the code stops if a value is already encoded) | Only 10-year bands are available; keeps their order. The notebook encoded age twice, which turned every value into −1 |
| `weight` | Dropped; no `weight_recorded` flag (team decision, 4 Dec) | 96.9% missing; the "recorded" flag showed no link with early readmission on train (p = 0.97), so neither is kept |

_[to complete: findings, link to profile]_

## 7. Diagnoses — _owner: Sofia_

| Column | Decision | Why |
|---|---|---|
| `diag_1`, `diag_2`, `diag_3` | Grouped into 9 categories (Strack et al., 2014); raw codes dropped after grouping | 700+ codes each |
| `number_diagnoses` | Capped at 10 | Values 10–16 occur in 115 encounters, likely a recording limit |

_[to complete]_

## 8. Lab results — _owner: Sofia_

| Column | Decision | Why |
|---|---|---|
| `max_glu_serum`, `A1Cresult` | `None` → `Not measured`, kept as a category | 95% and 83% not measured; whether a test was ordered may itself be informative |

## 9. Medication summary — _owner: Sofia_

| Column | Decision | Why |
|---|---|---|
| `change` | `Ch`/`No` → 1/0; any other value stops the code | Binary. Failing loudly beats a silent missing value |
| `diabetesMed` | `Yes`/`No` → 1/0; not a model input (agreed in PR review, section 14) | Identical to `n_meds_taken > 0` on all 101,766 encounters (see section 10) |

---

## 10. Medications — _owner: Paulo_

**Columns:** the 23 drug columns, `metformin` → `metformin-pioglitazone`. Each records whether
the drug was not prescribed (`No`), kept at the same dose (`Steady`), increased (`Up`) or
decreased (`Down`) during the encounter.
**Code:** `src/preprocessing.py` (`preprocess_medications`), tested in `tests/test_preprocessing.py`.
**Profile:** [`generated/profile-report-diabetes-medications.html`](generated/profile-report-diabetes-medications.html).

### Findings

- No missing values; only the four levels above.
- Usage is very uneven: insulin in 54,383 encounters (53%), metformin in 19,988 (20%);
  9 drugs have fewer than 40 users and `examide`, `citoglipton` have none.
- Profiling flags 2 columns as constant and 20 of 23 as highly imbalanced (all but insulin).
  The imbalance flag also covers metformin, so it cannot be the drop rule.

### Decisions

| Columns | Decision | Why |
|---|---|---|
| `insulin`, `metformin`, `glipizide`, `glyburide`, `pioglitazone`, `rosiglitazone`, `glimepiride`, `repaglinide` (8) | Kept as categorical (`No`/`Steady`/`Up`/`Down`); one-hot encoded in the model pipeline | Each taken in ≥ 1% of encounters (≥ 1,018) |
| 13 rare drugs + `examide`, `citoglipton` (15) | Dropped as columns | < 1% of encounters: too few users to estimate a reliable rate per level. The cut falls in a natural gap: 1,539 users (repaglinide) vs 706 (glyburide-metformin) |
| `n_meds_taken` (new) | Number of the 23 drugs taken | Treatment complexity; keeps the dropped drugs' information |
| `n_dose_changes` (new) | Number of drugs at `Up` or `Down` | Dose changes were linked to readmission for insulin |
| `n_other_meds` (new) | Number of the 15 dropped drugs taken | Checks that the dropped drugs carry no signal |
| `on_insulin_only` (new) | 1 if insulin is the only diabetes drug | Insulin-alone patients form a distinct risk group |

The 1% rule uses usage counts only, not the target. It was also rechecked on the training
rows alone and keeps the same 8 drugs (repaglinide 1.55% vs glyburide-metformin 0.73%), so
learning it on all rows changes nothing. Features are built **before** the drop, from all 23 drugs.

### Link with <30-day readmission

Rate per level, 95% Wilson intervals, one chi-square test per drug, Bonferroni cut-off
p < 0.05 / 8 = 0.0063.

| Drug | No | Steady | Up | Down | p-value |
|---|---|---|---|---|---|
| insulin | 10.0% | 11.1% | 13.0% | 13.9% | 4e-41 |
| metformin | 11.5% | 9.7% | 8.2% | 12.0% | 1e-12 |

The other 6 kept drugs do not pass the cut-off. Of the new features, `on_insulin_only`
(12.9% vs 10.4%), `n_dose_changes` and `n_meds_taken` pass p < 0.0125; `n_other_meds` does
not (p = 0.21), which supports the drop rule.

### Caveats

- **Metformin's lower rate is most likely confounding:** it is withheld from sicker patients
  (kidney or heart failure). It must not be presented as protective.
- **Overlap with the medication summary:** `n_meds_taken > 0` is identical to `diabetesMed`;
  `n_dose_changes > 0` is a strict subset of `change` (81% agreement), because `change` also
  covers switching drugs. 85% of dose changes are insulin `Up`/`Down`.
- **p-values are optimistic:** encounters are not independent (71,518 patients).
- **Sensitivity:** without expired/hospice discharges, insulin rates move up 0.2–0.3 pp and
  metformin users barely change; conclusions hold.

---

## 11. Administrative data — _owner: Henrique_

| Column | Decision | Why |
|---|---|---|
| `admission_type_id`, `admission_source_id`, `discharge_disposition_id` | Decoded with `IDS_mapping.csv` into `_name` columns (the `_id` columns are dropped); treated as categories; `Not Mapped` / `Not Available` / missing → `Unknown` (discharge `Unknown/Invalid` → `Unknown` approved, not yet in the code) | IDs are codes, not quantities |
| `admission_source_name` | Every "Transfer from…" → `Transfer from a healthcare facility` | Many small transfer categories with the same meaning |
| `discharge_disposition_name` | Expired / hospice names → `Expired/Hospice` (only matters with `drop_expired=False`); discharge and transfer destinations with < 2.95% of training rows grouped together (learned on train) | 30 destinations, most of them small. The notebook's "< 3,000 rows" is kept as a share (3,000 / 101,766), because the training set has only 60% of the rows |
| `medical_specialty` | Missing → `Unknown`; categories < 1% of training rows → `Other` (learned on train; 10 kept) | 72 values, 49% missing |
| `payer_code` | Missing → `Unknown`; categories < 1% of training rows → `Other` (learned on train; 10 kept) | 40% missing; no lookup table, codes kept as is. Kept as an input (team decision; it passes the chi-square test, section 14) |

Categories that appear only in validation or test (5 specialties, payer `FR`) become `Other`.

_[to complete: findings]_

## 12. Utilization history and current stay — _owner: Henrique_

| Column | Decision | Why |
|---|---|---|
| `number_outpatient`, `number_emergency`, `number_inpatient`, `num_lab_procedures`, `num_medications` | Capped at the 99th percentile of the training set (5 / 3 / 6 / 84 / 43) | Heavily right-skewed. Capped, not removed: high prior-inpatient counts are the highest-risk patients (8.4% readmitted at 0 visits, 36.4% at 5+) |
| `total_prior_visits` (new) | outpatient + emergency + inpatient, after the caps | Overall prior utilisation. Built after the caps, as in the notebook: this changes 2.4% of rows and the maximum from 80 to 14 |
| `lab_procedures_per_day` (new) | `num_lab_procedures / time_in_hospital`, after the caps | Intensity of care (`time_in_hospital` is never 0) |
| `is_prior_inpatient` (new) | 1 if `number_inpatient > 0` | Any previous admission |
| Scaling | Not in the preprocessing; done inside the model pipelines, fitted on train, only for models that need it | Distance-based and linear models are scale-sensitive; tree models are not |

_[to complete: findings]_

---

## 13. Code and verification

- **One pipeline:** `build_clean_table` (fixed rules) → `make_target` → `split_by_patient` →
  `LearnedPreprocessor` (fitted on train). Output: train / validation / test tables of
  39 columns each, same columns and types, no missing values.
- **Tests:** 12 unit tests on small handmade tables (`python -m unittest`), one per preprocessing
  function (reduced from 77 at the team's request, Dec).
- **Reproduction check:** before the changes below, the code was run on the full data and
  compared with the team's original notebook, column by column. Everything matched except:

| Change from the original notebook | Effect |
|---|---|
| Age encoded once instead of twice | Age is 0–9 instead of −1 everywhere |
| `change` / `diabetesMed`: unexpected values stop the code | None on today's data |
| `encounter_id` index kept in the administrative block | Blocks can be joined |
| Last row of `IDS_mapping.csv` kept | None on today's data |
| Expired / hospice encounters removed | −2,423 rows |
| 15 rare drug columns dropped | The notebook had decided it but not done it |
| Binary target, `y` as a Series | Same information |
| Learned steps fitted on train only; discharge threshold as a share | One cap 85 → 84; same categories |
| Scaling left to the model pipelines | `scale_columns` was never called |
| `weight_recorded` no longer created (team decision, 4 Dec) | One column fewer; it showed no link with readmission (p = 0.97) |

---

## 14. Feature selection — categorical non-drug (Paulo)

**Columns (15, clean-table names):**
- Demographics: `race`, `gender`, `age` (ordinal 0–9).
- Admin: `admission_type_name`, `admission_source_name`, `discharge_disposition_name`,
  `medical_specialty`, `payer_code`.
- Diagnoses: `diag_1_group`, `diag_2_group`, `diag_3_group`.
- Labs: `max_glu_serum`, `A1Cresult`.
- Medication summary: `change`, `diabetesMed`.

`weight` is no longer in the clean table (section 6). Notebook: `notebooks/paulo_feature_selection.ipynb`.

**Data:** split before selecting (section 4): train / validation / test grouped by
`patient_nbr`, seed 81, `LearnedPreprocessor` fitted on train. Every number used to choose a
feature comes from the **training set only** (59,564 encounters, base <30 rate 11.26%).

### Rules fixed before looking at the results

So the results can't move the bar:
1. **Relevance:** chi-square test of each column against the binary target (`<30` = 1), on
   train, with the team's function `apply_chiquare_bonferroni` (the same as the drug selection).
   - Levels under 1% of the rows are pooled into `_rare` in a copy of the training data, for the
     test only.
   - Bonferroni cut-off p < 0.05 / 15 = 0.0033. **Keep** if the column passes, **drop** if not.
     The function rounds p to 4 decimals; the decision uses the exact p.
   - With about 60,000 rows even tiny effects are significant, so the weakest kept columns are
     confirmed by a model check on all kept columns together.
   - The **rate spread** (highest minus lowest `<30` rate among the levels with at least 1% of
     the rows, in percentage points) is shown as a readable size of the effect, not as a rule.
2. **Redundancy:** for pairs of related columns, the % of rows where they agree (binary pairs)
   or a crosstab. If one column is a copy of another (≥ 95% agreement), keep one.
3. **Model check:** the kept columns together in a simple model on validation; a column that
   adds nothing there can still go.
4. **Sensitive attributes:** `race` and `gender` are decided on fairness grounds too, not only
   on the test. They are kept in the data to audit results by group, even if they are not model
   inputs.

### First look (train only, before any test)

- Rate per level with 95% Wilson intervals, one table per column.
- Widest spread: `discharge_disposition_name`. Discharged to home is at 9.2%, SNF at 14.4% and
  "another health institution" at 19.5%.
- `age` rises with the band, from 9.6% (50–60) to about 12.5% (80–100).
- `medical_specialty` ranges from 6.9% to 16.3% (Nephrology).
- `max_glu_serum` > 300 is at 16.3%.
- Almost no difference for `gender` (11.35% vs 11.15%).
- Rare levels (< 1% of train) are listed in the notebook. Several have fewer than 15 rows.

### Relevance (train only)

- **13 of 15 columns pass the test** (cut-off p < 0.0033).
- 2 do not: `race` (p = 0.033) and `gender` (p = 0.46).
- **Pooling:** levels under 1% of train were pooled into `_rare` for the test only (the data is
  not changed):
  - `race`: Asian
  - `age`: bands 0, 1
  - `admission_type_name`: Newborn, Trauma Center
  - `admission_source_name`: Court/Law Enforcement, Extramural Birth, HMO Referral
  - `discharge_disposition_name`: Admitted as an inpatient, Left AMA, Still patient
  - `diag_1_group`: Missing
  - `diag_2_group`: Missing
- **Reliability:** in 2 columns the pooled level is still too small for the chi-square
  (expected count < 5): `diag_1_group` (12 rows) and `admission_type_name` (17 rows).
  - Their p-values are read with care.
  - One cell out of 59,564 rows barely moves the test, so their decisions would not change.

### Redundancy (train only)

| Pair | Agreement | Copy (≥ 95%)? | Note |
|---|---|---|---|
| `change` vs `diabetesMed` | 69.1% | no | A change implies a diabetes medication, not the reverse |
| `diabetesMed` vs `n_meds_taken > 0` | 100% | **yes** | Identical: `diabetesMed` is dropped, `n_meds_taken` is kept (agreed in PR review) |
| `change` vs `n_dose_changes > 0` | 80.8% | no | 11,422 encounters have `change` = 1 without a dose change (a switch of drugs) |

`admission_type_name` × `admission_source_name` (crosstab) are related but not copies:
- 89.8% of Emergency admissions come through the emergency room.
- 85.8% of Elective admissions come by physician referral.
- Urgent admissions are split between physician referral (49.5%), emergency room (33.4%) and
  transfers (11.7%).

### Final decision

| Column | p (exact) | Passes | Rate spread (pp) | Redundancy | Decision | Reason |
|---|---|---|---|---|---|---|
| `discharge_disposition_name` | 5.4e-115 | yes | 10.3 | — | **keep** | passes the test |
| `medical_specialty` | 3.4e-16 | yes | 9.3 | — | **keep** | passes the test |
| `age` | 5.1e-15 | yes | 3.7 | — | **keep** | passes the test |
| `diag_3_group` | 8.4e-12 | yes | 9.0 | — | **keep** | passes the test |
| `payer_code` | 1.4e-09 | yes | 5.2 | — | **keep** | passes the test |
| `diabetesMed` | 2.0e-08 | yes | 1.7 | 100% agreement with `n_meds_taken > 0` (copy) | **dropped** | identical to `n_meds_taken > 0` (agreed in PR review) |
| `diag_1_group` | 2.4e-08 | yes | 4.1 | — | **keep** | passes the test¹ |
| `admission_source_name` | 8.6e-07 | yes | 1.8 | related to admission type, not a copy | **keep** | passes the test |
| `diag_2_group` | 1.1e-05 | yes | 5.4 | — | **keep** | passes the test |
| `A1Cresult` | 7.9e-05 | yes | 1.7 | — | **keep** | passes the test² |
| `change` | 1.3e-04 | yes | 1.0 | 80.8% with `n_dose_changes > 0`, 69.1% with `diabetesMed` | **keep** | passes the test; not a copy² |
| `admission_type_name` | 1.3e-04 | yes | 1.5 | related to admission source, not a copy | **keep** | passes the test¹ ² |
| `max_glu_serum` | 1.4e-04 | yes | 5.2 | — | **keep** | passes the test² |
| `race` | 0.033 | no | 1.9 | — | **not a model input** | not significant, and sensitive: kept in the data to audit results by group |
| `gender` | 0.46 | no | 0.2 | — | **not a model input** | not significant, and sensitive: kept in the data to audit results by group |

¹ Chi-square approximation not fully reliable (expected count 1.4 / 1.9 in the pooled level); one
cell out of 59,564 rows barely moves the test.
² Weakest kept columns, checked in a model (below).

**In `src/config.py`:**
- `KEEP_CATEGORICAL_NON_DRUGS`: the 12 kept columns.
- `FAIRNESS_COLUMNS`: `race`, `gender`.
- `CATEGORICAL_NON_DRUGS`: all 15, with their clean-table names.
- `diabetesMed` is in neither list (dropped).

**Model check.** In the gradient-boosting benchmark (section 15), permutation importance on
validation shows that `change`, `A1Cresult` and `max_glu_serum` add almost nothing once the
other inputs are present. The team kept them: they pass the test, and the final random forest
uses all 12 kept columns except `age` as a category (it uses `age` as a number).

---

## 15. Models and final result

### Gradient-boosting benchmark (Paulo)

- **Sets:** built in memory from `src/`. The pipeline is `build_clean_table` (expired / hospice
  removed) → `make_target` → `split_by_patient` (seed 81) → `LearnedPreprocessor` fitted on
  train. Train has 59,564 encounters, validation 19,894 and test 19,885; their `<30` rates are
  11.26 / 11.44 / 11.73%.
- **Inputs (first version):**
  - 14 categorical: the 12 non-drug columns kept in section 14, plus `insulin` and `metformin`.
  - 15 numeric: Henrique's numeric list, the 3 utilization features and the 4 medication
    features.
  - Never inputs: `patient_nbr` (only to group the split and the cross-validation), `race` and
    `gender` (kept to check results by group), `diabetesMed` (dropped).
  - The raw admission / discharge ids in the numeric list are not used: the clean table has
    their names instead.
- **Fitting:** everything learned (encoders, scalers, tuning) is fitted on train only, inside a
  scikit-learn `Pipeline`. Tuning uses cross-validation grouped by patient.
- **Metrics, on validation:**
  - PR-AUC: the main metric, since about 11% of encounters are positive.
  - ROC-AUC: for reference.
  - The business metric: the share of all `<30` readmissions among the 20% of discharges with
    the highest scores.
- **Baseline:** `DummyClassifier(strategy="prior")` on validation gives PR-AUC 0.114, ROC-AUC
  0.500, and 20.5% of readmissions in the top 20%. Every model must beat this.
- **Test set reserved:** it is built with the others but used **once**, at the very end, for the
  chosen model only.

**First model: `HistGradientBoostingClassifier`, default settings.**

Categoricals are passed as native categorical features (ordinal codes, no one-hot) and the
numerics are not scaled. Results on validation:

| Model | PR-AUC | ROC-AUC | Readmissions in top 20% |
|---|---|---|---|
| Dummy (base rate) | 0.114 | 0.500 | 20.5% |
| HistGradientBoosting (defaults) | 0.228 | 0.669 | 39.0% |
| HistGradientBoosting (tuned) | **0.236** | **0.675** | **40.1%** |

_Rerun after the administrative block started grouping its rarest levels into "Others"
(145 training rows across 3 columns): the defaults moved from 0.231 / 0.670 / 39.6% to the
values above._

- **Most important inputs** (permutation importance on validation): `number_inpatient`, then
  `discharge_disposition_name`. Discharge is the strongest of the non-drug categorical
  columns, as in the feature selection.
- `change`, `A1Cresult` and `max_glu_serum` add almost nothing; they will be checked in the
  joint model check.

**Tuning.** A random search over 30 settings, on train only, scored on PR-AUC with
5-fold cross-validation grouped by patient.
- **Best settings:** learning rate 0.05, 200 trees, 15 leaves per tree, at least 100
  encounters per leaf, no class weighting.
- **Cross-validation:** 0.214 ± 0.007, against 0.208 for the defaults. The gain is within
  one standard deviation, and the best settings all score about the same.
- **Main effect: much less overfitting.** The gap between train and validation PR-AUC falls
  from 0.19 to 0.07.
- **Class weighting:** "balanced" barely changes the ranking, but it raises the predicted
  probabilities far above the real rate (mean 0.45 vs 0.11). It is not used.

**Team input set.** The same 26 inputs as the rest of the team:
- Henrique's 7 numeric counts, plus `age` as ordered codes (used as a number).
- The 12 non-drug categoricals without `age`.
- `insulin` and `metformin`.
- `total_prior_visits`, `lab_procedures_per_day`, `n_meds_taken`, `n_dose_changes` and
  `on_insulin_only`.

Compared with the 29 above, it drops `number_outpatient`, `is_prior_inpatient` and
`n_other_meds`. It uses the same tuned settings.

| Inputs | CV PR-AUC (train) | Validation PR-AUC | ROC-AUC | Readmissions in top 20% |
|---|---|---|---|---|
| 29 | 0.214 ± 0.007 | 0.236 | 0.675 | 40.1% |
| 26 (team) | 0.213 ± 0.007 | 0.235 | 0.675 | 39.0% |

**Decision:** the 26 team inputs.
- The rule was fixed before the results: prefer the smaller set if it is within one CV
  standard deviation of the larger one.
- The difference here is a quarter of that, so the 26 are kept. They are simpler and match
  the team's models.
- Several inputs add almost nothing (`change`, `max_glu_serum`, `A1Cresult`, `metformin`, and
  the medication summary features). They are discussed with the team in the joint comparison.

**Team-format notebook** (`notebooks/paulo_model_hgb.ipynb`, same flow as Henrique's random forest, no class weighting): validation PR-AUC 0.236, ROC-AUC 0.673; at the top 20% (3,979 flagged) it catches 899 of the **2,275** early readmissions in validation (39.5%); at the forest's workload (6,800 flagged) it catches 1,276 vs the forest's 1,254. **class_weight None vs "balanced"** (same settings): same ranking (validation PR-AUC 0.236 vs 0.232, ROC-AUC 0.672 both, top 20% 899 vs 901 caught), but "balanced" inflates the probabilities (mean 46.2% vs a real 11.4%; Brier 0.222 vs 0.096), so None is kept.

### Final model: random forest (team decision, 6 Dec)

The team compared logistic regression (Sofia), a decision tree and a random forest (Henrique) and the gradient-boosting benchmark above, and chose the random forest. Henrique's pipeline (`build_pipeline_random_forest`: numeric inputs passed through, categoricals one-hot encoded, `class_weight="balanced"`, seed 81) with **20 inputs**:
- 7 numeric: `number_emergency`, `number_inpatient`, `num_medications`, `num_procedures`, `num_lab_procedures`, `n_meds_taken`, `age` (ordered codes);
- 13 categorical: `metformin`, `insulin`, `discharge_disposition_name`, `medical_specialty`, `diag_1_group`, `diag_2_group`, `diag_3_group`, `payer_code`, `admission_source_name`, `admission_type_name`, `A1Cresult`, `max_glu_serum`, `change`.

**Settings fixed** (`config.RF_PARAMS`), found once with the team's search (`tune_random_forest`: 20 random candidates, 5 folds grouped by patient, PR-AUC on train): 300 trees, max depth 10, min leaf 5, max features 0.5; **CV PR-AUC 0.212 ± 0.008**. `main.py` now fits these settings on every run instead of searching again (`TUNE = False`), so it gives the same forest each time.

**Threshold 0.5** (`config.THRESHOLD`, team decision). Validation (2,275 early readmissions in 19,894):

| ROC-AUC | PR-AUC | Flagged | Caught (TP) | False alarms (FP) | Missed (FN) | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 0.665 | 0.223 | 6,785 (34.1%) | 1,259 | 5,526 | 1,016 | 0.186 | 0.553 | 0.278 |

In hospital terms: about 1 flagged patient in 5 is a real early readmission (vs 1 in 9 at random), and the hospital follows up **5.4 patients per readmission caught**.

0.5 flags about a third of discharges (34.1% on validation), which is the follow-up capacity the report assumes.

**No calibration.** `class_weight="balanced"` pushes the forest's scores well above the real readmission rate (11.4%), so they rank patients but are not a real risk percentage; calibrating them would bring them down to about 11% on average, and 0.5 would then flag almost nobody. The demo therefore shows flag / no flag.

**Saved model.** `main.py` refits the final model on **train + validation** as **one pipeline**: the learned preprocessing (`LearnedPreprocessor`, refitted on train + validation) followed by the forest with `RF_PARAMS` (Henrique's design, PR #26). It is saved on every run as a new versioned file, `models/model_vN.joblib` (not in Git). The saved pipeline takes rows of the clean table (before the learned steps) and needs 22 of its columns: the 20 inputs plus `time_in_hospital` and `number_outpatient`, which the learned steps use. It does **not** need `patient_nbr`, `race` or `gender`. Check: the loaded file gives exactly the same scores as the pipeline in memory, on every validation row.

**Using the saved model: `predict()`** (`src/modeling/predict.py`). `load_latest_model()` loads the highest-numbered `models/model_vN.joblib` (and says "run python main.py first" if there is none). `predict(df)` takes clean-table rows with those 22 columns and returns, for each row, the **score** and the **flag** (score ≥ 0.5, `config.THRESHOLD`). Checked: with the validated (train-only) forest it gives exactly the 6,785 validation flags; with the saved file it gives the same scores as the pipeline in memory. This is what the demo will call.

**Test set kept apart** (`config.RUN_FINAL_TEST = False`): until the team approved the model, the threshold and the checks, `main.py` did not score the test set.

### Final test

**Test set scored once on 6 Dec, after the team approved the model and the threshold; nothing was changed after.** `main.py` with `RUN_FINAL_TEST = True` saved `models/model_v4.joblib` (settings `RF_PARAMS`, refit on train + validation) and scored it on the 19,885 test discharges;

| Test, threshold 0.5 | Value |
|---|---|
| Discharges / early readmissions | 19,885 / 2,332 (11.7%) |
| ROC-AUC / PR-AUC | 0.672 / 0.223 (dummy baseline: 0.5 / 0.117) |
| Confusion matrix [[TN, FP], [FN, TP]] | [[12,264, 5,289], [1,053, 1,279]] |
| Flagged | 6,568 (33.0%) |
| Caught / false alarms / missed | 1,279 / 5,289 / 1,053 |
| Precision / recall / F1 (class 1) | 0.195 / 0.548 / 0.287 |
| Follow-ups per catch | 5.1 |

**Validation vs test** (validation: forest trained on train; test: same settings refit on train + validation):

| | ROC-AUC | PR-AUC | Readmission rate | Flagged | Recall | Precision | F1 |
|---|---|---|---|---|---|---|---|
| Validation | 0.665 | 0.223 | 11.4% | 34.1% | 0.553 | 0.186 | 0.278 |
| Test | 0.672 | 0.223 | 11.7% | 33.0% | 0.548 | 0.195 | 0.287 |

The two are very close: the model generalises to patients it has never seen.
