# AI usage log

How the group used generative AI in this project, and how each output was checked.

## Tools

| Tool | Used by | Typical use |
|---|---|---|
| Claude (chat) | Paulo, Sofia, Henrique | Planning the work in small steps, explaining methods, drafting these reports and team messages, reviewing results |
| Claude Code (in VS Code) | Paulo | Writing and running code in the repository: EDA cells, `src/` functions, unit tests, comparisons with the notebook |


## Rules we follow

1. AI drafts, people decide. Every analytical choice (a split, a threshold, a dropped column) is ours and recorded in [`data_audit.md`](data_audit.md) with our reason.
2. Every number produced with AI help is re-run or recomputed before it goes in a report or a slide.
3. No data leaves the project except what the course already provides publicly.
4. Each member can explain any code in the repository, whoever or whatever wrote the first draft.
5. Changes to a teammate's logic are never made silently: they are listed, and the owner approves them.

## Log

One row per meaningful use, not every prompt. The last column is the one that matters.

| Date | Who | Tool | What for | How we checked it |
|---|---|---|---|---|
| 2026-10-18 | Paulo | Claude | Planning the medication EDA in steps; first value counts | Re-ran the counts in the notebook; they match the profile report |
| 2026-11-01 | Paulo | Claude Code | Code for <30 rates per drug level, Wilson intervals, chi-square with Bonferroni | Recomputed the insulin and metformin rates independently; checked the cut-off by hand (0.05 / 8) |
| 2026-11-01 | Paulo | Claude | Suggested a sensitivity check without expired/hospice discharges | Ran it as a code cell in the notebook; result recorded in [`data_audit.md`](data_audit.md) |
| 2026-11-10 | Paulo | Claude Code | Moved the medication logic to `src/preprocessing.py` and wrote unit tests | 11 tests pass; on the real data `n_meds_taken > 0` = 78,363, matching `diabetesMed` |
| 2026-11-12 | Paulo | Claude Code | Listed every data-changing step in the team notebook before moving it to `src/` | Read against the notebook cell by cell; it surfaced the age = −1 bug and the lost `encounter_id` index, both confirmed by running the notebook |
| 2026-11-12 | Paulo | Claude Code | Saved a summary of the notebook's output (shapes, types, value counts) as a reference | Taken from the notebook itself, at a fixed commit; used only for comparison |
| 2026-11-12 | Paulo | Claude Code | Moved Sofia's and Henrique's preprocessing into `src/` as tested functions, one block at a time | Each block compared with the notebook's output on the full data: identical except the changes in [`data_audit.md`](data_audit.md) section 13. 77 unit tests on handmade rows |
| 2026-11-12 | Paulo | Claude Code | Grouped train / validation / test split and fitting the learned steps on train only | Tests check no patient is in two sets; fitted on all rows, the code reproduces the notebook exactly; per-set <30 rates within 0.5 pp |
| 2026-11-12 | Paulo | Claude | Drafted the list of changes for Sofia and Henrique to approve | Every item checked against the comparison results; sent to the team, Henrique approved on 2026-11-13 |
| 2026-11-15 | Paulo | Claude | Drafted [`problem_statement.md`](problem_statement.md), [`data_audit.md`](data_audit.md) and this log | Numbers copied from the code's outputs and our working notes, not from the AI; reviewed by Paulo, _[then by the team]_ |
| 2026-11-29 | Paulo | Claude Code | Set up the feature-selection notebook (data in memory, grouped split, train only) and the first look at the 16 non-drug categorical columns: rate per level with Wilson intervals | Split sizes and rates match the agreed split (59,564 / 19,894 / 19,885; 11.26 / 11.44 / 11.73%); notebook run end to end with no errors; selection rules written down before any test was run |
| 2026-11-29 | Paulo | Claude Code | Chi-square and Cramér's V functions for screening the 16 non-drug categorical columns against the target, and the verdict table | 14 unit tests on handmade counts (V = 1 for a perfect association, 0 for independence, each verdict); cut-off and thresholds fixed before the results; run on train only |
| 2026-11-29 | Paulo | Claude Code | Cramér's V matrix between the 16 non-drug categorical columns, redundancy check and the two cross-list checks with the medication features | 5 unit tests (symmetric, diagonal 1, a copied column gives 1, independent columns give 0); threshold 0.7 fixed in advance; the diabetesMed = n_meds_taken > 0 result matches the medications EDA (100%) |
| 2026-11-29 | Paulo | Claude Code | Reworked the non-drug categorical selection to the team rule (chi-square + Bonferroni, keep / drop), added the rate spread, the agreement check and the final decision table; config lists | The Cramér's V approach (an extra effect-size threshold) was dropped for consistency with Sofia's drug selection; the new rule gives the same list Paulo set in advance (12 kept, diabetesMed proposed drop, race / gender / weight_recorded not inputs); 20 unit tests; the notebook asserts every config name exists in the clean table |
| 2026-12-04 | Paulo | Claude Code | Addressed the PR review: replaced own selection helpers and tests with the team's `apply_chiquare_bonferroni`, removed `weight_recorded` from preprocessing, recorded the `diabetesMed` drop | Same decisions as before (12 keep); p-values identical except the 3 binary columns, which differ slightly because the team function uses scipy's default continuity correction; 77 unit tests pass; the notebook asserts every config name exists in the clean table |
| 2026-12-04 | Paulo | Claude Code | Reduced the preprocessing tests from 77 to 12 (one per function) at the team's request, and removed the Lending Club template tests | Each kept test covers the main rule of its function (list agreed by Paulo); all 12 pass; the pipeline still gives 39 columns and no missing values on the real data |
| 2026-12-05 | Paulo | Claude Code | Modelling setup: sets in memory, input lists, preprocessing pipeline, metric functions (PR-AUC, ROC-AUC, readmissions caught in the top 20%) and the dummy baseline | Set sizes and rates match the agreed split; every input name asserted against the clean table (3 stale `_id` names in the numeric list found and left out); the dummy gives the expected values (PR-AUC = validation base rate 0.114, ROC-AUC 0.5, about 20% in the top 20%); test set not used |
| 2026-12-05 | Paulo | Claude Code | HistGradientBoosting pipeline with native categorical features, default settings; permutation importance on validation | Fitted on train only, scored on validation with the same functions as the dummy (PR-AUC 0.231 vs 0.114); importance ranking compared with the feature-selection results (discharge strongest of the non-drug columns in both); test set not used |
| 2026-12-05 | Paulo | Claude Code | Merged the team's latest preprocessing, reran the baseline and default model, and tuned HistGradientBoosting with a random search and patient-grouped cross-validation | 12 unit tests pass after the merge; the changed input levels were compared row by row (only 3 admin columns, 145 train rows); the defaults were scored with the same folds as the search; gain compared with the CV standard deviation; train vs validation gap reported; test set not used |
| 2026-12-05 | Paulo | Claude Code | Scored the tuned model on the team's 26-input set and compared it with the 29-input set; permutation importance for the 26 | Input lists taken from Henrique's notebook and checked against the clean table; same CV folds for both sets; decision rule fixed before the results (within one CV std); test set not used |
| 2026-12-06 | Paulo | Claude Code | Added a HistGradientBoosting pipeline builder to the team's `src/features.py` and a short notebook in Henrique's format (main.py CSVs, his tuning and evaluation functions, three thresholds) | Unit tests pass; CSV set sizes and rates checked against the in-memory split; validation PR-AUC / ROC-AUC compared with the earlier 26-input model (0.231 / 0.673 vs 0.235 / 0.675); best settings compared with the earlier tuning and the difference (class_weight balanced) reported to Paulo; flagged counts printed per threshold; test set not used |
| 2026-12-06 | Paulo | Claude Code | Fixed the team-format HGB notebook (no class weighting, exact thresholds) and wrote a plain-language explanation before each step and a conclusion after each result | Flagged counts asserted (3,979 and 6,800); validation compared with the earlier 26-input model (0.236 / 0.673 vs 0.235 / 0.675); the RF comparison uses Henrique's figures at the same 6,800 flagged, supplied by Paulo; wording reviewed by Paulo, who asked to remove an unusual code construct; test set not used |
| 2026-12-06 | Paulo | Claude Code | Compared class_weight None vs "balanced" on the same settings: ranking metrics, threshold results, mean probability, Brier score, calibration curve and probability histogram | Same grouped CV folds for both; each model's top-20% count asserted (3,979); the written conclusion was checked against the table and charts (Paulo asked to say so if the numbers disagreed); chart colours run through a palette validator; test set not used |
| 2026-12-06 | Paulo | Claude Code | Removed the Lending Club template files, shortened the preprocessing docstrings (and added short ones to the feature-selection helpers), and rewrote the README | Searched the repo before deleting (nothing imported the files); code unchanged, checked by comparing the syntax tree with docstrings removed; 12 unit tests pass; main.py runs; no notebook imports a deleted module; no match for "lending" or "loan" |
| 2026-12-06 | Paulo | Claude Code | Found the packages the code really imports (scipy was missing), pinned requirements.txt with ~= to the installed versions, removed jupytext and saved requirements-installed.txt | Scanned every import in src/, main.py, tests/ and the notebooks; installed requirements.txt in a fresh temporary venv, then ran the 12 unit tests and main.py with it (all OK) |
| 2026-12-06 | Paulo | Claude Code | Ran the random forest search once, stored its best settings, the 0.5 threshold and a test-set switch in config.py, and made main.py use them | main.py run twice with the fixed settings: identical output, same confusion matrix as the search's best model (12,093 / 5,526 / 1,016 / 1,259), no test numbers printed; 12 unit tests pass |
| 2026-12-06 | Paulo | Claude Code | Built the notebook that explains the 0.5 threshold: hospital-facing counts, a table of other workloads (5–50%), the precision-recall curve and why the scores are not a risk % | The notebook asserts it reproduces main.py (same confusion matrix) and that its input lists match main.py; each workload row flags exactly the share asked; numbers in the conclusions checked against the tables |
| 2026-12-06 | Paulo | Claude Code | Merged Henrique's model saving into the fixed-settings branch, resolving the main.py conflicts with the smallest change (save moved before the test evaluation, which stays off) | main.py run twice: same validation numbers, a new versioned file each time, no test numbers; the loaded file gives the same scores as the in-memory pipeline; checked which raw columns it needs (not patient_nbr); 12 unit tests pass |
| 2026-12-06 | Paulo | Claude Code | Added joblib to requirements; checked the forest's results by race and gender (with confidence intervals) and compared it with a version trained with the expired/hospice patients kept | Spotted that a fresh grouped split would move test patients into training and proposed keeping the main split (Paulo approved); asserted no test encounter in the comparison training set and that the rebuilt split matches main.py; conclusions checked against the tables; 12 unit tests pass |
| 2026-12-06 | Paulo | Claude Code | Wrote predict() for the saved model, made drop_expired explicit in main.py, and drafted the description of the final-model pull request | predict() checked against the pipeline in memory (same scores; exactly 6,785 validation flags with the validated forest; clear error with no model file); main.py validation unchanged; PR numbers taken from the notebook and log; 12 unit tests pass |
| 2026-12-06 | Paulo | Claude Code | Scored the test set once with the approved final model (after the team approved PR 1) and added the final-test section: results, validation vs test, fairness re-check | main.py run once (full output saved); the notebook loads the saved file by name and asserts the same test numbers as main.py; nothing changed after the test; the written conclusions (including that the gender gap is not confirmed) checked against the tables |
| _[date]_ | _[who]_ | _[tool]_ | _[what for]_ | _[how checked]_ |

## What we would not delegate

- The target definition (`<30` = 1, `>30` and `NO` = 0).
- The evaluation design: the patient-grouped 60/20/20 split, PR-AUC as the main metric, and the
  test set used once, at the end.
- The data decisions recorded in [`data_audit.md`](data_audit.md) (e.g. removing expired/hospice discharges,
  dropping `diabetesMed`, keeping `payer_code`).
- The choice of the final model (random forest) and of the decision threshold (0.5): both team
  decisions.
- The recommendations to the Director.
