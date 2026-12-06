# %%
import pandas as pd
import joblib

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from src.preprocessing import (build_clean_table, load_id_maps, make_target, split_by_patient, LearnedPreprocessor, EXPIRED_HOSPICE_IDS)
from src.features import (build_pipeline_random_forest, tune_random_forest, evaluate)
from src.config import (
    RAW_CSV,
    CLEAN_CSV,
    CLEAN_CSV_VALIDATION,
    CLEAN_CSV_TEST,
    CLEAN_CSV_TARGET,
    CLEAN_CSV_TARGET_VALIDATION,
    CLEAN_CSV_TARGET_TEST,
    CLEAN_CSV_GROUP_COL,
    IDS_MAPING_CSV,
    MODEL_FILE,
    RF_PARAMS,
    THRESHOLD,
    TUNE,
    RUN_FINAL_TEST,
)

if __name__ == '__main__':
    
    #Import Data

    # Read diabetes CSV
    df_diabetes = pd.read_csv(
        RAW_CSV, delimiter=",", na_values="?", keep_default_na=False, low_memory=False
    ).set_index("encounter_id")

    df_diabetes.head()

    # Read ID MAPS
    df_id_maps = load_id_maps(IDS_MAPING_CSV)

    #Pre Processing
    X, y_raw = build_clean_table(df_diabetes, df_id_maps, EXPIRED_HOSPICE_IDS)

    #Split data by patient_nbr grouping by "patient_nbr".
    #Usage of 
    X_train, X_val, X_test, y_train, y_val, y_test = split_by_patient(
        X, y_raw, groups=X["patient_nbr"]
    )


    #Fit and Transform Caps, Outliers, final mappings, etc
    lp = LearnedPreprocessor()

    #Fit to training data only
    lp.fit(X_train)

    #Transform using fit Learned Preprocessor object
    X_train_p = lp.transform(X_train)
    X_test_p = lp.transform(X_test)
    X_val_p = lp.transform(X_val)

    #Export Group Column first before dropping
    X_train_groups = X_train_p["patient_nbr"].copy()
    X_train_groups.to_csv(CLEAN_CSV_GROUP_COL)

    #Drop patient_nbr column from training, test and validation datasets.
    #This column was only relevant for splitting data
    X_train_p.drop(columns='patient_nbr', inplace=True)
    X_test_p.drop(columns='patient_nbr', inplace=True)
    X_val_p.drop(columns='patient_nbr', inplace=True)

    ### EXPORTS FOR USE IN NOTEBOOKS ###
    #Export Features of Training to CSV
    X_train_p.to_csv(CLEAN_CSV)

    #Export Features of Validation to CSV
    X_val_p.to_csv(CLEAN_CSV_VALIDATION)

    #Export Features of Test to CSV
    X_test_p.to_csv(CLEAN_CSV_TEST)

    #Export Target for training rows
    y_train = make_target(y_train)
    y_train.to_csv(CLEAN_CSV_TARGET)

    #Export Target for validation rows
    y_val = make_target(y_val)
    y_val.to_csv(CLEAN_CSV_TARGET_VALIDATION)
    
    #Export Target for test rows
    y_test = make_target(y_test)
    y_test.to_csv(CLEAN_CSV_TARGET_TEST)

    ### MODEL TRAINING ###

    #FEATURES SELECTED
    NUM_FEATURES = [
        # "number_diagnoses",
        "number_emergency",
        "number_inpatient",
        # "time_in_hospital",
        "num_medications",
        "num_procedures",
        "num_lab_procedures",
        "n_meds_taken",
        "age",  # Ordered age bands; keep numeric so the tree can split by age range.
    ]

    CAT_FEATURES = [
        "metformin",
        "insulin",
        "discharge_disposition_name",
        "medical_specialty",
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
    ###SELECTED ALGORITHM: RANDOM FOREST###

    if TUNE:
        #Setup Pipeline for Random Forest
        pipeline_dt = build_pipeline_random_forest(num_cols=NUM_FEATURES, cat_cols=CAT_FEATURES)

        ###Apply hyperparameter tunning and fit model to training dataset
        search = tune_random_forest(
            pipeline_dt,
            X_train_p,
            y_train,
            groups=X_train_groups,
        )

        model = search.best_estimator_
    else:
        # Fixed settings from config.RF_PARAMS (found once by the search above), fit on train.
        model = build_pipeline_random_forest(
            num_cols=NUM_FEATURES, cat_cols=CAT_FEATURES, **RF_PARAMS
        ).fit(X_train_p, y_train)

    print(f"""Hyperparamters best estimated for model:\n{model}""")
    #Evaluate model by obtaining following metrics
    # ROC-AUC
    # PR-AUC
    # F1-Score
    # Recall
    # Precision
    # Confusion Matrix

    # Use validation for model assessment and any model/threshold decisions.
    val_proba, val_confusion_matrix, val_class_report = evaluate(
        model, X_val_p, y_val, threshold=THRESHOLD, name="validation"
    )

    # Once model selection is complete, refit on train + validation. Test remains
    # untouched until this final evaluation and must not be used for further tuning.
    X_train_val_raw = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    final_preprocessor = LearnedPreprocessor().fit(X_train_val_raw)

    final_model = Pipeline(
        [
            ("learned_preprocessor", final_preprocessor),
            ("classifier_pipeline", clone(model)),
        ]
    ).fit(X_train_val_raw, y_train_val)

    # Save the complete pipeline under the next available versioned filename.
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    version = 1
    while True:
        versioned_model_file = MODEL_FILE.with_name(
            f"{MODEL_FILE.stem}_v{version}{MODEL_FILE.suffix}"
        )
        if not versioned_model_file.exists():
            break
        version += 1

    joblib.dump(final_model, versioned_model_file)
    print(f"Saved model version {version}: {versioned_model_file}")

    if RUN_FINAL_TEST:
        test_proba, test_confusion_matrix, test_class_report = evaluate(
            final_model, X_test, y_test, threshold=THRESHOLD, name="final test"
        )
    else:
        print("Test set not evaluated (RUN_FINAL_TEST = False)")
