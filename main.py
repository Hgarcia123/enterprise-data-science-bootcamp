# %%
import pandas as pd

from src.preprocessing import build_clean_table, load_id_maps, make_target, split_by_patient, LearnedPreprocessor, EXPIRED_HOSPICE_IDS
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
    X_train, y_target = build_clean_table(df_diabetes, df_id_maps, EXPIRED_HOSPICE_IDS)

    #Split data by patient_nbr
    X_train, X_val, X_test, y_train, y_val, y_test = split_by_patient(X_train, y_target, groups=X_train["patient_nbr"])


    #Fit and Transform Caps, Outliers, final mappings, etc
    lp = LearnedPreprocessor()

    #Fit to training data only
    lp.fit(X_train)

    #Transform using fit Learned Preprocessor object
    X_train_p = lp.transform(X_train)
    X_test_p = lp.transform(X_test)
    X_val_p = lp.transform(X_val)

    #Export Group Column first before dropping
    X_train_p[["patient_nbr"]].to_csv(CLEAN_CSV_GROUP_COL)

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

    ###SELECTED ALGORITHM: RANDOM FOREST###

    