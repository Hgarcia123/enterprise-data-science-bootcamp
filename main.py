#%%
import pandas as pd

from src.preprocessing import build_clean_table, load_id_maps, make_target, split_by_patient, LearnedPreprocessor, EXPIRED_HOSPICE_IDS
from src.config import RAW_CSV, CLEAN_CSV, CLEAN_CSV_TARGET, CLEAN_CSV_VALIDATION, IDS_MAPING_CSV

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

    #Drop patient_nbr column from training, test and validation datasets.
    #This column was only relevant for splitting data
    X_train_p.drop(columns='patient_nbr', inplace=True)
    X_test_p.drop(columns='patient_nbr', inplace=True)
    X_val_p.drop(columns='patient_nbr', inplace=True)


    #Export Training to CSV
    X_train_p.to_csv(CLEAN_CSV)

    #Export Target variable
    y_train = make_target(y_train)
    y_train.to_csv(CLEAN_CSV_TARGET)

    #Export Validation to CSV
    X_val_p.to_csv(CLEAN_CSV_VALIDATION)