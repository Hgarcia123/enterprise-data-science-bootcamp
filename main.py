#%%
import pandas as pd

from src.preprocessing import build_clean_table, load_id_maps, make_target, EXPIRED_HOSPICE_IDS
from src.config import RAW_CSV, CLEAN_CSV, CLEAN_CSV_TARGET, IDS_MAPING_CSV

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
    df_preprocessed, df_target = build_clean_table(df_diabetes, df_id_maps, EXPIRED_HOSPICE_IDS)

    #Export Training to CSV
    df_preprocessed.to_csv(CLEAN_CSV)


    #Target variable
    df_target = make_target(df_target)
    df_target.to_csv(CLEAN_CSV_TARGET)
    
    df_preprocessed.head(50)
    #Split Data
    