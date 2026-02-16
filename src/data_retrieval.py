# data_retrieval.py
import pandas as pd
from sqlalchemy import text
from db_engine import get_db_engine

def retrieve_data():
    """Retrieves train and test data from the database."""
    engine = get_db_engine()

    sql_base = 'select * from "vw_flt_DemandForecast" WHERE "Use" = :use_flag'
    
    with engine.connect() as conn:
        # 'R' for Training (Retrain), 'T' for Testing
        train = pd.read_sql_query(text(sql_base), conn, params={"use_flag": "R"})
        test = pd.read_sql_query(text(sql_base), conn, params={"use_flag": "T"})
    
    return train, test

if __name__ == '__main__':
    # Example usage (will not run when imported)
    train_df, test_df = retrieve_data()
    print("Train data rows:", len(train_df))
    print("Test data rows:", len(test_df))