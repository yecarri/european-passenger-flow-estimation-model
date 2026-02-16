# model_persistence.py
import joblib
from sqlalchemy import text
from db_engine import get_db_engine

def save_model_parameters_to_db(model, numeric_variables):
    """
    Extracts model coefficients and scaler parameters and saves them to the DB.

    Args:
        model: The fitted sklearn pipeline object.
        engine: The SQLAlchemy engine for database connection.
        numeric_variables: List of column names passed to the StandardScaler.
    """
    
    # Extract pipeline steps by name
    ct = model.named_steps['columntransformer']
    ridge = model.named_steps['ridge']
    
    # 1. Extract coefficients and names
    # ct.feature_names_in_ provides the original feature names fed to the CT (e.g., Year, Month, OD)
    names = ct.get_feature_names_out(ct.feature_names_in_)
    coefs = ridge.coef_
    
    # 2. Extract Scaler mean and scale using the provided list of numeric variables
    # We retrieve the StandardScaler from the ColumnTransformer's named transformers
    scaler = ct.named_transformers_['num']
    mean = dict(zip(numeric_variables, scaler.mean_))
    scale = dict(zip(numeric_variables, scaler.scale_))
    
    # 3. Identify dropped categories
    # The Month category '1' is dropped by 'drop="first"'
    # The first OD category is implicitly the baseline/dropped one
    try:
        dropped_od = ct.named_transformers_['od'].categories_[0][0]
    except:
        # Handle case where 'od' is not present or configured differently
        dropped_od = 'N/A' 
    
    # 4. Prepare rows for database UPSERT
    rows = (
        [{'parameter': n, 'value': float(c)} for n, c in zip(names, coefs)] +
        [{'parameter': n + '_mean', 'value': float(c)} for n, c in mean.items()] +
        [{'parameter': n + '_scale', 'value': float(c)} for n, c in scale.items()] +
        # Add intercept
        [{'parameter': 'intercept', 'value': float(ridge.intercept_)}] +
        # Explicitly add parameters for dropped categories (set to 0.0)
        # Note: If features change, these parameters must be updated accordingly.
        [{'parameter': 'mo__Month_1', 'value': 0.0}, {'parameter': f'od__OD_{dropped_od}', 'value': 0.0}]
    )

    sql_upsert = text("""
        INSERT INTO "flt_DemandModel"
        VALUES(:parameter, :value)
        ON CONFLICT ("Parameter") DO UPDATE
        SET "Value" = EXCLUDED."Value"
        """)

    engine = get_db_engine()
    with engine.begin() as connection:
        connection.execute(sql_upsert, rows)
    
    print("Model parameters successfully saved to flt_DemandModel table.")

def save_module_to_file(model, filename='demand_model.joblib'):
    """Saves the fitted sklearn model object to a joblib file."""
    joblib.dump(model, filename)
    print(f"Model object successfully saved to {filename}.")