# result_analysis.py
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
# Assuming mape, smape are defined in an imported module named 'mape'
from mape import mape, smape 

def analyze_model_fitness(model, train_df, test_df, X_cols):
    """
    Fits the model, makes predictions, and calculates RMSE, R-square, MAPE, and sMAPE.
    
    Args:
        model: The unfitted sklearn pipeline.
        train_df: Training DataFrame.
        test_df: Testing DataFrame.
        X_cols: List of feature columns.

    Returns:
        A tuple: (fitted_model, metrics_dict, train_df_with_preds, test_df_with_preds)
    """
    
    # 1. Prepare data and fit model
    y_tr = train_df['LnY'].to_numpy()
    y_te = test_df['LnY'].to_numpy()
    
    model.fit(train_df[X_cols], y_tr)
    
    # 2. Predict
    train_df['LnY_hat'] = model.predict(train_df[X_cols])
    test_df['LnY_hat'] = model.predict(test_df[X_cols])
    
    # 3. Calculate metrics on Log scale (for fitness/variance)
    rmse_tr = float(np.sqrt(mean_squared_error(y_tr, train_df['LnY_hat'])))
    rmse_te = float(np.sqrt(mean_squared_error(y_te, test_df['LnY_hat'])))
    
    # R-square from model.score()
    r2_tr = model.score(train_df[X_cols], y_tr)
    r2_te = model.score(test_df[X_cols], y_te)
    
    # 4. Calculate metrics on original scale (for interpretability)
    y_tr_true = np.exp(train_df['LnY'].to_numpy())
    y_tr_pred = np.exp(train_df['LnY_hat'].to_numpy())
    y_te_true = np.exp(test_df['LnY'].to_numpy())
    y_te_pred = np.exp(test_df['LnY_hat'].to_numpy())
    
    mape_tr = mape(y_tr_true, y_tr_pred)
    mape_te = mape(y_te_true, y_te_pred)
    
    smape_tr = smape(y_tr_true, y_tr_pred)
    smape_te = smape(y_te_true, y_te_pred)
    
    metrics = {
        "RMSE_train_log": rmse_tr,
        "RMSE_test_log": rmse_te,
        "R2_train_log": r2_tr,
        "R2_test_log": r2_te,
        "MAPE_train": mape_tr,
        "MAPE_test": mape_te,
        "sMAPE_train": smape_tr,
        "sMAPE_test": smape_te,
    }
    
    return model, metrics, train_df, test_df