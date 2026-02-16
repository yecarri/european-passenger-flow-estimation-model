# main.py (Modified)
import warnings
import importlib
import pandas as pd;

#retrieve data
from data_retrieval import  retrieve_data

#MODELS
#from year_month_od_pob_ppp_distance import define_model
#from year_month_pob_ppp_distance import define_model
#from year_month_pob import define_model
#from year_month_pob_ppp import define_model
#from year_month_pob_distance import define_model

MODEL_MODULES = [
    "r_year_month_od_pob_ppp_distance",
    "r_year_month_od_pob_ppp",
    "r_year_month_od_pob_distance",
    "r_year_month_od_ppp_distance",
    "r_year_month_pob_ppp_distance",
    "r_year_od_pob_ppp_distance",
    "r_month_od_pob_ppp_distance",
    "r_year_month_od_pob"
]

modules = [importlib.import_module(m) for m in MODEL_MODULES]

# analysis
from result_analysis import analyze_model_fitness

# Renamed import and function call below
from model_persistence import save_model_parameters_to_db, save_module_to_file 

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

def main():
    """Main execution function for the model training and persistence pipeline."""
    
    print("\r\n--- 1. Data Retrieval ---")
    train_df, test_df = retrieve_data()
    print(f"Loaded {len(train_df)} train rows and {len(test_df)} test rows.")
    train_df = train_df[(train_df["Year"] > 2000) & (train_df["Year"] != 2020)]
    test_df = test_df[(test_df["Year"] > 2000) & (test_df["Year"] != 2020)]
    
    results = {}
    for mod in modules:
        # Assuming model_definition.py returns numeric_vars as established previously
        model, X_cols, numeric_vars = mod.define_model() 
        
        print(f"--- {mod.__name__} ---")
        fitted_model, metrics, train_df, test_df = analyze_model_fitness(
            model, train_df.copy(), test_df.copy(), X_cols
        )

        results[mod.__name__] = {
            "model": fitted_model,
            "metrics": metrics,
            "numeric_vars": numeric_vars,
        }

        print("\nModel Fitness Metrics:")
        for key, value in metrics.items():
            print(f"{key:20s}: {value:.6f}")
        
    # --- 3b. R²_test_log comparison table ---
    ORDER = ["year", "month", "od", "pob", "ppp", "distance"]
    FULL_MODEL_NAME = "r_year_month_od_pob_ppp_distance"
    full_r2 = results[FULL_MODEL_NAME]["metrics"]["R2_test_log"]

    print("\n--- R2_test_log vs FULL model ---")
    print(f"{'model':50s} {'variables_removed':30s} {'R2_test_log':>12s} {'Delta_R2_loss':>15s}")

    for name, res in results.items():
        included = name.removeprefix("r_").split("_")
        removed_list = [v for v in ORDER if v not in included] # ORDER minus included
        removed = ",".join(removed_list) or "none"
        r2 = res["metrics"]["R2_test_log"]
        delta = full_r2 - r2
        print(f"{name:50s} {removed:30s} {r2:12.6f} {delta:15.6f}")
    
    print("\n--- 4. Best Model")
    # Example: select by lowest RMSE_test_log
    best_name = min(results, key=lambda k: results[k]["metrics"]["RMSE_test_log"])
    best = results[best_name]

    save_model_parameters_to_db(best["model"], best["numeric_vars"])
    save_module_to_file(best["model"], f"{best_name}.joblib")

    print("\n--- 5. Model Persistence ---")
    
    # Save parameters to DB
    save_model_parameters_to_db(best['model'], best['numeric_vars'])
    
    # Save model object to joblib file (Renamed function call)
    save_module_to_file(best['model'], 'demand_model.joblib')

    print("\n--- Pipeline Complete ---")

if __name__ == '__main__':
    main()