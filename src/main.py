# main.py (Modified)
import warnings
from data_retrieval import  retrieve_data
#from ridge_od_model import define_model
from r_year_month_od_pob_ppp_distance import define_model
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
    
    print("\n--- 2. Model Definition ---")
    # Assuming model_definition.py returns numeric_vars as established previously
    model, X_cols, numeric_vars = define_model() 
    print("Model pipeline defined.")

    print("\n--- 3. Model Training and Result Analysis ---")
    fitted_model, metrics, train_df, test_df = analyze_model_fitness(
        model, train_df.copy(), test_df.copy(), X_cols
    )

    print("\nModel Fitness Metrics:")
    for key, value in metrics.items():
        print(f"{key:20s}: {value:.6f}")

    print("\n--- 4. Model Persistence ---")
    
    # Save parameters to DB
    save_model_parameters_to_db(fitted_model, numeric_vars)
    
    # Save model object to joblib file (Renamed function call)
    save_module_to_file(fitted_model, 'demand_model.joblib')

    print("\n--- Pipeline Complete ---")

if __name__ == '__main__':
    main()