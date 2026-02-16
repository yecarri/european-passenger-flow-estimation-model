# Air Passenger Demand Model

## Overview

This repository contains **pre-trained Ridge Regression models** for estimating air passenger flows between European airports. These models predict monthly passenger demand based on origin and destination airport characteristics, economic indicators, and temporal factors.

Based on the research paper: *"A Ridge Regression Model for Estimating Air Passenger Flows in Europe"*, this project provides:
- **Pre-trained models** stored as `.joblib` files ready for deployment
- Source code provided for **reference purposes only**
- Complete documentation of the modeling methodology

**⚠️ Important**: This model is **NOT intended for training with live data**. Use only the pre-trained models provided in the `models/` directory.

## Key Features

- **Pre-trained Ridge Regression models** ready for immediate use
- Multiple model variants with different feature combinations
- Models stored as `.joblib` files for easy deployment
- Comprehensive model evaluation with MAPE, SMAPE, RMSE metrics
- Full source code provided for reference and model understanding
- Residual analysis and diagnostic plots for model validation

## Repository Structure

```
├── src/                                    # Source code (reference only)
│   ├── main.py                            # Model training pipeline (reference)
│   ├── predict.py                         # Prediction utilities
│   ├── ridge.py                           # Ridge regression implementation
│   ├── compare_models.py                  # Model comparison logic
│   ├── data_retrieval.py                  # Data fetching (reference)
│   ├── db_engine.py                       # Database connection (reference)
│   ├── model_persistence.py               # Model I/O utilities
│   ├── mape.py                            # Error metrics
│   ├── residual_plots.py                  # Diagnostic plots
│   ├── result_analysis.py                 # Results analysis
│   ├── plot_routes.py                     # Route visualization
│   ├── r_*.py                             # Ridge variants (reference)
│   └── ridge_od_old.py                    # Legacy implementation
│
├── models/                                 # Pre-trained models (USE THESE)
│   ├── demand_model.joblib               # Main demand model
│   ├── r_year_month_od_pob.joblib        # Variant: with population
│   ├── r_year_month_od_pob_distance.joblib  # Variant: with distance
│   ├── r_year_month_od_pob_ppp.joblib    # Variant: with GDP per capita
│   └── r_year_month_od_pob_ppp_distance.joblib  # Variant: full features
│
├── paper/                                  # Research documentation
│   └── A Ridge Regression Model for Estimating Air Passenger Flows in Europe.pdf
│
├── .gitignore                              # Git ignore configuration
└── ReadMe.md                               # This file
```

## Model Details

### Features Used

The model uses the following features:
- **Year**: Time variable (≥ 1993)
- **Month**: 1-12, with one-hot encoding (drop first category)
- **LnP1**: Log of origin airport catchment area population (50km radius)
- **LnP2**: Log of destination airport catchment area population (50km radius)
- **LnGdpPc1**: Log of origin airport GDP per capita (PPP)
- **LnGdpPc2**: Log of destination airport GDP per capita (PPP)
- **LnDistance**: Log of great-circle distance between airports (meters)
- **OD**: Origin-Destination pair identifier

### Target Variable

- **LnY**: Log of monthly passenger flows (natural logarithm)

### Model Architecture

```python
Pipeline(
    ColumnTransformer([
        ('num', StandardScaler(), ['Year', 'LnP1', 'LnP2', 'LnGdpPc1', 'LnGdpPc2']),
        ('mo', OneHotEncoder(drop='first'), ['Month']),
        ('od', OneHotEncoder(), ['OD'])
    ]),
    Ridge(alpha=10.0, fit_intercept=True)
)
```

## Usage: Loading and Using Pre-trained Models

### Example 1: Basic Prediction with Main Model

```python
import joblib
import numpy as np
import pandas as pd

# Load the pre-trained model
model = joblib.load('models/demand_model.joblib')

# Create input data as a DataFrame
# Required columns: Year, Month, LnP1, LnP2, LnGdpPc1, LnGdpPc2, LnDistance, OD
data = pd.DataFrame([{
    'Year': 2025,
    'Month': 3,
    'LnP1': np.log(11850000),       # Log of origin population
    'LnP2': np.log(12389635),       # Log of destination population
    'LnGdpPc1': np.log(45000),      # Log of origin GDP per capita
    'LnGdpPc2': np.log(48000),      # Log of destination GDP per capita
    'LnDistance': np.log(343000),   # Log of distance in meters
    'OD': 'CDG-LHR'                 # Origin-Destination pair
}])

# Make prediction
log_passengers = model.predict(data)[0]
passengers = np.exp(log_passengers)

print(f"Predicted monthly passengers: {passengers:,.0f}")
```

### Example 2: Batch Predictions with Multiple Routes

```python
import joblib
import numpy as np
import pandas as pd

# Load model
model = joblib.load('models/demand_model.joblib')

# Define multiple routes
routes = [
    {'Year': 2025, 'Month': 3, 'LnP1': np.log(11850000), 'LnP2': np.log(12389635),
     'LnGdpPc1': np.log(45000), 'LnGdpPc2': np.log(48000), 'LnDistance': np.log(343000), 'OD': 'CDG-LHR'},
    
    {'Year': 2025, 'Month': 3, 'LnP1': np.log(5500000), 'LnP2': np.log(6700000),
     'LnGdpPc1': np.log(42000), 'LnGdpPc2': np.log(44000), 'LnDistance': np.log(750000), 'OD': 'BRU-FRA'},
]

# Create DataFrame
data = pd.DataFrame(routes)

# Make predictions
log_predictions = model.predict(data)
predictions_data = data.copy()
predictions_data['predicted_passengers'] = np.exp(log_predictions)

print(predictions_data[['OD', 'Year', 'Month', 'predicted_passengers']])
```

### Example 3: Comparing Model Variants

```python
import joblib
import numpy as np
import pandas as pd

# Load all available model variants
models = {
    'basic': joblib.load('models/demand_model.joblib'),
    'with_distance': joblib.load('models/r_year_month_od_pob_distance.joblib'),
    'with_gdp': joblib.load('models/r_year_month_od_pob_ppp.joblib'),
    'full': joblib.load('models/r_year_month_od_pob_ppp_distance.joblib'),
}

# Create input for a route
data = pd.DataFrame([{
    'Year': 2025,
    'Month': 3,
    'LnP1': np.log(11850000),
    'LnP2': np.log(12389635),
    'LnGdpPc1': np.log(45000),
    'LnGdpPc2': np.log(48000),
    'LnDistance': np.log(343000),
    'OD': 'CDG-LHR'
}])

# Compare predictions
print("Model Predictions for CDG-LHR route (March 2025):")
for name, model in models.items():
    try:
        pred = np.exp(model.predict(data)[0])
        print(f"  {name:20s}: {pred:>12,.0f} passengers")
    except Exception as e:
        print(f"  {name:20s}: Model incompatible with input features")
```

## Model Artifacts

### Available Pre-trained Models in `models/` Directory

| Model File | Features | Use Case |
|-------|----------|----------|
| `demand_model.joblib` | Year, Month, OD | Default model; basic feature set |
| `r_year_month_od_pob.joblib` | + Population (P1, P2) | Includes catchment population effects |
| `r_year_month_od_pob_distance.joblib` | + Distance | Adds distance decay effects |
| `r_year_month_od_pob_ppp.joblib` | + GDP per capita | Includes economic development factors |
| `r_year_month_od_pob_ppp_distance.joblib` | + Distance + GDP | Complete feature set; most comprehensive |

All models use **Ridge Regression** with regularization (alpha=10.0) and are trained on European air traffic data.

## Data Requirements for Model Input

All pre-trained models expect input data with the following features (log-transformed):

- **Year**: Time variable (e.g., 2025)
- **Month**: 1-12 (month of the year)
- **LnP1**: Log of origin airport catchment area population (50km radius)
- **LnP2**: Log of destination airport catchment area population (50km radius)
- **LnGdpPc1**: Log of origin airport GDP per capita (PPP)
- **LnGdpPc2**: Log of destination airport GDP per capita (PPP)
- **LnDistance**: Log of great-circle distance between airports (meters)
- **OD**: Origin-Destination pair identifier (string, e.g., "CDG-LHR")

**Note**: All numeric features should be **pre-computed as natural logarithms** before passing to the model.

### Target Output

- **Log-transformed passengers**: Natural logarithm of monthly passenger flows
- To get actual passenger counts, apply `np.exp()` to the model output

## Model Performance Metrics

The pre-trained models were evaluated using:

- **RMSE (log scale)**: Root Mean Squared Error on log-transformed predictions
- **MAPE**: Mean Absolute Percentage Error
- **SMAPE**: Symmetric Mean Absolute Percentage Error  
- **WMAPE**: Weighted Mean Absolute Percentage Error

Refer to the research paper for detailed performance comparisons between model variants.

## Quick Start

1. **Load a model**: `model = joblib.load('models/demand_model.joblib')`
2. **Prepare data**: Create a pandas DataFrame with required features
3. **Predict**: `log_predictions = model.predict(data)`
4. **Transform output**: `predictions = np.exp(log_predictions)`

## Source Code Organization

The source code is provided for reference and documentation purposes:

- **Training utilities** (reference): `main.py`, `ridge.py`, `compare_models.py`
- **Data handling** (reference): `data_retrieval.py`, `db_engine.py`
- **Prediction utilities**: `predict.py`, `model_persistence.py`
- **Analysis tools** (reference): `mape.py`, `residual_plots.py`, `result_analysis.py`

**⚠️ Do not modify or retrain the models** - use the pre-trained versions provided.

## Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
joblib>=1.1.0
```

Optional (for exploration only):
```
matplotlib
sqlalchemy
psycopg2
```

## Setup

1. Clone or download the repository
2. Install required dependencies: `pip install -r requirements.txt`
3. Pre-trained models are ready to use in the `models/` directory
4. See Usage examples above to get started

## References

- **Paper**: "A Ridge Regression Model for Estimating Air Passenger Flows in Europe"
- **Method**: Ridge Regression with regularization (alpha=10.0)
- **Domain**: European air traffic demand forecasting
- **Data**: PostgreSQL database with monthly air traffic flows and airport characteristics
