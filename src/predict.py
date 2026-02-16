from pandas import DataFrame
from numpy import log as ln
import numpy as np

def query(year, month, pop1, pop2, gdppc1, gdppc2, distance, od):
    """
    Creates a DataFrame with the variables.
    year: integer, greater or equal to 1993
    month: integer, 1...12
    pop1: integer, population in the catchment area (50km) around the origin airport
    pop2: integer, population in the catchment area (50km) around the destination airport
    gdpppc1: float, GDP per capita in purchasing power parity of the origin airport
    gdpppc2: float, GDP per capita in purchasing power parity of the destination airport
    distance: float, great-circle distance between origin and destination in meters
    """
    return DataFrame([ 
        { 
            "Year": year, 
            "Month": month, 
            "LnP1": ln(pop1), 
            "LnP2": ln(pop2), 
            "LnGdpPc1": ln(gdppc1), 
            "LnGdpPc2": ln(gdppc2), 
            "LnDistance": ln(distance),
            "OD":od}
        ])

def model_parameters_for(model, month, origin, destination):
    """
    Given a fitted model and input values (month, origin, destination),
    return the model parameters needed to compute the forecast for that input.
    """
    ridge = model.named_steps['ridge']
    ct = model.named_steps['columntransformer']

    scaler = ct.named_transformers_['num']
    numeric_features = ct.transformers_[0][2]  # ['Year', 'LnP1', 'LnP2', 'LnGdpPc1', 'LnGdpPc2']

    # Get dummy encoders and their feature names
    month_encoder = ct.named_transformers_['mo']
    od_encoder = ct.named_transformers_['od']
    month_categories = month_encoder.get_feature_names_out(['Month'])
    od_categories = od_encoder.get_feature_names_out(['OD'])

    # Assemble full feature names in correct order
    feature_names = (
        [f"num__{name}" for name in numeric_features] +
        list(month_categories) +
        list(od_categories)
    )

    coefs = ridge.coef_

    # Prepare base output
    result = {
        
    }

    # Add weights, means, and scales for numeric variables
    for i, name in enumerate(numeric_features):
        prefix = name.lower()
        result[f"{prefix}_w"] = coefs[i]
        result[f"{prefix}_mean"] = scaler.mean_[i]
        result[f"{prefix}_scale"] = scaler.scale_[i]

    # Handle month dummy: drop='first' means Month_1 is not present
    if month > 1:
        month_feature = f"mo__Month_{month}"
        if month_feature in feature_names:
            idx = feature_names.index(month_feature)
            result['month_effect'] = coefs[idx]
        else:
            result['month_effect'] = 0.0
    else:
        result['month_effect'] = 0.0

    # Handle OD dummy (full OneHotEncoder, no drop)
    od_key = f"OD_{origin}-{destination}"
    if od_key in feature_names:        
        idx = feature_names.index(od_key)
        result['od_effect'] = coefs[idx]
    else:
        result['od_effect'] = 0.0

    result['intercept'] = ridge.intercept_

    return result

def pretty_print(d):
    for k, v in d.items():
        if isinstance(v, (np.floating, np.integer)):
            v = float(v)
        print(f"{k:20s}: {v}")
