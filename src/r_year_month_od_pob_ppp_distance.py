# model_definition.py
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

# --- Feature Lists ---
NUMERIC_VARIABLES = ['Year', 'LnP1', 'LnP2', 'LnGdpPc1', 'LnGdpPc2', 'LnDistance']
DUMMY_VARIABLES = ['OD', 'Month', "Gdp1IsEstimated","Gdp2IsEstimated", "Covid"]
X_COLS = NUMERIC_VARIABLES + DUMMY_VARIABLES

def define_model() ->tuple["sklearn.Pipeline", list[str], list[str]]:
    """
    Defines the preprocessing steps and the Ridge regression model.
    Returns: The complete sklearn pipeline model.
    """
    # 1. Preprocessing/Transformation Pipeline
    ct = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_VARIABLES),
        # Month: Drop first category to avoid perfect multicollinearity (dummy trap)
        ("mo", OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=True), ['Month']),
        # OD: Keep all categories for interpretation ease (Ridge handles collinearity)
        ("od", OneHotEncoder(handle_unknown='ignore', sparse_output=True), ['OD'])
    ], sparse_threshold=1.0) # sparse_threshold=1.0 ensures a dense output for the Ridge model
    
    # 2. Final Model Pipeline
    model = make_pipeline(ct, Ridge(alpha=10.0, fit_intercept=True, random_state=0))
    
    return model, X_COLS, NUMERIC_VARIABLES