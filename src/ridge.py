import os
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from residual_plots import residual_plots   # <-- ensure your file is plots.py (plural)
from mape import mape, smape, wmape, wsmape

# --- DB ---
pg_url = (
    "postgresql+psycopg2://{user}:{pwd}@{host}:{port}/{db}".format(
        user=os.getenv("PGUSER","postgres"),
        pwd=os.getenv("PGPASSWORD","71.07.06"),
        host=os.getenv("PGHOST","localhost"),
        port=os.getenv("PGPORT","5432"),
        db=os.getenv("PGDATABASE","nl_bfl_dev")
    )
)
engine = create_engine(pg_url, pool_pre_ping=True)
sql_base = 'select * from "AirODMonthly_Features" WHERE "Use" = :use_flag'

with engine.connect() as conn:
    train = pd.read_sql_query(text(sql_base), conn, params={"use_flag": "R"})
    test  = pd.read_sql_query(text(sql_base), conn, params={"use_flag": "T"})

# --- feature list ---
X_cols = ['Year','LnP1','LnP2', 'LnGdpPc1', 'LnGdpPc2', 'Month']

y_tr = train['LnY'].to_numpy()
y_te = test['LnY'].to_numpy()

ct = ColumnTransformer([
    ("num", StandardScaler(), ['Year','LnP1','LnP2','LnGdpPc1', 'LnGdpPc2']),
    ("mo",  OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=True), ['Month'])
], sparse_threshold=1.0)

model = make_pipeline(ct, Ridge(alpha=10.0, fit_intercept=True, random_state=0))
model.fit(train[X_cols], y_tr)

train['LnY_hat'] = model.predict(train[X_cols])
test['LnY_hat']  = model.predict(test[X_cols])

rmse_tr = float(np.sqrt(mean_squared_error(y_tr, train['LnY_hat'])))
rmse_te = float(np.sqrt(mean_squared_error(y_te,  test['LnY_hat'])))
print({"RMSE_train_log": rmse_tr, "RMSE_test_log": rmse_te})

y_tr_true = np.exp(train['LnY'].to_numpy())
y_tr_pred = np.exp(train['LnY_hat'].to_numpy())
y_te_true = np.exp(test['LnY'].to_numpy())
y_te_pred = np.exp(test['LnY_hat'].to_numpy())

print("MAPE train:", mape(y_tr_true, y_tr_pred))
print("MAPE test :", mape(y_te_true, y_te_pred))
print("sMAPE train:", smape(y_tr_true, y_tr_pred))
print("sMAPE test :", smape(y_te_true, y_te_pred))

print(model)
print(model.named_steps)

names = ct.get_feature_names_out(
    ['Year','LnP1','LnP2','LnGdpPc1','LnGdpPc2','Month']
)
#print(names)

ridge = model.named_steps['ridge']
coefs = ridge.coef_        # same length as names
intercept = ridge.intercept_
for n, c in zip(names, coefs):
    print(f"{n:25s} {c: .6f}")
print("intercept:", intercept)

r2_tr = model.score(train[X_cols], y_tr)
r2_te = model.score(test[X_cols],  y_te)
print({"R2_train_log": r2_tr, "R2_test_log": r2_te})

# sanity check counts before plotting
print("Rows -> train:", len(train), " test:", len(test))
residual_plots(train, test)
