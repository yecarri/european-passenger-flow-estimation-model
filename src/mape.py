import numpy as np

def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return 100.0 * np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps))

def smape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return 200.0 * np.mean(np.abs(y_true - y_pred) / denom)

def wmape(y_true, y_pred, eps=1e-9):
    # Weighted MAPE with weights proportional to actuals
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    return 100.0 * np.sum(np.abs(y_true - y_pred)) / np.maximum(np.sum(np.abs(y_true)), eps)

def wsmape(y_true, y_pred, weights=None, eps=1e-9):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if weights is None:
        weights = np.ones_like(y_true)
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return 200.0 * np.average(np.abs(y_true - y_pred) / denom, weights=weights)