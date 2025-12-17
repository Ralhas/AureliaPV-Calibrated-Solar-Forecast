
"""Metrics for PV forecasting."""
from __future__ import annotations
import numpy as np
import pandas as pd

def mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred)**2)))

def coverage(y_true, q_low, q_high) -> float:
    y_true = np.asarray(y_true); q_low = np.asarray(q_low); q_high = np.asarray(q_high)
    return float(np.mean((y_true >= q_low) & (y_true <= q_high)))

def pinball_loss(y_true, y_pred, q: float) -> float:
    e = y_true - y_pred
    return float(np.mean(np.maximum(q*e, (q-1)*e)))
