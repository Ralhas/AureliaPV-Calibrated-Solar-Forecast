import numpy as np
import pandas as pd

def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true.values.flatten() - y_pred.values.flatten())))

def evaluate_point(y_true, y_pred):
    return {"mae": mae(y_true, y_pred)}

def evaluate_intervals(y_true, qlo, qhi, nominal=0.8):
    inside = ((y_true.values.flatten() >= qlo.values.flatten()) & (y_true.values.flatten() <= qhi.values.flatten())).mean()
    return {"coverage": float(inside), "nominal": float(nominal)}