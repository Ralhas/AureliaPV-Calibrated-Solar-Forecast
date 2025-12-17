
"""Thin wrappers around Nixtla's neuralforecast for NHITS / NBEATS / PatchTST.
This module is optional; if neuralforecast or torch are missing, functions raise informative errors.
"""
from __future__ import annotations
import pandas as pd
from typing import Dict, Any

try:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import NHITS, NBEATS, PatchTST
    NF_AVAIL = True
except Exception as e:
    NeuralForecast = None  # type: ignore
    NHITS = NBEATS = PatchTST = None  # type: ignore
    NF_AVAIL = False
    _IMPORT_ERR = e

def fit_predict(df: pd.DataFrame, h: int = 24, freq: str = "H", model: str = "nhits") -> pd.DataFrame:
    if not NF_AVAIL:
        raise ImportError(f"neuralforecast/torch not available: {_IMPORT_ERR}")
    # Expect df with columns: unique_id, ds, y
    if model == "nhits":
        models = [NHITS(h=h)]
    elif model == "nbeats":
        models = [NBEATS(h=h)]
    elif model == "patchtst":
        models = [PatchTST(h=h)]
    else:
        raise ValueError("model must be one of: nhits, nbeats, patchtst")

    nf = NeuralForecast(models=models, freq=freq)
    nf.fit(df)
    fcst = nf.predict()
    return fcst  # columns like y_hat


