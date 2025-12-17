
from typing import Optional, Dict, List, Any
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np

from energy_forecasting.models.registry import load_model, load_ensemble

app = FastAPI(title="PV Forecast Service")

class ForecastRequest(BaseModel):
    model: str = "lgbm"  # or nhits, nbeats, patchtst, ensemble
    ensemble: Optional[str] = None         # "lgbm,nhits"
    weights: Optional[str] = None          # "0.4,0.6"
    horizon: int = 24
    freq: str = "H"
    quantiles: Optional[List[float]] = None  # e.g. [0.1, 0.5, 0.9]
    ds: List[str]  # ISO timestamps for history
    y: List[float] # historical target values aligned with ds
    X: Optional[Dict[str, List[Any]]] = None  # optional exogenous features aligned by position to ds

def _to_frames(ds: List[str], y: List[float], X: Optional[Dict[str, List[Any]]]):
    idx = pd.to_datetime(pd.Series(ds))
    y_df = pd.Series(y, index=idx, name="target").to_frame()
    if X:
        X_df = pd.DataFrame(X, index=idx)
    else:
        X_df = pd.DataFrame(index=idx)
    return y_df, X_df

@app.post("/predict")
def predict(req: ForecastRequest):
    q = tuple(sorted(set(req.quantiles or [0.1, 0.5, 0.9])))
    y_df, X_df = _to_frames(req.ds, req.y, req.X)
    if req.model.lower() == "ensemble":
        m = load_ensemble(req.ensemble or "lgbm,nhits", weights=req.weights, h=req.horizon, freq=req.freq, quantiles=q)
    else:
        m = load_model(req.model, h=req.horizon, freq=req.freq, quantiles=q)
    # Fit on provided history (demo service). In production, load a persisted model instead.
    m.fit(y_df, X_df)
    preds = m.predict(y_df, X_df, h=req.horizon)
    out = {}
    for col in preds.columns:
        out[col] = preds[col].astype(float).tolist()
    return {"horizon": req.horizon, "freq": req.freq, "predictions": out}
