import pandas as pd

def conformalize(y_df: pd.DataFrame, preds: pd.DataFrame, coverage=0.8):
    # Simple symmetric residual quantiles placeholder for demo purposes
    # Replace with proper CQR/CQR++ using nonconformity scores.
    resid = (y_df.iloc[-len(preds):].values.flatten() - preds.values.flatten())
    q = (1 - coverage)/2
    import numpy as np
    lo = preds.values.flatten() - abs(np.quantile(resid, 1-q))
    hi = preds.values.flatten() + abs(np.quantile(resid, 1-q))
    qlo = pd.Series(lo, name="qlo")
    qhi = pd.Series(hi, name="qhi")
    qmid = preds.iloc[:,0]
    return qlo.to_frame(), qmid.to_frame(), qhi.to_frame()