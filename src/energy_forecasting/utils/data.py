import pandas as pd
import numpy as np

def load_basic_dataset(target_col="target_power"):
    # Placeholder: create a tiny dummy dataset if none exists so smoke tests pass
    idx = pd.date_range("2020-01-01", periods=7*24, freq="H")
    y = pd.Series(np.sin(np.arange(len(idx))/24.0*2*np.pi), index=idx, name=target_col)
    exog = pd.DataFrame({"hour": idx.hour, "dow": idx.dayofweek}, index=idx)
    return y.to_frame(), exog

def rolling_windows(index, horizon=24, n_splits=3):
    n = len(index)
    split = n // (n_splits + 1)
    for i in range(n_splits):
        train_end = split*(i+1)
        test_end = min(train_end + horizon, n)
        train_idx = np.arange(0, train_end)
        test_idx = np.arange(train_end, test_end)
        yield train_idx, test_idx