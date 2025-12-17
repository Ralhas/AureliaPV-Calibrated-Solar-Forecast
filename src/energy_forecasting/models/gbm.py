import pandas as pd
import numpy as np

class LGBMWrapper:
    def __init__(self, h=24, freq="H", **kwargs):
        self.h = h

    def fit(self, y_df: pd.DataFrame, X_df: pd.DataFrame=None):
        return self

    def predict(self, y_df: pd.DataFrame, X_df: pd.DataFrame=None, h: int=None):
        h = h or self.h
        # naive last known value replication to keep CI fast
        last_val = y_df.iloc[-1].values[0]
        pred = pd.Series(np.repeat(last_val, h), name="pred")
        return pred.to_frame()