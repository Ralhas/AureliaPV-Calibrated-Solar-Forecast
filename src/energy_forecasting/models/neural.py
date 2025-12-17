import pandas as pd

class NFWrapper:
    def __init__(self, arch="nhits", h=24, freq="H", **kwargs):
        self.arch = arch
        self.h = h
        self.freq = freq
        self.model = None

    def fit(self, y_df: pd.DataFrame, X_df: pd.DataFrame=None):
        # NOTE: Placeholder to keep the repo light for now.
        # In a real run, import neuralforecast and map arch -> model class with proper dataset.
        self.model = "fitted"

    def predict(self, y_df: pd.DataFrame, X_df: pd.DataFrame=None, h: int=None):
        # naive seasonal-ish baseline so CI can run; replace with real model outputs
        import numpy as np
        h = h or self.h
        last = y_df.iloc[-h:].values.flatten()
        pred = pd.Series(last, name="pred")
        return pred.to_frame()