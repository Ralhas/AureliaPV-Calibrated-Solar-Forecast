
import pandas as pd
from .registry import load_model

class Ensemble:
    def __init__(self, members, weights=None, h=24, freq="H", **kwargs):
        self.member_names = [m.strip() for m in members]
        self.h = h; self.freq=freq
        self.weights = weights or [1/len(self.member_names)]*len(self.member_names)
        self.models = []

    def fit(self, y_df: pd.DataFrame, X_df: pd.DataFrame=None):
        self.models = [load_model(n, h=self.h, freq=self.freq) for n in self.member_names]
        for m in self.models:
            m.fit(y_df, X_df)
        return self

    def predict(self, y_df: pd.DataFrame, X_df: pd.DataFrame=None, h:int=None):
        h = h or self.h
        preds = [m.predict(y_df, X_df, h=h) for m in self.models]
        out = pd.DataFrame(index=range(h))
        cols = set().union(*[set(p.columns) for p in preds])
        for c in cols:
            if c in ["pred","q0.1","q0.5","q0.9"] or c.startswith("q") or c.startswith("y_q"):
                vals = None
                for p, w in zip(preds, self.weights):
                    cc = c.replace("y_","")
                    if cc in p.columns:
                        vals = (p[cc].values*w) if vals is None else (vals + p[cc].values*w)
                if vals is not None:
                    out[c.replace("y_","")] = vals
        if "pred" not in out.columns and "q0.5" in out.columns:
            out["pred"] = out["q0.5"]
        return out
