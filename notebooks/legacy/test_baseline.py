
import pandas as pd, numpy as np
from pvlead.models import HourlyQuantileBaseline

def test_baseline_shapes():
    ts = pd.date_range("2024-01-01", periods=48, freq="H", tz="UTC")
    y = np.sin(np.arange(48)/8.0)
    df = pd.DataFrame({"timestamp": ts, "power_kw": y})
    m = HourlyQuantileBaseline()
    m.fit(df)
    preds = m.predict(ts[-24:])
    assert set(["0.1","0.5","0.9"]).issubset(set(preds.keys()))
    for q, arr in preds.items():
        assert len(arr)==24
