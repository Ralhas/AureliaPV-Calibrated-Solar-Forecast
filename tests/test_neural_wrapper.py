
## Simple smoke/contract test: for NFWrapper('nhits'), fit/predict should run
# without errors, return a DataFrame of length h=12, and include at least a
# 'pred' column. The goal isn’t accuracy; it’s to check the API surface.

## Dependencies: if neuralforecast/torch are missing, .fit/.predict may raise
# ImportError. To avoid breaking CI unnecessarily, I might skip with pytest.skip.

## Future notes:
# Use pytest.mark.parametrize to try different arch values (nhits/nbeats/patchtst).
## Add a determinism check with a fixed seed.
## In quantile mode, also validate columns like 'q0.1/q0.5/q0.9'.
# Review shape/index alignment and runtime (keep the test lightweight).


from energy_forecasting.models.neural import NFWrapper
from energy_forecasting.utils.data import load_basic_dataset

def test_nfwrapper_smoke():
    y, X = load_basic_dataset()
    m = NFWrapper(arch="nhits", h=12)
    m.fit(y, X)
    preds = m.predict(y, X, h=12)
    assert len(preds) == 12
    assert "pred" in preds.columns
