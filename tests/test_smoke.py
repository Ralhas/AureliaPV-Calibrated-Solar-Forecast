
# Quick smoke/contract check for the LightGBM baseline. I’m not testing accuracy here; I just want to see that load_model("lgbm", h=12) fits and predicts without errors
# and returns 12 rows. In other words: is the API surface OK and does the registry
# wiring work end-to-end?
# Dependency note: if lightgbm isn’t installed, this may raise ImportError; in CI I’d rather pytest.skip than fail the whole run for that.
# Future notes: Also assert there’s a usable point forecast column ('pred' or 'q0.5').Fix a seed and add a basic determinism check Sanity-check index alignment / NaN rate, and keep runtime short.



from energy_forecasting.models.registry import load_model
from energy_forecasting.utils.data import load_basic_dataset

def test_smoke_train_predict():
    y_df, X_df = load_basic_dataset()
    m = load_model("lgbm", h=12)
    m.fit(y_df, X_df)
    preds = m.predict(y_df, X_df, h=12)
    assert len(preds) == 12