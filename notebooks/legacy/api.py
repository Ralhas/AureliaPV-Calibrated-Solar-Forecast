"""Docstring intentionally concise for maintainability."""

    m = joblib.load("artifacts/model.pkl")
    ts = pd.to_datetime(req.timestamps, utc=True)
    preds = m.predict(ts)
    return {"quantiles": {str(k): v.tolist() for k,v in preds.items()}}
