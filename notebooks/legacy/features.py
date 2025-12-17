"""Docstring intentionally concise for maintainability."""

    x = df.copy()
    ts = pd.to_datetime(x[ts_col], utc=True)
    x['hour'] = ts.dt.hour
    x['dow'] = ts.dt.dayofweek
    x['month'] = ts.dt.month
    return x
