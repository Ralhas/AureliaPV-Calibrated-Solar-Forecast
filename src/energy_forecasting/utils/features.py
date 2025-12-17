
import pandas as pd

def make_time_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame(index=idx)
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["doy"] = idx.dayofyear
    return df

def add_lags(X: pd.DataFrame, y: pd.Series, lags=(1,24,48)):
    for l in lags:
        X[f"lag_{l}"] = y.shift(l)
    return X

def solar_geometry(idx: pd.DatetimeIndex, lat: float, lon: float, tz: str=None) -> pd.DataFrame:
    try:
        import pvlib
        if idx.tz is None and tz:
            idx = idx.tz_localize(tz)
        elif idx.tz is None:
            idx = idx.tz_localize("UTC")
        loc = pvlib.location.Location(latitude=lat, longitude=lon, tz=str(idx.tz))
        solpos = pvlib.solarposition.get_solarposition(idx, lat, lon)
        cs = loc.get_clearsky(idx, model="ineichen")
        out = pd.DataFrame(index=idx)
        out["solar_zenith"] = solpos["zenith"].values
        out["solar_azimuth"] = solpos["azimuth"].values
        for c in ["ghi","dni","dhi"]:
            if c in cs.columns:
                out[f"cs_{c}"] = cs[c].values
        return out.tz_convert(None) if out.index.tz is not None else out
    except Exception:
        return pd.DataFrame(index=idx)

def meteostat_weather(idx: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    try:
        from meteostat import Point, Hourly
        start = idx.min().to_pydatetime()
        end = idx.max().to_pydatetime()
        p = Point(lat, lon)
        data = Hourly(p, start, end).fetch()
        df = data.copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df.reindex(idx, method="nearest")
        keep = [c for c in ["temp","wspd","rhum","prcp"] if c in df.columns]
        df = df[keep].rename(columns={"rhum":"rel_hum","prcp":"precip"})
        return df
    except Exception:
        return pd.DataFrame(index=idx)
