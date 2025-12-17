
import pytest, pandas as pd
from datetime import datetime, timedelta
try:
    from pvlead.meteorology import add_solar_position
    import pvlib  # noqa: F401
    PVLIB_AVAIL = True
except Exception:
    PVLIB_AVAIL = False

@pytest.mark.skipif(not PVLIB_AVAIL, reason="pvlib not installed")
def test_solar_feature_columns():
    idx = pd.date_range("2024-06-01", periods=24, freq="H", tz="UTC")
    df = pd.DataFrame(index=idx).reset_index().rename(columns={"index": "timestamp"})
    out = add_solar_position(df, ts_col="timestamp", lat=37.0, lon=35.3, altitude_m=100.0, tz="Europe/Istanbul")
    for col in ["solar_zenith","solar_azimuth","dni_cs","ghi_cs","dhi_cs"]:
        assert col in out.columns
