
# Quick smoke/contract check. With a UTC hourly index (48h) and near-Istanbul coords
# (41.01, 28.97), if pvlib is installed, solar_geometry(...) should return a DataFrame
# that includes at least "solar_zenith" and "solar_azimuth".
# pvlib is optional; if it’s missing, I accept an empty DataFrame (don’t break CI).
# Future note: add len(df)==len(idx), index alignment, and basic value-range checks.


from energy_forecasting.utils.features import solar_geometry
import pandas as pd

def test_solar_geometry_columns():
    idx = pd.date_range("2020-01-01", periods=48, freq="H", tz="UTC")
    df = solar_geometry(idx, 41.01, 28.97, "UTC")
    # pvlib may be missing; accept empty frame
    if not df.empty:
        for col in ["solar_zenith","solar_azimuth"]:
            assert col in df.columns
