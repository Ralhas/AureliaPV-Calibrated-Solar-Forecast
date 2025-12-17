
"""Builds feature table by joining PV power and exogenous features and computing solar geometry/clearsky via pvlib if available."""
import pandas as pd
from pathlib import Path
from pvlead.meteorology import add_solar_position

DATA_DIR = Path("data")
RAW_PV = DATA_DIR / "pv_power.parquet"
OUT = DATA_DIR / "features.parquet"

# Site defaults; override by editing or via your own runner
LAT, LON, ALT, TZ = 37.0, 35.3, 100.0, "Europe/Istanbul"
TS_COL = "timestamp"

def main():
    assert RAW_PV.exists(), f"Missing {RAW_PV}. Put your PV power parquet here with columns: [timestamp, power_kw]"
    df_pv = pd.read_parquet(RAW_PV)
    df_pv[TS_COL] = pd.to_datetime(df_pv[TS_COL], utc=True)
    df = add_solar_position(df_pv, ts_col=TS_COL, lat=LAT, lon=LON, altitude_m=ALT, tz=TZ)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    print(f"Saved features -> {OUT.resolve()}")

if __name__ == "__main__":
    main()


    # Optional joins with weather sources
    era5_fp = data_dir / "era5.parquet"
    nsrdb_fp = data_dir / "nsrdb.parquet"
    if era5_fp.exists():
        df_era5 = pd.read_parquet(era5_fp)
        df = df.merge(df_era5, on=TS_COL, how="left")
    if nsrdb_fp.exists():
        df_nsr = pd.read_parquet(nsrdb_fp)
        df = df.merge(df_nsr, on=TS_COL, how="left")
