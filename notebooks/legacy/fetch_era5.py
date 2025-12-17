
"""
ERA5 fetch template using cdsapi. Requires CDS credentials (~/.cdsapirc).
This script saves a merged parquet at data/era5.parquet with columns: timestamp, t2m, u10, v10, ssrd, tcc
"""
from pathlib import Path
import pandas as pd
import os
try:
    import cdsapi  # type: ignore
except Exception as e:
    print("cdsapi not installed. `pip install cdsapi` to enable ERA5 download."); cdsapi=None

DATA = Path("data")
OUT = DATA/"era5.parquet"

def main():
    DATA.mkdir(exist_ok=True, parents=True)
    if cdsapi is None:
        # Create a placeholder file to unblock pipeline
        print("Creating placeholder ERA5 file...")
        idx = pd.date_range("2024-06-01", periods=240, freq="H", tz="UTC")
        df = pd.DataFrame({"timestamp": idx, "t2m":0.0, "u10":0.0, "v10":0.0, "ssrd":0.0, "tcc":0.0})
        df.to_parquet(OUT); print("Saved", OUT); return
    # Example request (customize area/time/variables)
    c = cdsapi.Client()
    # NOTE: Provide a real request here for your site/time range.
    # After download, parse to a pandas DataFrame with UTC timestamps and save to OUT.
    raise NotImplementedError("Fill cdsapi request as needed for your site/time window.")

if __name__ == "__main__":
    main()
