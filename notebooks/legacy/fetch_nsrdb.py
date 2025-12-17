
"""
NSRDB fetch template. Requires an API key from NREL.
Saves data/nsrdb.parquet with columns like: timestamp, ghi, dni, dhi, cloud_type
"""
from pathlib import Path
import pandas as pd
import os

DATA = Path("data")
OUT = DATA/"nsrdb.parquet"

def main():
    DATA.mkdir(exist_ok=True, parents=True)
    # If you don't have API access yet, write a placeholder:
    idx = pd.date_range("2024-06-01", periods=240, freq="H", tz="UTC")
    df = pd.DataFrame({"timestamp": idx, "ghi":0.0, "dni":0.0, "dhi":0.0, "cloud_type":0})
    df.to_parquet(OUT)
    print("Saved placeholder to", OUT)
    # For real usage, replace with requests to NSRDB and proper parsing.

if __name__ == "__main__":
    main()
