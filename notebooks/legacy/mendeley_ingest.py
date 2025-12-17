
# Helper to turn a multi-sheet PV Excel into one clean dataset (UTC timestamps) and
# split train/test per site. Default timezone is **Europe/Lisbon** (override with --tz).
#
# What I do:
# Treat each sheet as a site; detect timestamp (Date/Datetime/...), localize to
#   **Europe/Lisbon** by default, then convert to UTC (drop DST ambiguities).
# Normalize common energy columns: power_kWh, specific_kWh_per_kWp, co2_tons.
# Build the target 'power': prefer power_kWh, otherwise specific_kWh_per_kWp.
# For each site, send the last `test_days` to test, the rest to train; write
#   `outdir/train.csv` and `outdir/test.csv`.

# Example:
#   python scripts/normalize_excel.py \
#     --xlsx plants.xlsx \
#     --tz Europe/Lisbon \
#     --test_days 7 \
#     --outdir data/processed



#!/usr/bin/env python3
"""Excel → tidy PV dataset → UTC timestamps → site-wise train/test split."""

import argparse
from pathlib import Path
from typing import Optional
import pandas as pd

# helpers

def _infer_ts(df: pd.DataFrame) -> pd.Series:
    """Best-effort timestamp detection from common column names."""
    for k in ['Date','Datetime','Timestamp','date','datetime','timestamp']:
        if k in df.columns:
            return pd.to_datetime(df[k], errors='coerce')
    raise ValueError("Timestamp column not found")

def read_excel(path: str, tz: str = "Europe/Lisbon") -> pd.DataFrame:
    """Read multi-sheet Excel, normalize columns, localize to tz, convert to UTC."""
    book = pd.read_excel(path, sheet_name=None)
    frames = []

    for sheet, df in (book or {}).items():
        if df is None or df.empty:
            continue

        ts = _infer_ts(df)

        out = pd.DataFrame({
            "timestamp": pd.to_datetime(ts, errors="coerce"),
            "site_id": str(sheet)
        })

        # Map common columns
        def pick(*names) -> Optional[pd.Series]:
            for n in names:
                if n in df.columns:
                    return pd.to_numeric(df[n], errors="coerce")
            return None

        out["power_kWh"] = pick("Produced Energy (kWh)", "Energy (kWh)", "Production (kWh)")
        out["specific_kWh_per_kWp"] = pick("Specific Energy (kWh/kWp)")
        out["co2_tons"] = pick("CO2 Avoided (tons)", "CO2 (tons)")

        frames.append(out)

    if not frames:
        raise ValueError("No usable sheets found in the Excel file.")

    data = pd.concat(frames, ignore_index=True).dropna(subset=["timestamp"])

    # Ensure tz-aware → local tz → UTC
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=False)
    try:
        data["timestamp"] = (
            data["timestamp"]
            .dt.tz_localize(tz, nonexistent='shift_forward', ambiguous='NaT')
            .dt.tz_convert('UTC')
        )
    except Exception:
        # If already tz-aware, just convert; else fail loudly
        if getattr(data["timestamp"].dtype, "tz", None) is not None:
            data["timestamp"] = data["timestamp"].dt.tz_convert("UTC")
        else:
            raise

    # Drop rows that became NaT (DST ambiguity etc.)
    data = data.dropna(subset=["timestamp"])

    data = data.sort_values(["site_id","timestamp"]).reset_index(drop=True)

    # Target column with validity check
    has_power = ("power_kWh" in data) and data["power_kWh"].notna().any()
    has_spec  = ("specific_kWh_per_kWp" in data) and data["specific_kWh_per_kWp"].notna().any()

    if has_power:
        data["power"] = data["power_kWh"].astype(float)
    elif has_spec:
        data["power"] = data["specific_kWh_per_kWp"].astype(float)
    else:
        raise ValueError("Neither energy nor specific energy columns are present with usable values.")

    return data

def split_save(data: pd.DataFrame, outdir: str, test_days: int = 7) -> None:
    """Per-site temporal split: last `test_days` → test, rest → train."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)

    rows_train, rows_test = [], []
    for sid, g in data.groupby("site_id", sort=False):
        g = g.sort_values("timestamp")
        cutoff = g["timestamp"].max() - pd.Timedelta(days=test_days)
        rows_train.append(g[g["timestamp"] <= cutoff])
        rows_test.append(g[g["timestamp"] > cutoff])

    pd.concat(rows_train, ignore_index=True).to_csv(out / "train.csv", index=False)
    pd.concat(rows_test,  ignore_index=True).to_csv(out / "test.csv",  index=False)

def main() -> None:
    ap = argparse.ArgumentParser(description="Normalize PV Excel and split into train/test.")
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--outdir", default="data/processed")
    ap.add_argument("--tz", default="Europe/Lisbon")
    ap.add_argument("--test_days", type=int, default=7)
    a = ap.parse_args()

    data = read_excel(a.xlsx, tz=a.tz)
    split_save(data, a.outdir, a.test_days)

    print(
        "Processed:", len(data),
        "rows, sites:", data['site_id'].nunique(),
        "| output:", str(Path(a.outdir).resolve())
    )

if __name__ == "__main__":
    main()
