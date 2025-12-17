#  Reyhan's Note
# Hourly solar-geometry dump with pvlib. I pass lat/lon + a timezone, build a
# timezone-aware hourly index from --start to --end, call get_solarposition,
# and write out: timestamp, apparent_zenith, azimuth, and elevation (90 - apparent_zenith).
# Args I actually use: --lat --lon --tz --start --end
# (defaults: tz=Europe/Istanbul, range=2020-01-01..2020-12-31).
# This is a simple materializer—no modeling—so downstream code can read
# data/processed/solar_geom.csv as a ready feature file. Requires pvlib.


import argparse
import pandas as pd
from pvlib.solarposition import get_solarposition
from pvlib.location import Location
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--tz", default="Europe/Istanbul")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--end", default="2020-12-31")
    args = p.parse_args()

    times = pd.date_range(args.start, args.end, freq="H", tz=args.tz)
    loc = Location(args.lat, args.lon, tz=args.tz)
    sp = get_solarposition(times, args.lat, args.lon)
    out = pd.DataFrame({
        "timestamp": times,
        "apparent_zenith": sp["apparent_zenith"].values,
        "azimuth": sp["azimuth"].values,
        "elevation": 90 - sp["apparent_zenith"].values
    })
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out.to_csv("data/processed/solar_geom.csv", index=False)
    print("Wrote data/processed/solar_geom.csv")

if __name__ == "__main__":
    main()