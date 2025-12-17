
"""Thin meteo layer for PV: given a Site(lat, lon, tz) and a time index I compute
solar_zenith / solar_azimuth and, when pvlib is around, clearsky_ghi. If pvlib
isn’t installed, I return NaNs so the pipeline stays up.

solar_position(idx, site): shift to site.tz for pvlib math, run solarposition
and clearsky (Ineichen), return zenith/azimuth/ghi.
merge_meteo_features(df, <timestamp_col>, site): parse <timestamp_col> as UTC,
call solar_position, and attach ['solar_zenith','solar_azimuth','clearsky_ghi']
back row-aligned—no surprises for the rest of the schema. """

"""
Meteorology & Solar Geometry utilities for PV forecasting.
Adds solar-position features (and clearsky GHI) via pvlib when available.
Safe to import even if pvlib is missing (returns NaNs gracefully).
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional, Tuple
import pandas as pd

try:
    import pvlib  # type: ignore
except Exception:
    pvlib = None


@dataclass
class Site:
    lat: float
    lon: float
    tz: str = "UTC"
    altitude: Optional[float] = None


def solar_position(df_time: pd.DatetimeIndex, site: Site) -> pd.DataFrame:
    """Compute solar zenith/azimuth and clearsky if pvlib available.
    Returns NaN columns if pvlib missing so pipeline doesn't crash.
    """
    out = pd.DataFrame(index=df_time)
    if pvlib is None:
        out["solar_zenith"] = math.nan
        out["solar_azimuth"] = math.nan
        out["clearsky_ghi"] = math.nan
        return out

    # Convert to local tz for pvlib math
    times_local = df_time.tz_convert(site.tz)

    # Solar position
    spa = pvlib.solarposition.get_solarposition(times_local, site.lat, site.lon)

    # Clearsky via Location.get_clearsky (Ineichen) when available
    cs = None
    if hasattr(pvlib.clearsky, "ineichen"):
        loc = pvlib.location.Location(site.lat, site.lon, tz=site.tz, altitude=site.altitude)
        cs = loc.get_clearsky(times_local, model="ineichen")  # columns: ghi, dni, dhi

    out["solar_zenith"] = spa["zenith"]
    out["solar_azimuth"] = spa["azimuth"]
    if cs is not None and "ghi" in cs:
        out["clearsky_ghi"] = cs["ghi"]
    else:
        out["clearsky_ghi"] = math.nan
    return out


def merge_meteo_features(df: pd.DataFrame, timestamp_col: str, site: Site) -> pd.DataFrame:
    """Attach basic solar geometry & (optional) clearsky to dataframe."""
    # Parse timestamps as UTC tz-aware index
    idx = pd.to_datetime(df[timestamp_col], utc=True)

    sp = solar_position(idx, site).reset_index(drop=True)
    df2 = df.reset_index(drop=True).copy()
    df2[["solar_zenith", "solar_azimuth", "clearsky_ghi"]] = sp[
        ["solar_zenith", "solar_azimuth", "clearsky_ghi"]
    ]
    return df2
