
"""Plot helpers (save-only) for PV forecasting."""
from __future__ import annotations
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def save_fan_chart(ts, y_true, p10, p50, p90, out_path: str|Path, title: str="Forecast Fan Chart"):
    ts = pd.to_datetime(ts)
    plt.figure(figsize=(10,4))
    # Uncertainty band
    plt.fill_between(ts, p10, p90, alpha=0.2, label="P10–P90")
    # Median and truth
    plt.plot(ts, p50, label="P50")
    plt.plot(ts, y_true, label="Actual", linewidth=1.2)
    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Power (kW)")
    plt.legend(loc="best")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
