# PV Power Forecasting — Reliable Baselines before Fancy Models

This repository reflects how I would build and ship a **first working version** under time pressure:
start small, keep the interfaces clean, and prove value with metrics that the business understands.
No buzzwords, just a pipeline I can maintain.

## What’s inside
`src/pvlead/data.py` — input contracts and simple validation
`src/pvlead/features.py` or equivalent — explicit, testable feature logic
`src/pvlead/train.py` — training entrypoint (CLI-friendly)
`src/pvlead/eval.py` — backtests and business-facing metrics
`src/pvlead/api.py` — a tiny FastAPI service for scoring

## Design notes (decisions I actually made)
**Reproducibility first.** Fixed seeds, time-aware splits, and no peeking across the maintenance/forecast boundary.
**Baselines before heroes.** I start with a transparent baseline, then add complexity only if it justifies itself on the same backtest.
**Readable configs.** Minimal knobs in code; everything else is in a config file so ops can change things without redeploying.
**Failure paths.** If inputs are incomplete or stale, the service fails loud with an actionable message.

## What didn’t work (and why I didn’t hide it)
Some feature ideas looked promising offline but hurt generalization in rolling tests.
Fancy models didn’t beat a tuned baseline on my splits—so they’re parked in a branch until I have stronger evidence.
Data freshness mattered more than model cleverness. I documented the exact points of fragility.

## How to run
```bash
# create env and install
python -m venv .venv && source .venv/bin/activate
pip install -e .

# train + evaluate
python -m pvlead.train
python -m pvlead.eval

# serve
uvicorn pvlead.api:app --reload
```

## Metrics I track

**Rolling-origin performance** (not random splits): MAE/RMSE and, when applicable, CRPS.
**Business-facing signal:** e.g., avoided SLA breaches/downtime, empirical coverage at the chosen nominal level.
**Honest error bars:** dispersion across folds (std/IQR) and interval-width diagnostics.

**Ship rule:** if RMSE improves but coverage/calibration degrades, it doesn’t ship.


## Next steps
Tighten input validation and add smoke tests in CI
Add one step of complexity (only if it clears the baseline clearly)
Write a short postmortem per release candidly describing misses

---

## What’s new in v3 (meteorology + MLOps hardening)

**Meteorology & Solar Geometry**
New module: `src/pvlead/meteorology.py`
Features injected: `solar_zenith`, `solar_azimuth`, `clearsky_ghi` (via `pvlib` if available).
Plug-and-play API: `merge_meteo_features(df, timestamp_col, site)` adds columns without breaking pipelines if `pvlib` is absent.

**MLOps & Observability**
**Dockerfile** for reproducible runs.
**docker-compose.yml** to spin up a local **MLflow Tracking** server.
**GitHub Actions** CI: lint (flake8) + tests (pytest).
Example training wrapper: `scripts/train_mlflow.py` (logs params/metrics/artifacts to MLflow).

> Note: If your existing training code lives in notebooks, keep it; `scripts/train_mlflow.py` is a thin wrapper you can progressively bind to your training functions.

## Quickstart (enhanced)
```bash
# Install base + MLOps + SOTA extras
pip install -e .[mlops,sota]

# Build features (requires pvlib)
python scripts/build_features.py

# Run tests
pytest -q

# Train (logs to MLflow if installed)
python -m pvlead.train
```

## Notes
If `neuralforecast`/`torch` are not available, the SOTA module is optional and baseline models still run.
Place your PV data at `data/pv_power.parquet` with columns: `timestamp` (UTC), `power_kw`.


## Author's Note (Ralhas)

This project reflects how I actually build a trustworthy short-horizon PV forecaster with P10/P50/P90 that I’m willing to support. 

The emphasis is on a simple-but-correct data flow, repeatability, and observability—things that keep systems alive in production.


**EDA Notebook:** `notebooks/01_eda_ralhas.ipynb`


### Train & Evaluate (with model choice)
```bash
# Baseline quantile model
python -m pvlead.train --model baseline

# SOTA (requires neuralforecast+torch; otherwise baseline fallback)
python -m pvlead.train --model nhits
python -m pvlead.train --model nbeats
python -m pvlead.train --model patchtst
```
Artifacts:
- Metrics logged to **MLflow** (if installed)
- Fan chart PNG → `artifacts/plots/fan_chart_holdout.png`

## Weather & Features
```bash
# Fetch placeholders (or implement real fetch)
python scripts/fetch_era5.py
python scripts/fetch_nsrdb.py

# Build features (joins PV + pvlib + ERA5/NSRDB if present)
python scripts/build_features.py
```

## Dashboard (Streamlit)
```bash
pip install -e .[viz]
streamlit run dashboard/app.py
```

## API (FastAPI)
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```
