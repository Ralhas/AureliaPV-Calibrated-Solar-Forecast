# AureliaPV_Calibrated Solar Forecasts
Solar energy is clean, scalable, and central to modern power systems; however, its production is inherently uncertain. A solar power plant must know how much electricity it will generate in the coming hours or days, as this energy needs to be planned, traded, or balanced on the grid. Most forecasting systems address this problem by producing a single number; however, in reality, the sky rarely behaves so predictably. Sudden clouds, temperature fluctuations, or atmospheric conditions can quickly turn an apparently “accurate” forecast into a misleading one.

This project moves short-term solar power forecasting away from single-number predictions, offering a calibrated and reliable system that reflects real-world conditions. It provides a range of possible outputs, presenting the most likely, optimistic, and pessimistic scenarios together. This allows uncertainty to be measured and managed. The system delivers results in a clear, understandable, and user-friendly manner, hiding technical details and making decision-making easier.

# State-of-the-art short-term solar PV forecasting with probabilistic outputs, calibration, and reproducible workflow.

I built this repository to showcase **short-term solar PV forecasting** with **probabilistic outputs** (P10 / P50 / P90), **calibration**, and a **clean, reproducible** workflow. It’s designed to be practical: you can train quickly on a laptop, add weather features (cloud cover, temp, radiation), and **backtest** like you would in production.

> Why this exists: I care about realistic forecasts, not just high R² on a single split. So I added rolling-origin backtests, interval coverage checks, and lightweight MLOps bits (pre-commit, CI smoke tests, MLflow logging).

## What’s unique here

- **Models that matter**: strong baselines (LightGBM) + modern deep TS: **NHITS**, **N-BEATS**, **PatchTST** (via `neuralforecast`).
- **Uncertainty that is honest**: Conformal Quantile Regression (CQR/CQR++) + simple symmetric scaling for quicker calibration.
- **Weather & solar geometry features**: `pvlib`-based solar position, clearsky radiation; optional external weather (plug-in ready).
- **Reproducible**: deterministic seeds, `environment.yml`, minimal configs, CI smoke test.
- **Human-first README & comments**: I explain design choices and trade-offs; no AI-sounding boilerplate.

## Quickstart

### 0) Create environment

```bash
# CPU-only (macOS/Linux)
conda env create -f environment.yml
conda activate solar-pv-sota
python -m ipykernel install --user --name=solar-pv-sota

# If you have NVIDIA GPU, keep the CUDA lines in environment.yml; otherwise comment them out.
```
### 1) Prepare your data
Place raw files under `data/raw/`. Typical schema:

- `power.csv` — timestamp, site_id, target_power
- `weather.csv` — timestamp, site_id, cloud_cover, temp, ghi, dni, dhi (optional)
- `sites.csv` — site_id, latitude, longitude, tz (optional)

### 2) Feature engineering + splits

```bash
python scripts/prepare_weather.py --lat 37.0 --lon 27.0 --tz "Europe/Istanbul"
```
### 3) Train & backtest

```bash
python scripts/train.py   model=nhits horizon=24 freq=H target_col=target_power site_id=plant_1

python scripts/backtest.py   model=nhits horizon=24 freq=H target_col=target_power site_id=plant_1
```

### 4) Evaluate calibration

```bash
python scripts/backtest.py model=nhits evaluate.calibration=true
```

Artifacts and charts land in `reports/` and `models/` (gitignored).

## Repo structure (short)

```
src/energy_forecasting/        # library code
  calibration/                 # conformal, symmetric scaling, reliability
  models/                      # wrappers for NHITS, NBEATS, PatchTST, LightGBM
  utils/                       # logging, metrics, time utils
scripts/                       # CLI entrypoints (train, backtest, predict, weather prep)
configs/                       # simple YAMLs for runs
notebooks/                     # exploratory work
data/                          # raw/processed (gitignored)
ci/                            # GitHub Actions
tests/                         # smoke tests
```
## Notes on style

- I avoid overfitting demos. If a metric looks too good, I verify with a **rolling-origin** backtest.
- I keep **interval coverage** close to nominal (e.g., ~80% for P10–P90). If it drifts, I recalibrate.
- The code tries to be explicit: “why” in comments, not “what”.

## Roadmap (short)

- Add multi-quantile training to deep models (where supported) and unify CQR++ across all.
- Bundle simple hyperparameter search via Optuna.
- Optional DVC for data versioning (out of scope of this minimal repo).

---
## Note
This repository provides a reproducible workflow for short-term solar PV forecasting with probabilistic prediction intervals (P10 / P50 / P90), calibration, and production-style evaluation.
It includes rolling-origin backtesting, interval coverage assessment, and lightweight MLOps components such as pre-commit hooks, CI, and MLflow support.
### Rolling-backtest Optuna (CRPS)
**Model tuning (rolling CRPS):**
```bash
python scripts/optuna_backtest_tune.py --target model --model lgbm --trials 30 \
  --y_csv data/y.csv --X_csv data/features.csv \
  --ds_col ds --y_col target_power \
  --horizon 24 --splits 3 --coverage 0.8
```

**Multi-member ensemble tuning (rolling CRPS):**
```bash
python scripts/optuna_backtest_tune.py --target ensemble \
  --members "lgbm,nhits,patchtst" --trials 40 \
  --y_csv data/y.csv --X_csv data/features.csv \
  --horizon 24 --splits 3 --coverage 0.8
# output: best normalized weights + best rolling CRPS

```
## Max upgrades (Sep 2025)
- **Determinism:** global seed control (`--seed`, `utils.prob.set_global_seeds`) to ensure fully reproducible runs.
- **Quantile ordering:** post-processing step to enforce **monotonic quantiles**, removing out-of-order prediction intervals.
- **New metric:** **Winkler interval score** for interval quality evaluation.
- **HTML reporting:** `artifacts/report.html` with embedded metrics and diagnostic plots.
- **Tuning objective:** updated Optuna backtest tuner using rolling-CRPS with an explicit **coverage penalty** (λ = 0.5).
- **Data contract testing:** schema and feature consistency checks via `tests/test_features.py`.

### Dev hygiene
```bash
pre-commit install
pre-commit run --all-files
```
### Demo service
```bash
uvicorn serve.app:app --host 0.0.0.0 --port 8000
# POST /predict with history (ds,y) and optional X
```
After running a backtest, artifacts/backtest_report.html is generated;
train.py includes a reference to this report.

