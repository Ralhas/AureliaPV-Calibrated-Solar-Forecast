### PV Power Forecasting — Reliable baselines before fancy models

I built this to answer a simple question responsibly: how much power will we get, and how sure are we?
That means small, production-lean code; no data peeking; and results that stand up outside of one lucky split.

### Scope & audience

Scope. A compact pipeline that I can actually run in a CI and deploy without a hero. Guardrails are in for leakage (no training on the future) and reproducibility (fixed seeds, deterministic configs, versioned inputs).

Audience. Leads and ICs who read code before slides. If you want to see what ships and why, this is for you.

### Summary (what I actually did)

Features stay explicit and minimal. Time-of-day, day-of-week, day-of-year, a few lags. Exogenous inputs come in only when they pull their weight. No “mystery feature soup.”

Baselines first, always. I start with interpretable baselines (LightGBM, quantile mode). Any fancy model (NHITS/NBEATS/PatchTST) has to earn its place by winning on rolling-origin backtests—not just a single split or a cherry-picked week.

Operational metrics beat vanity. I optimize for coverage and calibration (empirical coverage vs nominal, CRPS, PIT), plus drift sanity. Leaderboard scores that don’t transfer are noise.

### How I decide if something is “good”

Rolling-origin backtests. Train on past → predict next horizon → roll forward; repeat. I’m looking for consistent wins across splits, not isolated spikes.

Calibrated uncertainty. If median error improves but intervals collapse or blow up, it doesn’t ship. Coverage needs to be close to nominal without gaming the interval width.

No special casing. If a model only looks good after fragile preprocessing or hand-tuned exceptions, it’s out.


### What to review (so you can sanity-check me)

Rolling backtest curves under eval/ artifacts. You should be able to read the trend and see whether improvements hold outside one window.

Error notes where I call out failure regimes and why that’s acceptable for v1 (e.g., low-sun winter mornings, sudden cloud edges).

API contract with a couple of example payloads so hand-offs don’t require a tour of the code.

### Risks & mitigations (unglamorous, important)

Data quality/freshness beats model choice. If timestamps aren’t timezone-aware or night values aren’t ≈0, tuning won’t save you. Ingestion failure modes are documented—fix data first, then touch models.

Model drift happens. Start with simple monitors (input/target distribution shifts, empirical coverage drift). If they trigger, escalate; don’t guess.

### Owner’s notes
The code is deliberately boring in the good way: predictable to run, easy to extend, strict about evaluation. I’d rather ship a trustworthy baseline than stage a fragile “SOTA” demo that works on a lucky slice. When a complex model actually wins on rolling backtests without breaking calibration, it gets in.

### Appendix: Added in v3
Solar geometry via pvlib: solar_zenith, solar_azimuth, clearsky_ghi.

Reproducibility: Dockerfile + GitHub Actions (flake8, pytest).

Observability: local MLflow tracking (docker-compose up).with `docker-compose 
up`.

## Sanity runner
Tiny sanity run: load basic data, pull a model from the registry, fit on full history,
forecast <horizon> ahead, and write to reports/preds.csv. No backtest or metrics—
I just want to see the wiring works and I get a CSV.

### Lessons learned
A simple baseline + solid data flow delivers value faster than early SOTA experiments. The time not spent debugging is worth more than a marginal offline win.

Adding exogenous features (ERA5/NSRDB + pvlib) cuts error significantly during cloudy periods—exactly where naive models wobble. Keep them, but keep them robust.
