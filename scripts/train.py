
# NOTE — Reyhan
# End-to-end health check: I load the data, pick a model (or a small ensemble) from
# the registry, fix a seed, and forecast the next <horizon>. Just before the holdout,
# I take a short calibration window and apply split-conformal, nudging q10/q90 by ±tau
# toward the target coverage; I keep quantiles monotonic and indices aligned.
# Evaluation: MAE/RMSE (center), Coverage+Winkler (band), CRPS (distribution).
# Plots: coverage vs nominal, PIT histogram, fan chart. Artifacts are written under
# artifacts/ (CSV, PNGs, report.html); if MLflow is present, I log params/metrics/artifacts.
# Not a leaderboard—just a fast, reliable pre-production heartbeat.

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import base64, io
import matplotlib.pyplot as plt

from energy_forecasting.utils.logging import get_logger
from energy_forecasting.models.registry import load_model, load_ensemble
from energy_forecasting.utils.data import load_basic_dataset, load_csv_dataset, align_quantiles
from energy_forecasting.utils.metrics import evaluate_point, evaluate_intervals, crps_from_quantiles, pit_from_quantiles
from energy_forecasting.utils.prob import enforce_monotonic_quantiles, winkler_interval_score, set_global_seeds
from energy_forecasting.calibration.conformal import cqr_split, apply_cqr

log = get_logger(__name__)

def maybe_mlflow():
    try:
        import mlflow
        return mlflow
    except Exception:
        return None

def _embed_image(path: Path) -> str:
    b = path.read_bytes()
    b64 = base64.b64encode(b).decode("ascii")
    return f"<img src='data:image/png;base64,{b64}' alt='{path.name}' style='max-width:100%;height:auto'/>"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nhits", choices=["nhits","nbeats","patchtst","lgbm","ensemble"])
    p.add_argument("--ensemble", default=None, help="comma list, e.g., 'lgbm,nhits'")
    p.add_argument("--weights", default=None, help="comma weights, e.g., '0.3,0.7'")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--freq", default="H")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--y_csv", type=str, default=None, help="Path to target CSV")
    p.add_argument("--X_csv", type=str, default=None, help="Path to exogenous CSV")
    p.add_argument("--ds_col", type=str, default="ds")
    p.add_argument("--y_col", type=str, default="target_power")
    args = p.parse_args()

    set_global_seeds(args.seed)

    # data
    if args.y_csv:
        y_df, X_df = load_csv_dataset(args.y_csv, args.X_csv, ds_col=args.ds_col, y_col=args.y_col)
    else:
        y_df, X_df = load_basic_dataset()

    # model
    quantiles = tuple(np.round(np.linspace(0.05, 0.95, 19), 2))
    if args.model == "ensemble":
        m = load_ensemble(args.ensemble or "lgbm,nhits", weights=args.weights, h=args.horizon, freq=args.freq, quantiles=quantiles)
    else:
        m = load_model(args.model, h=args.horizon, freq=args.freq, quantiles=quantiles)

    log.info(f"Fitting model={args.model} horizon={args.horizon}")
    m.fit(y_df, X_df)

    cal_h = max(args.horizon, 24) * 3
    y_cal = y_df.iloc[-(cal_h+args.horizon):-args.horizon, 0]
    y_test = y_df.iloc[-args.horizon:, 0]

    preds_cal = m.predict(y_df.iloc[:-(args.horizon), :], X_df.iloc[:-(args.horizon), :], h=cal_h)
    preds_test = m.predict(y_df, X_df, h=args.horizon)

    def pick(df, q):
        for col in [f"q{q}", f"y_q{q}"]:
            if col in df.columns: return pd.Series(df[col].values, name=col)
        if "pred" in df.columns: return pd.Series(df["pred"].values, name=f"q{q}")
        return pd.Series(df.iloc[:,0].values, name=f"q{q}")

    # collect quantiles and enforce monotonicity
    qdict_cal = {q: pick(preds_cal, q) for q in quantiles}
    qdict_test = {q: pick(preds_test, q) for q in quantiles}
    qdict_cal = enforce_monotonic_quantiles(qdict_cal)
    qdict_test = enforce_monotonic_quantiles(qdict_test)

    qlo_cal, qhi_cal = qdict_cal[0.1], qdict_cal[0.9]
    q10_t, q50_t, q90_t = qdict_test[0.1], qdict_test[0.5], qdict_test[0.9]
    qlo_cal, qhi_cal = align_quantiles(qlo_cal, qhi_cal)
    q10_t, q50_t, q90_t = align_quantiles(q10_t, q50_t, q90_t)

    # Split-Conformal
    alpha = 1 - args.coverage
    tau = cqr_split(y_cal, qlo_cal, qhi_cal, alpha=alpha)
    qlo_adj, qhi_adj = apply_cqr(q10_t, q90_t, tau)

    # Metrics
    from energy_forecasting.utils.metrics import evaluate_point, evaluate_intervals, crps_from_quantiles
    point_metrics = evaluate_point(y_test.to_frame(), q50_t.to_frame())
    int_metrics = evaluate_intervals(y_test.to_frame(), qlo_adj.to_frame(), qhi_adj.to_frame(), nominal=args.coverage)
    crps = crps_from_quantiles(y_test.to_frame(), qdict_test)
    wink = winkler_interval_score(y_test, qlo_adj, qhi_adj, alpha=alpha)

    mlflow = maybe_mlflow()
    out = Path("artifacts"); out.mkdir(exist_ok=True)

    # Save CSV
    pd.DataFrame({"y": y_test.values, "qlo": qlo_adj.values, "q50": q50_t.values, "qhi": qhi_adj.values}).to_csv(out/"test_forecast.csv", index=False)

    # Plots
    plt.figure(); plt.scatter([args.coverage], [int_metrics["coverage"]]); plt.xlabel("Nominal"); plt.ylabel("Empirical Coverage"); plt.title("Coverage vs Nominal"); plt.savefig(out/"coverage_vs_nominal.png", bbox_inches="tight"); plt.close()
    pits = pit_from_quantiles(y_test, {q: qdict_test[q] for q in (0.1,0.5,0.9)})
    plt.figure(); plt.hist(pits, bins=10); plt.xlabel("PIT"); plt.ylabel("Count"); plt.title("PIT Histogram"); plt.savefig(out/"pit_hist.png", bbox_inches="tight"); plt.close()
    plt.figure(); x = range(len(y_test)); plt.plot(x, y_test.values, label="y"); plt.plot(x, q50_t.values, label="q50"); plt.fill_between(x, qlo_adj.values, qhi_adj.values, alpha=0.3, label="interval"); plt.title("Forecast with {:.0f}% Interval".format(args.coverage*100)); plt.xlabel("H"); plt.ylabel("Power"); plt.legend(); plt.savefig(out/"forecast_plot.png", bbox_inches="tight"); plt.close()

    # Simple HTML report
    report = Path(out/"report.html")
    html = f"""
    <html><head><meta charset='utf-8'><title>PV Forecast Report</title></head>
    <body style="font-family: Arial, sans-serif; max-width: 900px; margin: auto;">
      <h1>PV Forecast Report</h1>
      <h3>Setup</h3>
      <pre>model={args.model} horizon={args.horizon} coverage={args.coverage} seed={args.seed}</pre>
      <h3>Metrics</h3>
      <ul>
        <li>MAE: {point_metrics.get('mae'):.5f}</li>
        <li>RMSE: {point_metrics.get('rmse'):.5f}</li>
        <li>Coverage (empirical): {int_metrics.get('coverage'):.5f}</li>
        <li>Winkler score: {wink:.5f}</li>
        <li>CRPS (approx): {crps:.5f}</li>
      </ul>
      <h3>Coverage vs Nominal</h3>
      {_embed_image(out/'coverage_vs_nominal.png')}
      <h3>PIT Histogram</h3>
      {_embed_image(out/'pit_hist.png')}
      <h3>Forecast</h3>
      {_embed_image(out/'forecast_plot.png')}
      <p>Artifacts: <code>artifacts/test_forecast.csv</code></p>\n      <h3>Backtest summary (if available)</h3>\n      <div>See <code>artifacts/backtest_report.html</code>. If present, open it for split-level details.</div>
    </body></html>
    """
    report.write_text(html, encoding="utf-8")

    if mlflow:
        mlflow.set_experiment("pv-forecast")
        with mlflow.start_run(run_name=f"{args.model}-h{args.horizon}"):
            mlflow.log_params({"model": args.model, "horizon": args.horizon, "coverage": args.coverage, "seed": args.seed})
            for k, v in {**point_metrics, **int_metrics, "crps": crps, "winkler": wink}.items():
                mlflow.log_metric(k, v)
            for f in ["test_forecast.csv","coverage_vs_nominal.png","pit_hist.png","forecast_plot.png","report.html"]:
                mlflow.log_artifact(str(out/f))
    else:
        log.info({"point": point_metrics, "interval": int_metrics, "crps": crps, "winkler": wink})
        log.info("Saved artifacts: CSV + plots + report.html.")

if __name__ == "__main__":
    main()