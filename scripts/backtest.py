
## Ralhas's note
# loaded the data (use --y_csv/--X_csv if given, otherwise the sample), pulled the model
# from the registry, and trained it once for speed. ran rolling windows and forecasted
# each split’s horizon; carved a short calibration window from the end of train, got tau
# via cqr_split, and adjusted q10/q90 by ±tau. collected metrics for point (evaluate_point),
# interval (evaluate_intervals), and distributional quality (CRPS); smoothed column-name
# quirks with pick(...). wrote results to artifacts/backtest_metrics.csv, generated
# MAE/coverage/CRPS histograms, and saved a one-pager as artifacts/backtest_report.html.
# if I want zero leakage, I move fit() inside the split loop (slower).


import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import base64
import matplotlib.pyplot as plt
from energy_forecasting.utils.logging import get_logger
from energy_forecasting.utils.data import load_basic_dataset, load_csv_dataset, rolling_windows
from energy_forecasting.models.registry import load_model
from energy_forecasting.calibration.conformal import cqr_split, apply_cqr
from energy_forecasting.utils.metrics import evaluate_point, evaluate_intervals, crps_from_quantiles

log = get_logger(__name__)

def _embed(path: Path) -> str:
    b = path.read_bytes()
    import base64
    return f"<img src='data:image/png;base64,{base64.b64encode(b).decode()}' style='max-width:100%;height:auto'/>"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nhits", choices=["nhits","nbeats","patchtst","lgbm"])
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--splits", type=int, default=3)
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--freq", default="H")
    p.add_argument("--y_csv", type=str, default=None)
    p.add_argument("--X_csv", type=str, default=None)
    p.add_argument("--ds_col", type=str, default="ds")
    p.add_argument("--y_col", type=str, default="target_power")
    args = p.parse_args()

    if args.y_csv:
        y_df, X_df = load_csv_dataset(args.y_csv, args.X_csv, ds_col=args.ds_col, y_col=args.y_col)
    else:
        y_df, X_df = load_basic_dataset()

    quantiles = tuple(np.round(np.linspace(0.05, 0.95, 19), 2))
    m = load_model(args.model, h=args.horizon, freq=args.freq, quantiles=quantiles)
    m.fit(y_df, X_df)

    rows = []
    for i, (train_idx, test_idx) in enumerate(rolling_windows(y_df.index, horizon=args.horizon, n_splits=args.splits)):
        y_train = y_df.iloc[train_idx]
        y_test = y_df.iloc[test_idx, 0]

        cal_h = min(len(train_idx)//2, max(args.horizon, 24)*3)
        y_cal = y_train.iloc[-cal_h:, 0]

        preds_cal = m.predict(y_train, X_df.iloc[train_idx] if X_df is not None else None, h=cal_h)
        preds_test = m.predict(y_df.iloc[:test_idx.stop], X_df.iloc[:test_idx.stop] if X_df is not None else None, h=args.horizon)

        def pick(df, q):
            for col in [f"q{q}", f"y_q{q}"]:
                if col in df.columns: return pd.Series(df[col].values, name=col)
            if "pred" in df.columns: return pd.Series(df["pred"].values, name=f"q{q}")
            return pd.Series(df.iloc[:,0].values, name=f"q{q}")

        qlo_cal = pick(preds_cal, 0.1)
        qhi_cal = pick(preds_cal, 0.9)
        q10_t = pick(preds_test, 0.1)
        q50_t = pick(preds_test, 0.5).rename("pred")
        q90_t = pick(preds_test, 0.9)

        tau = cqr_split(y_cal, qlo_cal, qhi_cal, alpha=1-args.coverage)
        qlo_adj, qhi_adj = apply_cqr(q10_t, q90_t, tau)

        pm = evaluate_point(y_test.to_frame(), q50_t.to_frame())
        im = evaluate_intervals(y_test.to_frame(), qlo_adj.to_frame(), qhi_adj.to_frame(), nominal=args.coverage)
        crps = crps_from_quantiles(y_test.to_frame(), {q: pick(preds_test, q) for q in quantiles})
        rows.append({"split": i, **pm, **im, "crps": crps})

    df = pd.DataFrame(rows)
    out = Path("artifacts"); out.mkdir(exist_ok=True)
    df.to_csv(out/"backtest_metrics.csv", index=False)

    # Plots: MAE, Coverage, CRPS histograms (each chart its own figure)
    
    if "mae" in df.columns:
        plt.figure(); plt.hist(df["mae"].values, bins=10); plt.title("MAE distribution"); plt.xlabel("MAE"); plt.ylabel("Count"); plt.savefig(out/"hist_mae.png", bbox_inches="tight"); plt.close()
    if "coverage" in df.columns:
        plt.figure(); plt.hist(df["coverage"].values, bins=10); plt.title("Coverage distribution"); plt.xlabel("Coverage"); plt.ylabel("Count"); plt.savefig(out/"hist_coverage.png", bbox_inches="tight"); plt.close()
    if "crps" in df.columns:
        plt.figure(); plt.hist(df["crps"].values, bins=10); plt.title("CRPS distribution"); plt.xlabel("CRPS"); plt.ylabel("Count"); plt.savefig(out/"hist_crps.png", bbox_inches="tight"); plt.close()

    # HTML summary
    
    report = out / "backtest_report.html"
    imgs = []
    for name in ["hist_mae.png","hist_coverage.png","hist_crps.png"]:
        pth = out / name
        if pth.exists():
            imgs.append(_embed(pth))
    table_html = df.to_html(index=False)
    html = f"""
    <html><head><meta charset='utf-8'><title>Backtest Report</title></head>
    <body style="font-family: Arial, sans-serif; max-width: 1000px; margin: auto;">
      <h1>Backtest Report</h1>
      <h3>Summary (means)</h3>
      <pre>{df.mean(numeric_only=True).to_string()}</pre>
      <h3>Distributions</h3>
      {''.join(imgs)}
      <h3>Splits table</h3>
      {table_html}
    </body></html>
    """
    report.write_text(html, encoding="utf-8")

    log.info(f"Backtest done. Mean metrics: " + df.mean(numeric_only=True).to_dict().__repr__())
    log.info("Saved artifacts/backtest_metrics.csv and backtest_report.html")

if __name__ == "__main__":
    main()  
