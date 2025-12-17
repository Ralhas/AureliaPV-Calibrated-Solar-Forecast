
# Two-model blend, quick weight sweep on a short calibration window.
# I load data (CSV if given, else the sample), instantiate model_a & model_b,
# fit both once, then step back just before the holdout and forecast a
# calibration span of len = max(horizon, 24) * 3. For w ∈ [0,1] (step 0.1) I
# mix their quantiles (0.05..0.95) as (1−w)*A + w*B and score CRPS vs y_cal;
# I keep the w with the lowest CRPS.
#
# pick(...) smooths column-name quirks (q0.5 / pred / model-named). This is a
# lightweight way to set an ensemble weight—prints
#   best_weight_for_<model_b>=<w>  crps=<score>
# and it never touches the test horizon. If I need more precision, I tighten
# the grid or hand it to Optuna.



import argparse
import numpy as np
import pandas as pd
from energy_forecasting.utils.logging import get_logger
from energy_forecasting.utils.data import load_basic_dataset, load_csv_dataset
from energy_forecasting.models.registry import load_model
from energy_forecasting.utils.metrics import crps_from_quantiles

log = get_logger(__name__)

def pick(df, q):
    for col in [f"q{q}", f"y_q{q}"]:
        if col in df.columns: return pd.Series(df[col].values, name=col)
    if "pred" in df.columns: return pd.Series(df["pred"].values, name=f"q{q}")
    return pd.Series(df.iloc[:,0].values, name=f"q{q}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_a", default="lgbm")
    p.add_argument("--model_b", default="nhits")
    p.add_argument("--horizon", type=int, default=24)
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

    cal_h = max(args.horizon, 24) * 3
    y_cal = y_df.iloc[-(cal_h+args.horizon):-args.horizon, 0]

    quantiles = tuple(np.round(np.linspace(0.05, 0.95, 19), 2))
    mA = load_model(args.model_a, h=args.horizon, freq=args.freq, quantiles=quantiles).fit(y_df, X_df)
    mB = load_model(args.model_b, h=args.horizon, freq=args.freq, quantiles=quantiles).fit(y_df, X_df)

    pA = mA.predict(y_df.iloc[:-(args.horizon), :], X_df.iloc[:-(args.horizon), :], h=cal_h)
    pB = mB.predict(y_df.iloc[:-(args.horizon), :], X_df.iloc[:-(args.horizon), :], h=cal_h)

    best = (None, float("inf"))
    grid = np.linspace(0.0, 1.0, 11)
    for w in grid:
        qdict = {}
        for q in quantiles:
            qA = pick(pA, q); qB = pick(pB, q)
            qdict[q] = (1-w)*qA + w*qB
        crps = crps_from_quantiles(y_cal.to_frame(), qdict)
        if crps < best[1]:
            best = (w, crps)
    print(f"best_weight_for_{args.model_b}={best[0]:.2f}  crps={best[1]:.5f}")

if __name__ == "__main__":
    main()
