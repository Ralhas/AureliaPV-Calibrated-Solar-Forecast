
# I use this to tune on rolling backtests with Optuna. 
## Two modes:
# target model   nudge one model’s params
# target ensemble  → nudge member weights
# Objective is simple on purpose: mean CRPS + 0.5 * |coverage - target|.

# Flow (what I actually do):
# - load data (sample or CSV), set quantiles 0.05..0.95
# for each rolling split: fit on train, forecast cal/test
# get tau from cqr_split on cal window, adjust q10/q90 by ±tau
# score the test split (CRPS + coverage penalty), then average

# Little utilities:
# pick(...) smooths column-name quirks (q0.5 / pred / model-named columns)
# ensemble weights are normalized; if sum==0, I fall back to equal weights

# This is a tuning run, not production. optuna is required; neural models need
# neuralforecast+torch. Watch runtime (splits × trials); I’ll add a pruner/timeout
# if it starts getting slow.

import argparse
import numpy as np
import pandas as pd

from energy_forecasting.utils.logging import get_logger
from energy_forecasting.utils.data import load_basic_dataset, load_csv_dataset, rolling_windows
from energy_forecasting.models.registry import load_model
from energy_forecasting.utils.metrics import crps_from_quantiles
from energy_forecasting.calibration.conformal import cqr_split, apply_cqr

log = get_logger(__name__)

def pick(df, q):
    for col in [f"q{q}", f"y_q{q}"]:
        if col in df.columns: return pd.Series(df[col].values, name=col)
    if "pred" in df.columns: return pd.Series(df["pred"].values, name=f"q{q}")
    return pd.Series(df.iloc[:,0].values, name=f"q{q}")

from energy_forecasting.utils.metrics import evaluate_intervals

def evaluate_model_on_splits(model_name, params, y_df, X_df, horizon, freq, splits, coverage, quantiles):
    scores = []
    for i, (train_idx, test_idx) in enumerate(rolling_windows(y_df.index, horizon=horizon, n_splits=splits)):
        y_tr = y_df.iloc[train_idx]
        X_tr = X_df.iloc[train_idx] if X_df is not None else None
        y_test = y_df.iloc[test_idx, 0]

        cal_h = min(len(train_idx)//2, max(horizon, 24)*3)
        y_cal = y_tr.iloc[-cal_h:, 0]

        m = load_model(model_name, h=horizon, freq=freq, quantiles=quantiles, **params)
        m.fit(y_tr, X_tr)

        preds_cal = m.predict(y_tr, X_tr, h=cal_h)
        preds_test = m.predict(y_df.iloc[:test_idx.stop], X_df.iloc[:test_idx.stop] if X_df is not None else None, h=horizon)

        qlo_cal = pick(preds_cal, 0.1); qhi_cal = pick(preds_cal, 0.9)
        tau = cqr_split(y_cal, qlo_cal, qhi_cal, alpha=1-coverage)

        qdict = {}
        for q in quantiles:
            s = pick(preds_test, q)
            if q == 0.1:
                qdict[q] = (s - tau)
            elif q == 0.9:
                qdict[q] = (s + tau)
            else:
                qdict[q] = s

        crps = crps_from_quantiles(y_test.to_frame(), qdict)
        cov = evaluate_intervals(y_test.to_frame(), qdict[0.1].to_frame(), qdict[0.9].to_frame(), nominal=coverage).get('coverage', float('nan'))
        penalty = abs(cov - coverage)
        scores.append(crps + penalty * 0.5)
    return float(np.mean(scores)) if scores else float("nan")

from energy_forecasting.utils.metrics import evaluate_intervals

def evaluate_ensemble_on_splits(member_names, weights, y_df, X_df, horizon, freq, splits, coverage, quantiles):
    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum() if weights.sum() > 0 else np.ones(len(weights))/len(weights)
    scores = []
    for i, (train_idx, test_idx) in enumerate(rolling_windows(y_df.index, horizon=horizon, n_splits=splits)):
        y_tr = y_df.iloc[train_idx]
        X_tr = X_df.iloc[train_idx] if X_df is not None else None
        y_test = y_df.iloc[test_idx, 0]

        cal_h = min(len(train_idx)//2, max(horizon, 24)*3)
        y_cal = y_tr.iloc[-cal_h:, 0]

        members = [load_model(n, h=horizon, freq=freq, quantiles=quantiles) for n in member_names]
        for m in members: m.fit(y_tr, X_tr)

        preds_cal = [m.predict(y_tr, X_tr, h=cal_h) for m in members]
        preds_test = [m.predict(y_df.iloc[:test_idx.stop], X_df.iloc[:test_idx.stop] if X_df is not None else None, h=horizon) for m in members]

        qlo_cals = [pick(p, 0.1) for p in preds_cal]
        qhi_cals = [pick(p, 0.9) for p in preds_cal]
        qlo_cal = sum(w*q for w,q in zip(weights, qlo_cals))
        qhi_cal = sum(w*q for w,q in zip(weights, qhi_cals))
        tau = cqr_split(y_cal, qlo_cal, qhi_cal, alpha=1-coverage)

        qdict = {}
        for q in quantiles:
            combined = None
            for w, p in zip(weights, preds_test):
                s = pick(p, q)
                combined = (w*s) if combined is None else (combined + w*s)
            if q == 0.1:
                qdict[q] = (combined - tau)
            elif q == 0.9:
                qdict[q] = (combined + tau)
            else:
                qdict[q] = combined

        crps = crps_from_quantiles(y_test.to_frame(), qdict)
        cov = evaluate_intervals(y_test.to_frame(), qdict[0.1].to_frame(), qdict[0.9].to_frame(), nominal=coverage).get('coverage', float('nan'))
        penalty = abs(cov - coverage)
        scores.append(crps + penalty * 0.5)
    return float(np.mean(scores)) if scores else float("nan")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", choices=["model","ensemble"], default="ensemble")
    p.add_argument("--model", default="lgbm", choices=["lgbm","nhits","nbeats","patchtst"])
    p.add_argument("--members", default="lgbm,nhits,patchtst")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--splits", type=int, default=3)
    p.add_argument("--coverage", type=float, default=0.8)
    p.add_argument("--freq", default="H")
    p.add_argument("--trials", type=int, default=25)
    p.add_argument("--y_csv", type=str, default=None)
    p.add_argument("--X_csv", type=str, default=None)
    p.add_argument("--ds_col", type=str, default="ds")
    p.add_argument("--y_col", type=str, default="target_power")
    args = p.parse_args()

    try:
        import optuna
    except Exception as e:
        raise SystemExit("optuna is required. Please install via environment.yml (pip section).") from e

    if args.y_csv:
        y_df, X_df = load_csv_dataset(args.y_csv, args.X_csv, ds_col=args.ds_col, y_col=args.y_col)
    else:
        y_df, X_df = load_basic_dataset()

    quantiles = tuple(np.round(np.linspace(0.05, 0.95, 19), 2))

    if args.target == "model":
        def objective(trial):
            params = {}
            if args.model == "lgbm":
                params["num_leaves"] = trial.suggest_int("num_leaves", 31, 255, step=32)
                params["learning_rate"] = trial.suggest_float("learning_rate", 1e-3, 0.2, log=True)
                params["n_estimators"] = trial.suggest_int("n_estimators", 200, 1500, step=100)
                params["max_depth"] = trial.suggest_int("max_depth", -1, 16)
            elif args.model in ("nhits","nbeats","patchtst"):
                params["input_size"] = trial.suggest_int("input_size", args.horizon*2, args.horizon*8, step=args.horizon)
            score = evaluate_model_on_splits(args.model, params, y_df, X_df, args.horizon, args.freq, args.splits, args.coverage, quantiles)
            return score

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=args.trials)
        print("Best params:", study.best_params)
        print("Best rolling CRPS:", study.best_value)

    else:
        members = [s.strip() for s in args.members.split(",") if s.strip()]
        M = len(members)
        def objective(trial):
            ws = [trial.suggest_float(f"w_{i}", 0.0, 1.0) for i in range(M)]
            score = evaluate_ensemble_on_splits(members, ws, y_df, X_df, args.horizon, args.freq, args.splits, args.coverage, quantiles)
            return score

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=args.trials)
        best_ws = np.array([study.best_params[f"w_{i}"] for i in range(M)], dtype=float)
        best_ws = best_ws / best_ws.sum() if best_ws.sum() > 0 else np.ones(M)/M
        print("Members:", members)
        print("Best normalized weights:", best_ws.tolist())
        print("Best rolling CRPS:", study.best_value)

if __name__ == "__main__":
    main()









    
