##Ralhas
# I’m using Optuna here to quickly probe a single fit→forecast run.
# Two options:
#   --target model     → try a few knobs on one model
#   --target ensemble  → set the weight between member_a and member_b
# Scoring: CRPS on the last <horizon> steps (quantiles 0.05..0.95).
# I’m skipping rolling splits on purpose —I want a quick pulse check, not a full audit.
# pick(...) hides column-name quirks (q0.5/pred/model-name).
# This is a helper script, not production. Needs optuna; neural variants also need neuralforecast+torch.
# If the machine is modest, keep the trial count small.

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
    p.add_argument("--target", choices=["model","ensemble"], default="model")
    p.add_argument("--model", default="lgbm", choices=["lgbm","nhits","nbeats","patchtst"])
    p.add_argument("--member_a", default="lgbm")
    p.add_argument("--member_b", default="nhits")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--freq", default="H")
    p.add_argument("--trials", type=int, default=20)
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
                params["num_leaves"] = trial.suggest_int("num_leaves", 15, 255, step=20)
                params["learning_rate"] = trial.suggest_float("learning_rate", 1e-3, 0.2, log=True)
                params["n_estimators"] = trial.suggest_int("n_estimators", 100, 1200, step=100)
                params["max_depth"] = trial.suggest_int("max_depth", -1, 16)
            elif args.model in ("nhits","nbeats","patchtst"):
                params["input_size"] = trial.suggest_int("input_size", args.horizon*2, args.horizon*8, step=args.horizon)
            m = load_model(args.model, h=args.horizon, freq=args.freq, quantiles=quantiles, **params)
            m.fit(y_df, X_df)
            preds = m.predict(y_df, X_df, h=args.horizon)
            qdict = {q: pick(preds, q) for q in quantiles}
            y_true = y_df.iloc[-args.horizon:, 0].to_frame()
            crps = crps_from_quantiles(y_true, qdict)
            return crps

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=args.trials)
        print("Best params:", study.best_params)
        print("Best CRPS:", study.best_value)

    else:
        def objective(trial):
            w = trial.suggest_float("weight_b", 0.0, 1.0)
            mA = load_model(args.member_a, h=args.horizon, freq=args.freq, quantiles=quantiles).fit(y_df, X_df)
            mB = load_model(args.member_b, h=args.horizon, freq=args.freq, quantiles=quantiles).fit(y_df, X_df)
            pA = mA.predict(y_df, X_df, h=args.horizon)
            pB = mB.predict(y_df, X_df, h=args.horizon)
            qdict = {}
            for q in quantiles:
                qA = pick(pA, q); qB = pick(pB, q)
                qdict[q] = (1-w)*qA + w*qB
            y_true = y_df.iloc[-args.horizon:, 0].to_frame()
            crps = crps_from_quantiles(y_true, qdict)
            return crps

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=args.trials)
        print("Best weight for", args.member_b, "=", study.best_params.get("weight_b"))
        print("Best CRPS:", study.best_value)

if __name__ == "__main__":
    main()
