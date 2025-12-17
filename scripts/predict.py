
# I use this as a tiny sanity runner: load the basic dataset, pull a model from
# the registry, fit on the full history, forecast <horizon> ahead, and write
# the result to reports/preds.csv. That’s it.
# I typically run with:
#   --model nhits --horizon 24 --freq H --target_col target_power
# No backtest, no metrics here—I’m just checking the end-to-end wiring and that
# I get a sensible CSV out. load_basic_dataset gives me (y_df, exog_df) already
# aligned; I pass both into fit/predict.
# Output is an indexless CSV. Depending on the model, columns can be a single
# point forecast (pred/q0.5) or multiple quantiles. If something’s off, I’d rather
# it fail loud here than hide deeper in the pipeline.



import argparse
from pathlib import Path
from energy_forecasting.utils.logging import get_logger
from energy_forecasting.models.registry import load_model
from energy_forecasting.utils.data import load_basic_dataset

log = get_logger(__name__)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="nhits")
    p.add_argument("--horizon", type=int, default=24)
    p.add_argument("--freq", default="H")
    p.add_argument("--target_col", default="target_power")
    args = p.parse_args()

    y_df, exog_df = load_basic_dataset(target_col=args.target_col)
    model = load_model(args.model, h=args.horizon, freq=args.freq)
    model.fit(y_df, X_df=exog_df)
    preds = model.predict(y_df, X_df=exog_df, h=args.horizon)
    Path("reports").mkdir(parents=True, exist_ok=True)
    (Path("reports")/"preds.csv").write_text(preds.to_csv(index=False))
    log.info("Saved reports/preds.csv")

if __name__ == "__main__":
    main()