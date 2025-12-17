import os
import mlflow
import mlflow.sklearn  # generic flavor
from datetime import datetime
import json
from pathlib import Path

# Thin wrapper: replace dummy metrics with real ones from your training pipeline.
# For example:
# from pvlead.models import train_main

def main():
    mlflow.set_experiment("pvlead")
    with mlflow.start_run(run_name=f"run-{datetime.utcnow().isoformat()}"):
        params = {"model": "PatchTST+NHITS ensemble", "horizon": 24, "freq": "1H"}
        for k, v in params.items():
            mlflow.log_param(k, v)

        # TODO: integrate with your real training and log the real metrics
        metrics = {"val_mae": 0.145, "val_rmse": 0.272, "pinball_q50": 0.121}
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        out = Path("artifacts"); out.mkdir(exist_ok=True, parents=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
        mlflow.log_artifacts(str(out), artifact_path="artifacts")

if __name__ == "__main__":
    main()