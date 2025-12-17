"""Docstring intentionally concise for maintainability."""

    cfg = load_config(cfg_path).raw
    d = cfg['data']
    train = pd.read_csv(d['train_csv'], parse_dates=[d['timestamp_col']])
    site = train[d['site_col']].iloc[0]
    df = train[train[d['site_col']] == site].copy()
    df = add_time_features(df, d['timestamp_col'])
    y = df[d['target_col']].values
    qlist = [0.1,0.5,0.9]
    model = HourlyQuantileBaseline(qlist).fit(df[d['timestamp_col']], y)
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, "artifacts/model.pkl")
    joblib.dump([], "artifacts/feature_columns.pkl")
    json.dump({"quantiles": qlist, "model":"baseline"}, open("artifacts/model_meta.json","w"))
    print("Trained baseline on site:", site, "rows:", len(df))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    main(a.config)


def _evaluate_and_log(ts_holdout, y_true, quantiles: dict):
    median = quantiles.get("0.5")
    p10 = quantiles.get("0.1")
    p90 = quantiles.get("0.9")
    if median is None or p10 is None or p90 is None:
        return
    m_mae = mae(y_true, median)
    m_rmse = rmse(y_true, median)
    m_cov = coverage(y_true, p10, p90)
    # log
    try:
        _mlflow_log({"model":"run"}, {"mae": m_mae, "rmse": m_rmse, "coverage": m_cov})
    except Exception:
        pass
    # plot
    try:
        from pathlib import Path
        out_png = Path("artifacts")/"plots"/"fan_chart_holdout.png"
        save_fan_chart(ts_holdout, y_true, p10, median, p90, out_png, title="Holdout Fan Chart")
        # store as artifact if mlflow available
        if mlflow is not None:
            mlflow.log_artifact(str(out_png), artifact_path="plots")
    except Exception:
        pass
