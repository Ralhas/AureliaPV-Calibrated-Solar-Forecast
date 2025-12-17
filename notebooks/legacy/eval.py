"""Docstring intentionally concise for maintainability."""

    tsu = sorted(df[ts_col].unique())
    for i in range(folds):
        split_idx = len(tsu) - (folds - i)*step - horizon
        if split_idx <= 0: continue
        cutoff = tsu[split_idx]
        tr = df[df[ts_col] <= cutoff].copy()
        te = df[(df[ts_col] > cutoff) & (df[ts_col] <= tsu[split_idx + horizon])].copy()
        yield tr, te

def main(cfg_path: str)->None:
    """Docstring intentionally concise for maintainability."""

    cfg = load_config(cfg_path).raw
    d = cfg['data']
    ev = cfg['eval']['rolling']
    train = pd.read_csv(d['train_csv'], parse_dates=[d['timestamp_col']])
    site = train[d['site_col']].iloc[0]
    df = train[train[d['site_col']] == site].copy()
    df = add_time_features(df, d['timestamp_col'])
    model = joblib.load("artifacts/model.pkl")
    rows = []
    for tr, te in rolling_splits(df, d['timestamp_col'], ev['horizon'], ev['folds'], ev['step']):
        ytr, yte = tr[d['target_col']].values, te[d['target_col']].values
        ptr = model.predict(tr[d['timestamp_col']]); pte = model.predict(te[d['timestamp_col']])
        lo_tr, hi_tr = ptr[min(model.quantiles)], ptr[max(model.quantiles)]
        q = cqr_calibrate(ytr, lo_tr, hi_tr, alpha=0.1)
        lo_te, hi_te = cqr_predict(pte[min(model.quantiles)], pte[max(model.quantiles)], q)
        pin = lambda y, yq, qv: float(np.mean(np.maximum(qv*(y-yq),(qv-1)*(y-yq))))
        row = {
            "pre_Pinball@0.1": pin(yte, pte[0.1], 0.1),
            "pre_Pinball@0.5": pin(yte, pte[0.5], 0.5),
            "pre_Pinball@0.9": pin(yte, pte[0.9], 0.9),
            "post_Coverage@90": coverage(yte, lo_te, hi_te),
        }
        rows.append(row)
    pd.DataFrame(rows).to_csv("artifacts/eval_rolling.csv", index=False)
    print("Saved artifacts/eval_rolling.csv")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    main(a.config)
