
Run the demo service:
```bash
uvicorn serve.app:app --host 0.0.0.0 --port 8000
```

Example request:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "model": "ensemble",
  "ensemble": "lgbm,nhits",
  "weights": "0.4,0.6",
  "horizon": 24,
  "freq": "H",
  "ds": ["2020-01-01T00:00:00","2020-01-01T01:00:00"],
  "y": [0.0, 0.1]
}'
```
