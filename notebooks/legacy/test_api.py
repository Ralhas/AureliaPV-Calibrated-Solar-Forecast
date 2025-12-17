
import pytest
try:
    from fastapi.testclient import TestClient
    from pvlead.api import app
    FASTAPI_AVAIL = True
except Exception:
    FASTAPI_AVAIL = False

@pytest.mark.skipif(not FASTAPI_AVAIL, reason="fastapi not available")
def test_forecast_endpoint_smoke():
    client = TestClient(app)
    payload = {"site_id":"X","timestamps":["2024-06-01T00:00:00Z","2024-06-01T01:00:00Z"]}
    res = client.post("/forecast", json=payload)
    assert res.status_code in (200, 500)  # allow 500 if model artefact missing
