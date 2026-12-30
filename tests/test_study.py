import numpy as np
import torch
from fastapi.testclient import TestClient

from backend.main import app
from src.data.audit import LABELS, table
from src.train import build
from src.uncertainty.policies import apply, curve, entropy, order, platt, retained

client = TestClient(app)


def test_heads():
    for n in ["CNN", "Residual"]:
        assert build(n)(torch.zeros(2, 12, 1000)).shape == (2, 5)


def test_policy():
    y = np.eye(5, dtype=int)
    p = y * 0.6 + 0.2
    c = platt(y, p)
    assert (c[:, 0] > 0).all() and apply(p, c).shape == y.shape
    assert entropy([0, 0.5, 1]).tolist() == [entropy([0])[0], 1.0, entropy([1])[0]]
    u = np.arange(5)
    pred = y.copy()
    pred[-1] = 0
    assert curve(y, pred, u)[-1] == 0.04
    assert retained(y, pred, u, 0.8)["risk"] == 0
    assert order(-u)[0] == 4


def test_controls():
    summary = client.get("/api/summary").json()
    for model in summary["models"]:
        resp = client.get("/api/record/1", params=dict(model=model))
        assert resp.status_code == 200, resp.text[:150]
        a = resp.json()
        assert len(a["original"]) == 12 and len(a["original"][0]) == 1000
        assert "patient_id" not in a
        ev = client.get("/api/evaluation", params=dict(model=model)).json()
        for method in ev["review"]:
            b = client.get(
                "/api/simulator", params=dict(model=model, method=method)
            ).json()["selected"]
            assert b == ev["review"][method]["points"][3]
        assert (
            client.get(
                "/api/cases", params=dict(model=model, kind="Errors")
            ).status_code
            == 200
        )
    assert client.get("/api/record/0?model=CNN").status_code == 404
    assert client.get("/api/simulator?model=Forest&method=Dropout").status_code == 422
    assert client.get("/api/simulator?model=CNN&coverage=101").status_code == 422


def test_alignment():
    d = table().query("eligible and split=='test'")
    a = np.load("outputs/CNN.npz")
    assert np.array_equal(a["y"], d[LABELS].values)
    assert (a["sd"] >= 0).all() and a["sd"].mean() > 0


def test_exports_and_privacy():
    for kind in ["predictions", "configuration", "intervals", "review", "metrics"]:
        response = client.get(f"/api/export/{kind}?model=Residual")
        assert response.status_code == 200
        for key in ["patient_id", "recording_date", "ecg_id", "scp_codes"]:
            assert key not in response.text
    assert "training" in client.get("/api/export/configuration?model=CNN").json()


def test_fitted_artifacts():
    import json
    from pathlib import Path

    from sklearn.metrics import roc_auc_score

    from src.metrics.bootstrap import auc

    report = json.loads(Path("outputs/results.json").read_text())
    for name, result in report.items():
        a = np.load(f"outputs/{name}.npz")
        y, p = a["y"], a["p"]
        assert np.allclose(auc(y, p), roc_auc_score(y, p))
        assert np.isclose(auc(y, p), result["scores"]["f1"]["auc"])
        assert np.all((p >= result["thresholds"]["f1"]) == a["pred"])
