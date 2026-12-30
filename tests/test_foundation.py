import numpy as np
import pandas as pd
import pytest

from src.data.audit import LABELS, partition, table, targets
from src.features.extract import features
from src.metrics.scoring import evaluate, thresholds
from src.signal_processing.ecg import (
    LEADS,
    filtered,
    fit_stats,
    normalize,
    read,
    validate,
)


def test_source():
    for suffix, fs in [("lr", 100), ("hr", 500)]:
        x = read(f"records{fs}/00000/00001_{suffix}", fs)
        assert x.shape == (10 * fs, 12) and np.isfinite(x).all()
        if fs == 100:
            assert x[0, 0] == pytest.approx(-0.119)


def test_contract():
    x = np.zeros((1000, 12))
    for a, fs, leads, u in [
        (x, 500, LEADS, "mV"),
        (x, 100, LEADS[::-1], "mV"),
        (x, 100, LEADS, "V"),
        (x[:990], 100, LEADS, "mV"),
        (x + np.nan, 100, LEADS, "mV"),
    ]:
        with pytest.raises(ValueError):
            validate(a, fs, leads, [u] * 12)


def test_targets():
    assert targets(
        {"X": 0, "B": 100, "C": 10}, {"X": "MI", "B": "NORM", "C": "MI"}
    ) == [1, 1, 0, 0, 0]
    assert not any(targets({"other": 90}, {}))


def test_patients():
    d = table()
    assert (partition(d) == d.split).all()
    assert d.groupby("patient_id").split.nunique().max() == 1
    assert d.loc[d.strat_fold == 10, "split"].eq("test").all()
    assert d.eligible.equals(d[LABELS].sum(axis=1) > 0)
    with pytest.raises(ValueError):
        partition(pd.DataFrame({"patient_id": [1, 1], "strat_fold": [1, 10]}))


def test_calculations():
    t = np.arange(1000) / 100
    a = np.tile(np.sin(2 * np.pi * 10 * t)[:, None], (1, 12))
    f = features(a)
    assert f["dominant_II"] == 10 and f["mid_I"] == pytest.approx(0.5)
    assert f["energy_I"] == pytest.approx(500)
    assert np.std(filtered(a) - a) < 0.05
    with pytest.raises(ValueError):
        filtered(a, high=50)
    flat = features(a * 0)
    assert flat["unreliable"] and np.isnan(flat["bpm"])
    stats = fit_stats(np.stack([a, a * 9]), [0])
    assert normalize(a, stats).std() == pytest.approx(1)


def test_scores():
    y = np.array([[0, 1, 0, 1, 1], [1, 0, 1, 0, 0]])
    p = y * 0.7 + 0.1
    out = evaluate(y, p, thresholds(y, p)["f1"])
    assert out["micro"] == out["auc"] == out["ap"] == out["exact"] == 1
    assert out["brier"] == pytest.approx(0.025)
    assert evaluate(y[:1], p[:1], 0.5)["auc"] is None
