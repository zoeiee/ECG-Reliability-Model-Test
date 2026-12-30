import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.audit import LABELS, table
from src.inference.predict import NAMES, NETS, benchmark, predict, prepare
from src.metrics.scoring import evaluate, thresholds
from src.uncertainty.policies import analysis, apply, platt, policies


def inputs(name, idx):
    if name in NETS:
        return prepare(name, np.load("data/processed/x.npy", mmap_mode="r")[idx])
    return pd.read_pickle("data/processed/features.pkl").to_numpy()[idx]


def develop():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    d = table()
    y = d[LABELS].values
    q = np.load("data/processed/q.npy")
    cal = d.index[d.eligible & d.split.eq("calibrate")]
    val = d.index[d.eligible & d.split.eq("tune")]
    results = {}
    for name in NAMES:
        co = platt(y[cal], predict(name, inputs(name, cal))[0])
        raw, mc = predict(name, inputs(name, val), co)
        p = apply(raw, co)
        ts = thresholds(y[val], p)
        u = policies(p, ts["f1"], q[val], mc)
        bench = benchmark(
            name, np.load("data/processed/x.npy", mmap_mode="r")[val[:64]], co
        )
        results[name] = dict(
            coef=co.tolist(),
            thresholds=ts,
            alert=np.quantile(u["Combined"], 0.8),
            elevated=np.quantile(u["Entropy"], 0.75),
            metrics=evaluate(y[val], p, ts["f1"]),
            review=analysis(y[val], p >= ts["f1"], u),
            bench=bench,
        )
        print(name, results[name]["metrics"]["auc"], bench, flush=True)
    Path("outputs/development.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    develop()
