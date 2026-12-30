"""Apply frozen development choices once and save de-identified predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.audit import FLAGS, LABELS, table
from src.develop import inputs
from src.inference.predict import NAMES, predict
from src.metrics.scoring import evaluate
from src.uncertainty.policies import analysis, apply, entropy, policies


def masks(d):
    return {
        "All": np.ones(len(d), bool),
        "Documented": d.artifact.values,
        "None documented": ~d.artifact.values,
        **{k: d[k].values for k in FLAGS},
    }


def subgroups(d, y, p, t, u, alert):
    groups = masks(d)
    age = pd.cut(
        d.age,
        [-1, 39, 59, 79, 89, 301],
        labels=["0–39", "40–59", "60–79", "80–89", "masked"],
    )
    for key, s in [
        ("Age", age),
        ("Sex", d.sex),
        ("Device", d.device),
        ("Site", d.site),
    ]:
        for v in s.unique():
            mask = s.isna() if pd.isna(v) else s == v
            if mask.sum() >= 30:
                groups[f"{key} {v}"] = mask.to_numpy()
    out = {}
    for k, m in groups.items():
        if not m.any():
            continue
        b = u["Combined"][m] <= alert
        r = evaluate(y[m], p[m], t)
        r.update(
            patients=int(d.patient_id[m].nunique()),
            uncertainty=u["Entropy"][m].mean(),
            deferral=1 - b.mean(),
            risk=((p[m][b] >= t) != y[m][b]).mean() if b.any() else None,
        )
        out[k] = r
    return out


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    dev = json.loads(Path("outputs/development.json").read_text())
    d = table().query("eligible and split=='test'")
    y = d[LABELS].values
    q = np.load("data/processed/q.npy")[d.index]
    results = {}
    for name in NAMES:
        cfg = dev[name]
        co = np.array(cfg["coef"])
        ts = cfg["thresholds"]
        t = np.array(ts["f1"])
        raw, mc = predict(name, inputs(name, d.index), co)
        p = apply(raw, co)
        u = policies(p, t, q, mc)
        pred = p >= t
        data = dict(y=y, p=p, raw=raw, pred=pred, idx=d.index.values, **u)
        if mc is not None:
            data["sd"] = mc
        np.savez_compressed(f"outputs/{name}.npz", **data)
        df = d[FLAGS].copy()
        df.insert(0, "record", np.arange(1, len(d) + 1))
        for col, vals in [
            ("reference", y),
            ("score", raw),
            ("calibrated", p),
            ("prediction", pred),
            ("entropy", entropy(p)),
            ("distance", np.abs(p - t)),
            ("sd", mc),
        ]:
            if vals is not None:
                df[[f"{col}_{label}" for label in LABELS]] = vals
        df[list(u)] = np.column_stack(list(u.values()))
        df["status"] = np.select(
            [u["Combined"] > cfg["alert"], u["Entropy"] > cfg["elevated"]],
            ["Review required", "Elevated uncertainty"],
            default="Prediction available",
        )
        df.to_csv(f"outputs/{name}.csv", index=False)
        scores = {k: evaluate(y, p, v) for k, v in ts.items()}
        results[name] = dict(
            raw=evaluate(y, raw, 0.5),
            scores=scores,
            review=analysis(y, pred, u),
            subgroups=subgroups(d, y, p, t, u, cfg["alert"]),
            bench=cfg["bench"],
            thresholds=ts,
        )
        print(name, scores["f1"]["auc"], flush=True)
    Path("outputs/results.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
