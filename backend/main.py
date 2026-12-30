"""Loopback-only retrospective browser. Never accept file paths or uploads."""

import json
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.metrics import precision_recall_curve, roc_curve

from src.data.audit import FLAGS, LABELS, table
from src.evaluate import masks
from src.features.extract import rhythm
from src.inference.predict import NAMES, NETS, explain, predict, prepare
from src.signal_processing.ecg import LEADS, filtered, read, validate
from src.uncertainty.policies import apply, curve, entropy, retained

app = FastAPI(title="ECG reliability • retrospective research")
torch.set_num_threads(2)
Model = Enum("Model", {k: k for k in NAMES}, type=str)
d = table()
test = d.query("eligible and split=='test'")
groups = masks(test)
dev = json.loads(Path("outputs/development.json").read_text())
results = json.loads(Path("outputs/results.json").read_text())
data = {k: dict(np.load(f"outputs/{k}.npz")) for k in NAMES}
for a in data.values():
    if not np.array_equal(a["idx"], test.index):
        raise RuntimeError("Incompatible study artifacts")
manifest = pd.read_csv("data/metadata/waveforms.csv").query("hz==100")
q95 = np.quantile(
    np.load("data/processed/q.npy")[d.eligible & d.split.eq("train")], 0.95
)


class Record(BaseModel):
    number: int
    original: list[list[float]]
    processed: list[list[float]]
    flags: list[str]
    quality: float
    reference: list[str]
    status: str
    score: list[float]
    calibrated: list[float]
    uncertainty: list[float]
    sd: list[float] | None
    attribution: dict[str, list[float]] | None
    peaks: list[int]
    reliable: bool


class Scenario(BaseModel):
    selected: dict
    baseline: dict
    random: dict
    series: list[dict[str, float]]


@app.get("/api/summary")
def summary():
    return dict(
        records=len(d),
        patients=d.patient_id.nunique(),
        eligible=int(d.eligible.sum()),
        test=len(test),
        labels=LABELS,
        leads=LEADS,
        groups=list(groups),
        counts=d[LABELS].sum().tolist(),
        splits=d[d.eligible].groupby("split").size().to_dict(),
        models={
            n: dict(metrics=v["scores"]["f1"], bench=v["bench"])
            for n, v in results.items()
        },
    )


def annotations(i):
    return [k for k in FLAGS if test.iloc[i][k]]


@app.get("/api/record/{number}", response_model=Record)
def record(number: int, model: Model, label: int = Query(0, ge=0, le=4)):
    if not 1 <= number <= len(test):
        raise HTTPException(404, "Unsupported input")
    i = number - 1
    n = model.value
    a = data[n]
    cfg = dev[n]
    try:
        x = read(manifest.iloc[test.index[i]].path)
        validate(x, 100, LEADS, ["mV"] * 12)
    except (ValueError, OSError) as exc:
        raise HTTPException(422, "Unsupported input") from exc
    raw = predict(n, prepare(n, x[None]))[0][0]
    if not np.allclose(raw, a["raw"][i], atol=2e-5):
        raise HTTPException(409, "Checkpoint does not match evaluation")
    p = apply(raw, np.array(cfg["coef"]))
    status = (
        "Review required"
        if a["Combined"][i] > cfg["alert"]
        else "Elevated uncertainty"
        if a["Entropy"][i] > cfg["elevated"]
        else "Prediction available"
    )
    peaks, f = rhythm(x)
    return Record(
        number=number,
        original=x.T.round(6).tolist(),
        processed=filtered(x).T.round(6).tolist(),
        flags=annotations(i),
        quality=a["Quality"][i],
        reference=np.array(LABELS)[a["y"][i] > 0].tolist(),
        status=status,
        score=raw.tolist(),
        calibrated=p.tolist(),
        uncertainty=entropy(p).tolist(),
        sd=a["sd"][i].tolist() if "sd" in a else None,
        attribution=explain(n, x, label) if n in NETS else None,
        peaks=peaks.tolist(),
        reliable=not f["unreliable"],
    )


@app.get("/api/evaluation")
def evaluation(model: Model, label: int = Query(0, ge=0, le=4)):
    a = data[model.value]
    y, p = a["y"][:, label], a["p"][:, label]
    fp, tp, _ = roc_curve(y, p)
    pre, rec, _ = precision_recall_curve(y, p)
    return dict(
        **results[model.value],
        roc=np.column_stack([fp, tp]).tolist(),
        pr=np.column_stack([rec, pre]).tolist(),
    )


@app.get("/api/simulator", response_model=Scenario)
def simulator(
    model: Model,
    method: str = "Entropy",
    baseline: str = "Random",
    group: str = "All",
    coverage: int = Query(80, ge=1, le=100),
):
    n = model.value
    a = data[n]
    if group not in groups or not all(
        m in results[n]["review"] for m in [method, baseline]
    ):
        raise HTTPException(422, "Unsupported scenario")
    mask = groups[group]
    if not mask.any():
        raise HTTPException(404, "No records")
    y, pred = a["y"][mask], a["pred"][mask]

    def point(m):
        return retained(y, pred, a[m][mask], coverage / 100)

    lines = {
        k: curve(y, pred, a[m][mask])
        for k, m in [("policy", method), ("comparison", baseline), ("random", "Random")]
    }
    idx = np.unique(
        np.r_[
            np.linspace(0, len(y) - 1, min(200, len(y))).astype(int),
            point(method)["kept"] - 1,
        ]
    )
    return Scenario(
        selected=point(method),
        baseline=point(baseline),
        random=point("Random"),
        series=[
            dict(x=(i + 1) / len(y), **{k: v[i] for k, v in lines.items()}) for i in idx
        ],
    )


@app.get("/api/cases")
def cases(
    model: Model,
    kind: Literal[
        "Errors",
        "Confident errors",
        "High entropy",
        "Artifact documented",
        "Quality flag",
    ],
    label: int = Query(-1, ge=-1, le=4),
):
    a = data[model.value]
    error = a["y"] != a["pred"]
    sel = np.ones(len(test), bool) if label == -1 else error[:, label]
    wrong = error.any(1)
    high = (np.maximum(a["p"], 1 - a["p"]) >= 0.9) & error
    sel &= {
        "Errors": wrong,
        "Confident errors": high.any(1) if label < 0 else high[:, label],
        "High entropy": a["Entropy"] > dev[model.value]["elevated"],
        "Artifact documented": groups["Documented"],
        "Quality flag": a["Quality"] >= q95,
    }[kind]
    idx = np.where(sel)[0]
    order = (
        np.argsort(-a["Entropy"][idx])
        if kind == "High entropy"
        else np.argsort(a["Entropy"][idx])
    )

    def labels(v):
        return np.array(LABELS)[v.astype(bool)].tolist()

    return dict(
        total=len(idx),
        rows=[
            dict(
                number=int(i + 1),
                reference=labels(a["y"][i]),
                prediction=labels(a["pred"][i]),
                errors=labels(error[i]),
                flags=annotations(i),
                quality=a["Quality"][i],
                entropy=a["Entropy"][i],
            )
            for i in idx[order[:60]]
        ],
    )


@app.get("/api/export/{kind}")
def export(
    kind: Literal["predictions", "metrics", "configuration", "review", "intervals"],
    model: Model,
):
    n = model.value
    if kind == "configuration":
        return {
            "release": "PTB-XL 1.0.3",
            "model": n,
            "order": LABELS,
            "training": json.loads(Path("configs/train.json").read_text()),
            "baselines": {
                "Logistic": {"C": 0.1},
                "Forest": {"trees": 100, "minimum_leaf": 4, "seed": 42},
                "Prior": "training prevalence",
            },
            "development": dev[n],
        }
    if kind == "review":
        return results[n]["review"]
    path = {
        "predictions": f"outputs/{n}.csv",
        "metrics": "outputs/results.json",
        "intervals": "outputs/bootstrap.csv",
    }[kind]
    return FileResponse(path, filename=Path(path).name)


if Path("frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True))
