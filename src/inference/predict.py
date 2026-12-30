from functools import lru_cache
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

from src.features.extract import features
from src.train import build, normalize, tensor
from src.uncertainty.policies import apply, entropy

NAMES = ["Prior", "Logistic", "Forest", "CNN", "Residual"]
NETS = NAMES[-2:]


@lru_cache
def load(name):
    if name not in NAMES:
        raise ValueError("Unknown model")
    if name in NETS:
        model = build(name)
        model.load_state_dict(
            torch.load(f"checkpoints/{name}.pt", map_location="cpu", weights_only=True)
        )
        return model.eval()
    model = joblib.load(f"checkpoints/{name}.joblib")
    if name == "Forest":
        for e in model[-1].estimators_:
            e.n_jobs = 1
    return model


@lru_cache
def stats():
    return np.load("checkpoints/stats.npy")


def prepare(name, x):
    if name in NETS:
        return tensor(normalize(x, stats()))
    return np.array([list(features(a).values()) for a in x])


@torch.no_grad()
def predict(name, a, coef=None):
    model = load(name)
    if name not in NETS:
        return model.predict_proba(a), None
    raw = []
    uncert = []
    for batch in a.split(128):
        z = batch
        for layer in list(model.children())[:-2]:
            z = layer(z)
        raw.append(model[-1](z).sigmoid().numpy().astype(float))
        if coef is not None:
            # Only the classifier head has dropout. Reuse deterministic features.
            samples = torch.nn.functional.dropout(
                z.expand(16, -1, -1), p=model[-2].p, training=True
            )
            draws = model[-1](samples).sigmoid().numpy().astype(float)
            uncert.append(apply(draws, coef).std(0))
    return np.vstack(raw), np.vstack(uncert) if uncert else None


def explain(name, x, label):
    model = load(name)
    a = prepare(name, x[None]).requires_grad_()
    value = model(a)[0, label]
    grad = torch.autograd.grad(value, a)[0].abs().detach().numpy()[0]
    # Occlude successive 0.5 s blocks across leads at the training mean.
    with torch.no_grad():
        masked = a.repeat(20, 1, 1)
        for i in range(20):
            masked[i, :, i * 50 : (i + 1) * 50] = 0
        delta = (value - model(masked)[:, label]).tolist()
    return dict(
        lead=grad.mean(1).tolist(),
        gradient=grad.reshape(12, 20, 50).mean((0, 2)).tolist(),
        delta=delta,
    )


def benchmark(name, x, coef):
    def measure(fn, n=30):
        fn()
        times = []
        for _ in range(n):
            start = perf_counter()
            fn()
            times.append((perf_counter() - start) * 1000)
        return float(np.median(times))

    a = prepare(name, x)

    def end():
        p, _ = predict(name, prepare(name, x[:1]), coef)
        return entropy(apply(p, coef))

    suffix = "pt" if name in NETS else "joblib"
    return dict(
        bytes=Path(f"checkpoints/{name}.{suffix}").stat().st_size,
        preprocess=measure(lambda: prepare(name, x[:1])),
        single=measure(lambda: predict(name, a[:1])),
        withMC=measure(lambda: predict(name, a[:1], coef)) if name in NETS else None,
        end=measure(end),
        throughput=len(x) * 1000 / measure(lambda: predict(name, a), 10),
    )
