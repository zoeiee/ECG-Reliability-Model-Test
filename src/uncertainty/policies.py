import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from src.metrics.scoring import safe


def logits(p):
    return logit(np.clip(p, 1e-6, 1 - 1e-6))


def platt(y, p):
    coefs = []
    for a, b in zip(y.T, logits(p).T):
        if np.unique(a).size < 2:
            raise ValueError("Missing calibration outcomes")
        m = LogisticRegression(tol=1e-8).fit(b[:, None], a)
        coefs.append([float(m.coef_[0, 0]), float(m.intercept_[0])])
    return np.array(coefs)


def apply(p, coef):
    return expit(logits(p) * coef[:, 0] + coef[:, 1])


def entropy(p):
    x = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    return -(x * np.log2(x) + (1 - x) * np.log2(1 - x))


def policies(p, t, q, mc=None):
    e = entropy(p).mean(1)
    result = dict(
        Entropy=e,
        Margin=1 - np.abs(p - t).min(1),
        Quality=q,
        Combined=(q + e) / 2,
        Random=np.random.default_rng(42).random(len(p)),
    )
    if mc is not None:
        result["Dropout"] = mc.mean(1)
    return result


def order(u):
    return np.lexsort((np.random.default_rng(43).random(len(u)), u))


def curve(y, pred, u):
    errors = (y != pred).mean(1)[order(u)]
    return errors.cumsum() / np.arange(1, len(errors) + 1)


def retained(y, pred, u, coverage):
    if not 0 < coverage <= 1 or not len(y):
        raise ValueError("Unsupported coverage")
    k = max(1, round(len(y) * coverage))
    idx = order(u)[:k]
    a, b = y[idx], pred[idx]
    tp = (a * b).sum(0)
    pos = a.sum(0)
    return dict(
        n=len(y),
        kept=k,
        deferred=len(y) - k,
        coverage=k / len(y),
        risk=(a != b).mean(),
        exactError=(a != b).any(1).mean(),
        positive=pos.tolist(),
        prevalence=(pos / k).tolist(),
        deferredPositive=(y.sum(0) - pos).tolist(),
        fn=(pos - tp).tolist(),
        fp=((1 - a) * b).sum(0).tolist(),
        recall=[safe(t, n) for t, n in zip(tp, pos)],
    )


def analysis(y, pred, methods):
    return {
        name: dict(
            aurc=curve(y, pred, u).mean(),
            points=[retained(y, pred, u, c) for c in [1, 0.95, 0.9, 0.8, 0.7]],
        )
        for name, u in methods.items()
    }
