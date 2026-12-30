import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.data.audit import LABELS


def thresholds(y, p):
    f1 = []
    balanced = []
    for a, b in zip(y.T, p.T):
        if np.unique(a).size < 2:
            raise ValueError("Threshold requires both outcomes")
        prec, rec, t = precision_recall_curve(a, b)
        f1.append(t[np.argmax((2 * prec * rec / (prec + rec + 1e-12))[:-1])])
        fp, tp, t = roc_curve(a, b)
        balanced.append(t[1 + np.argmax((tp - fp)[1:])])
    return {"fixed": [0.5] * 5, "f1": f1, "youden": balanced}


def reliability(a, b):
    bins = []
    for i in range(10):
        mask = np.minimum((b * 10).astype(int), 9) == i
        if mask.any():
            bins.append([float(b[mask].mean()), float(a[mask].mean()), int(mask.sum())])
    return bins


def safe(n, d):
    return float(n / d) if d else None


def evaluate(y, p, t):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if y.shape != p.shape or not np.all((p >= 0) & (p <= 1)) or not len(y):
        raise ValueError("Invalid scores")
    pred = p >= t
    rows = []
    for label, a, b, c in zip(LABELS, y.T, p.T, pred.T):
        tn, fp, fn, tp = map(int, np.bincount(2 * a + c, minlength=4))
        support = a.sum() not in (0, len(a))
        bins = reliability(a, b)
        v = np.clip(b, 1e-8, 1 - 1e-8)
        rows.append(
            dict(
                label=label,
                positive=int(a.sum()),
                prevalence=a.mean(),
                auc=roc_auc_score(a, b) if support else None,
                ap=average_precision_score(a, b) if support else None,
                f1=safe(2 * tp, 2 * tp + fp + fn) if support else None,
                precision=safe(tp, tp + fp),
                recall=safe(tp, tp + fn),
                sensitivity=safe(tp, tp + fn),
                specificity=safe(tn, tn + fp),
                tn=tn,
                fp=fp,
                fn=fn,
                tp=tp,
                brier=((a - b) ** 2).mean(),
                logloss=-(a * np.log(v) + (1 - a) * np.log1p(-v)).mean(),
                ece=sum(abs(x - z) * n for x, z, n in bins) / len(a),
                bins=bins,
            )
        )
    macro = {
        k: np.mean([r[k] for r in rows])
        if all(r[k] is not None for r in rows)
        else None
        for k in ["auc", "ap", "f1", "brier", "logloss", "ece"]
    }
    return dict(
        n=len(y),
        classes=rows,
        **macro,
        micro=roc_auc_score(y.ravel(), p.ravel()) if np.unique(y).size == 2 else None,
        hamming=np.mean(y != pred),
        exact=np.mean((y == pred).all(1)),
    )
