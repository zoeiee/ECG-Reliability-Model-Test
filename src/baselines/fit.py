import json
from time import perf_counter

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src.data.audit import LABELS, table
from src.metrics.scoring import evaluate, thresholds


def models():
    yield "Prior", DummyClassifier(strategy="prior")
    yield "Logistic", LogisticRegression(C=0.1, max_iter=800)
    yield (
        "Forest",
        RandomForestClassifier(
            n_estimators=100, min_samples_leaf=4, n_jobs=5, random_state=42
        ),
    )


def main():
    d = table()
    f = pd.read_pickle("data/processed/features.pkl").to_numpy()
    y = d[LABELS].values
    tr = d.eligible & d.split.eq("train")
    val = d.eligible & d.split.eq("tune")
    results = {}
    for name, base in models():
        start = perf_counter()
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            OneVsRestClassifier(base),
        )
        with threadpool_limits(2):
            model.fit(f[tr], y[tr])
            p = model.predict_proba(f[val])
        seconds = perf_counter() - start
        joblib.dump(model, f"checkpoints/{name}.joblib")
        t = thresholds(y[val], p)
        scores = evaluate(y[val], p, t["f1"])
        results[name] = dict(seconds=seconds, thresholds=t, metrics=scores)
        print(name, seconds, scores["auc"], scores["ap"], scores["f1"], flush=True)
    with open("outputs/baselines.json", "w") as file:
        json.dump(results, file, indent=2)


if __name__ == "__main__":
    main()
