"""Paired cluster bootstrap, holding already fitted rules fixed."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.data.audit import table


def auc(y, p):
    pos = y.sum(0)
    return np.mean(
        ((y * rankdata(p, axis=0)).sum(0) - pos * (pos + 1) / 2)
        / (pos * (len(y) - pos))
    )


def main():
    rng = np.random.default_rng(42)
    d = table().query("eligible and split=='test'").reset_index(drop=True)
    ids = d.groupby("patient_id").indices
    groups = list(ids.values())
    arrays = [
        dict(np.load(f"outputs/{name}.npz")) for name in ["Residual", "Forest", "CNN"]
    ]
    r = arrays[0]
    artifact = d.artifact.to_numpy()

    def stats(i):
        y = r["y"][i]
        a, b, h = [auc(y, v["p"][i]) for v in arrays]
        errors = (y != r["pred"][i]).mean(1)
        k = round(0.8 * len(i))
        risk = errors[np.argsort(r["Entropy"][i])[:k]].mean()
        rand = errors[np.argsort(r["Random"][i])[:k]].mean()
        g = artifact[i]
        score = r["p"][i]
        return [
            a,
            b,
            h,
            a - b,
            h - b,
            h - a,
            risk,
            risk - rand,
            auc(y[g], score[g]) - auc(y[~g], score[~g]),
            ((y - r["p"][i]) ** 2 - (y - r["raw"][i]) ** 2).mean(),
        ]

    draws = [
        stats(
            np.concatenate(
                [groups[j] for j in rng.integers(len(groups), size=len(groups))]
            )
        )
        for _ in range(1000)
    ]
    z = pd.DataFrame(
        [stats(np.arange(len(d))), *np.quantile(draws, [0.025, 0.975], axis=0)],
        index=["estimate", "low", "high"],
        columns=[
            "Residual",
            "Forest",
            "CNN",
            "Residual-Forest",
            "CNN-Forest",
            "CNN-Residual",
            "Entropy80",
            "Entropy-Random",
            "ArtifactGap",
            "BrierDelta",
        ],
    ).T
    print(z)
    z.to_csv("outputs/bootstrap.csv")


if __name__ == "__main__":
    main()
