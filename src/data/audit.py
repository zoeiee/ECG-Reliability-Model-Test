import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.signal_processing.ecg import LEADS, read

LABELS = "NORM MI STTC CD HYP".split()
FLAGS = "baseline_drift static_noise burst_noise electrodes_problems".split()


def targets(codes, mapping):
    present = {mapping.get(c) for c in codes}
    return [int(label in present) for label in LABELS]


def partition(d):
    if (
        d.patient_id.isna().any()
        or not d.strat_fold.isin(range(1, 11)).all()
        or d.groupby("patient_id").strat_fold.nunique().max() != 1
    ):
        raise ValueError("Unsafe folds")
    s = np.where(d.strat_fold == 10, "test", "train").astype("<U12")
    val = np.flatnonzero(d.strat_fold == 9)
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42).split(
            val, groups=d.patient_id.values[val]
        )
    )
    s[val[a]] = "calibrate"
    s[val[b]] = "tune"
    return s


def metadata():
    d = pd.read_csv("data/raw/ptbxl_database.csv")
    assert d.ecg_id.is_unique and len(d) > 0
    m = pd.read_csv("data/raw/scp_statements.csv", index_col=0)
    mapping = m.loc[m.diagnostic.eq(1), "diagnostic_class"].dropna().to_dict()
    assert set(mapping.values()) == set(LABELS)
    pd.Series(mapping, name="class").to_csv("data/metadata/mapping.csv")
    pd.DataFrame({"missing": d.isna().sum(), "distinct": d.nunique()}).to_csv(
        "outputs/fields.csv"
    )
    codes = d.scp_codes.map(ast.literal_eval)
    counts = Counter(str(v) for row in codes for k, v in row.items() if k in mapping)
    Path("outputs/likelihoods.json").write_text(json.dumps(counts))
    y = pd.DataFrame([targets(row, mapping) for row in codes], columns=LABELS)
    d[LABELS] = y
    d["eligible"] = y.sum(axis=1) > 0
    d["split"] = partition(d)
    d[
        [
            "ecg_id",
            "patient_id",
            "age",
            "sex",
            "device",
            "site",
            "recording_date",
            "validated_by_human",
        ]
    ].to_csv("data/metadata/audit.csv", index=False)
    flags = d[FLAGS].fillna("").apply(lambda s: s.str.strip().ne(""))
    d[FLAGS] = flags
    d["artifact"] = flags.any(axis=1)
    d[
        ["ecg_id", "strat_fold", "split", "eligible", "artifact"] + LABELS + FLAGS
    ].to_csv("data/splits/records.csv", index=False)
    d.groupby(["strat_fold", "split", "eligible"]).agg(
        records=("ecg_id", "size"), patients=("patient_id", "nunique")
    ).to_csv("outputs/folds.csv")
    y.value_counts().to_csv("outputs/combinations.csv")
    (y.T @ y).to_csv("outputs/cooccurrence.csv")
    d.groupby(["eligible", "artifact"])[LABELS].agg(["sum", "size"]).to_csv(
        "outputs/quality.csv"
    )
    return d


def table():
    return pd.read_csv("data/splits/records.csv").merge(
        pd.read_csv("data/metadata/audit.csv"), on="ecg_id", validate="one_to_one"
    )


def waveform(d, rates=(100, 500)):
    out = (
        np.lib.format.open_memmap(
            "data/processed/x.npy", mode="w+", shape=(len(d), 1000, 12), dtype="f"
        )
        if 100 in rates
        else None
    )
    manifest = []
    for rate, col in [(100, "filename_lr"), (500, "filename_hr")]:
        if rate not in rates:
            continue
        for i, path in enumerate(d[col]):
            try:
                x = read(path, rate)
            except Exception as exc:
                raise RuntimeError(f"Audit failed at {path}") from exc
            if rate == 100:
                out[i] = x
            flat = (np.ptp(x, axis=0) == 0).sum()
            manifest.append(
                [
                    path,
                    rate,
                    len(x),
                    " ".join(LEADS),
                    "mV",
                    flat,
                    x.min(),
                    x.max(),
                    hashlib.sha256(x.tobytes()).hexdigest(),
                ]
            )
        print("verified", rate, len(d), flush=True)
    frame = pd.DataFrame(
        manifest,
        columns="path hz samples leads units constant_leads min max physical_sha256".split(),
    )
    if 100 not in rates:
        frame = pd.concat(
            [pd.read_csv("data/metadata/waveforms.csv").query("hz==100"), frame],
            ignore_index=True,
        )
    frame["duplicate"] = frame.physical_sha256.duplicated(keep=False)
    frame.to_csv("data/metadata/waveforms.csv", index=False)
    print(frame.groupby("hz")[["constant_leads", "duplicate"]].sum())
    if frame.duplicate.any():
        raise ValueError("Investigate identical waveforms before training")


if __name__ == "__main__":
    waveform(metadata())
