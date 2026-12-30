from pathlib import Path

import numpy as np
import wfdb
from scipy import signal

LEADS = "I II III AVR AVL AVF V1 V2 V3 V4 V5 V6".split()


def validate(x, fs, leads, units, expected=100):
    if fs != expected or x.shape != (10 * expected, 12):
        raise ValueError("Unsupported input duration or frequency")
    if list(leads) != LEADS or list(units) != ["mV"] * 12:
        raise ValueError("Unsupported input leads or units")
    if not np.isfinite(x).all():
        raise ValueError("Unsupported input values")


def read(path, expected=100):
    rec = wfdb.read_record(
        Path("data/raw") / path, layout="uniform", kind="physical", resolution=32
    )
    signals = rec.metadata.signals
    validate(
        rec.signals.values,
        rec.metadata.fs,
        [s.name for s in signals],
        [s.units for s in signals],
        expected,
    )
    return rec.signals.values


def filtered(x, low=0.5, high=40, fs=100):
    if not 0 < low < high < fs / 2:
        raise ValueError("Outside passband")
    sos = signal.butter(2, [low, high], fs=fs, btype="bandpass", output="sos")
    return signal.sosfiltfilt(
        sos, x, axis=0, padtype="even", padlen=min(300, len(x) - 1)
    )


def normalize(x, stats):
    mean, std = stats
    return (x - mean) / np.maximum(std, 1e-7)


def fit_stats(x, idx):
    chunks = np.array_split(idx, max(1, len(idx) // 128))
    n = len(idx) * x.shape[1]
    sums = np.zeros((2, x.shape[-1]))
    for chunk in chunks:
        a = x[chunk].astype(float)
        sums += np.array([a.sum((0, 1)), (a * a).sum((0, 1))])
    m, q = sums / n
    return np.array([m, np.sqrt(np.maximum(q - m * m, 0))], dtype="f")
