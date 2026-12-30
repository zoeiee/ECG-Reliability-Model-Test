"""Validate recovered WFDB arrays and cache against the original physical hashes."""

import hashlib

import numpy as np
import pandas as pd

from src.signal_processing.ecg import read


def main():
    waveforms = pd.read_csv("data/metadata/waveforms.csv")
    cache = np.load("data/processed/x.npy", mmap_mode="r")
    for n, r in enumerate(waveforms.itertuples()):
        values = read(r.path, r.hz)
        if hashlib.sha256(values.tobytes()).hexdigest() != r.physical_sha256:
            raise ValueError(r.path)
        if r.hz == 100 and not np.array_equal(cache[n], values):
            raise ValueError("Cache mismatch")
    print(len(waveforms), "physical waveforms matched")


if __name__ == "__main__":
    main()
