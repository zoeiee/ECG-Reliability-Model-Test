"""Rebuild large local cache without changing the saved study split."""

import hashlib

import numpy as np
import pandas as pd

from src.signal_processing.ecg import read


def main():
    d = pd.read_csv("data/metadata/waveforms.csv").query("hz==100")
    out = np.lib.format.open_memmap(
        "data/processed/x.npy", mode="w+", shape=(len(d), 1000, 12), dtype="f"
    )
    for i, r in enumerate(d.itertuples()):
        x = read(r.path)
        if hashlib.sha256(x.tobytes()).hexdigest() != r.physical_sha256:
            raise ValueError("Changed source")
        out[i] = x


if __name__ == "__main__":
    main()
