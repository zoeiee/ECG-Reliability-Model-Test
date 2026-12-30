"""Waveform-only descriptors, with power in mV squared."""

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.data.audit import table
from src.signal_processing.ecg import LEADS, fit_stats

BAND = butter(2, [5, 20], fs=100, output="sos", btype="bandpass")


def rhythm(x):
    z = np.abs(sosfiltfilt(BAND, x[:, 1]))
    peaks = find_peaks(
        z, distance=28, prominence=max(1e-6, 0.4 * np.percentile(z, 99.5))
    )[0]
    rr = np.diff(peaks) / 100
    ok = (
        len(rr) >= 4
        and rr.min() >= 0.3
        and rr.max() <= 2
        and rr.std() < 0.3 * rr.mean()
    )
    return peaks, dict(
        rr_mean=rr.mean() if ok else np.nan,
        rr_median=np.median(rr) if ok else np.nan,
        bpm=60 / rr.mean() if ok else np.nan,
        rr_sd=rr.std() if ok else np.nan,
        unreliable=int(not ok),
    )


def features(x):
    if x.shape != (1000, 12) or not np.isfinite(x).all():
        raise ValueError("Invalid voltage array")
    x = x.astype(float)
    low, med, high = np.percentile(x, [25, 50, 75], axis=0)
    freq = np.fft.rfftfreq(len(x), 0.01)
    power = np.abs(np.fft.rfft(x - x.mean(0), axis=0) / len(x)) ** 2
    power[1:-1] *= 2
    total = power.sum(0)
    frac = power / (total + 1e-18)

    def band(a, b):
        return power[(freq >= a) & (freq < b)].sum(0)

    stats = dict(
        mean=x.mean(0),
        sd=x.std(0),
        median=med,
        iqr=high - low,
        minimum=x.min(0),
        maximum=x.max(0),
        rms=np.sqrt((x * x).mean(0)),
        energy=(x * x).sum(0),
        span=np.ptp(x, axis=0),
        dominant=freq[power.argmax(0)],
        spectral=total,
        entropy=-(frac * np.log(frac + 1e-18)).sum(0),
        drift=band(0.1, 0.5),
        slow=band(0.5, 5),
        mid=band(5, 20),
        fast=band(20, 35),
        noise=band(35, 51),
        flat=(np.diff(x, axis=0) == 0).mean(0),
        extrema=((x == x.min(0)) | (x == x.max(0))).mean(0),
    )
    result = {
        f"{k}_{lead}": val for k, v in stats.items() for lead, val in zip(LEADS, v)
    }
    result["limb_error"] = np.std(x[:, 0] + x[:, 2] - x[:, 1])
    return result | rhythm(x)[1]


def quality(f):
    return np.column_stack(
        [
            f.filter(regex="^" + name + "_").max(axis=1)
            for name in ["drift", "noise", "flat", "extrema"]
        ]
        + [f.limb_error]
    )


def main():
    d = table()
    x = np.load("data/processed/x.npy", mmap_mode="r")
    train = d.index[d.eligible & d.split.eq("train")].to_numpy()
    np.save("checkpoints/stats", fit_stats(x, train))
    f = pd.DataFrame(map(features, x))
    f.to_pickle("data/processed/features.pkl")
    q = quality(f)
    # Training empirical CDFs keep unlike measurement scales comparable.
    scores = np.column_stack(
        [
            np.searchsorted(np.sort(col[train]), col, side="left") / len(train)
            for col in q.T
        ]
    )
    np.save("data/processed/q", scores.mean(1))
    print(f.shape, f.unreliable.mean())


if __name__ == "__main__":
    main()
