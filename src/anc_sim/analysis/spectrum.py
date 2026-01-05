from __future__ import annotations
import numpy as np
from scipy.signal import welch

def third_oct_centers(fmin=20.0, fmax=8000.0, fref=1000.0) -> np.ndarray:
    centers = []
    k = int(np.round(3 * np.log2(fmin / fref)))
    while True:
        fc = fref * (2 ** (k / 3))
        if fc > fmax:
            break
        if fc >= fmin:
            centers.append(fc)
        k += 1
    return np.array(centers, dtype=np.float64)

def band_edges(fc: float) -> tuple[float, float]:
    k = 2 ** (1 / 6)
    return fc / k, fc * k

def band_power_from_welch(f: np.ndarray, Pxx: np.ndarray, fc_list: np.ndarray) -> np.ndarray:
    out = []
    df = float(np.mean(np.diff(f))) if len(f) > 1 else 0.0
    for fc in fc_list:
        fl, fh = band_edges(float(fc))
        idx = np.where((f >= fl) & (f < fh))[0]
        if len(idx) == 0 or df == 0.0:
            out.append(np.nan)
        else:
            out.append(float(np.sum(Pxx[idx]) * df))
    return np.array(out, dtype=np.float64)

def welch_psd(x: np.ndarray, fs: int, nperseg: int = 4096):
    noverlap = nperseg // 2
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap)
    return f, Pxx
