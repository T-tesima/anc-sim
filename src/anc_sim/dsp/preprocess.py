from __future__ import annotations
import numpy as np
from math import gcd
from scipy.signal import butter, filtfilt, resample_poly

def dc_cut(sig: np.ndarray, fs: int, fc: float = 20.0) -> np.ndarray:
    b, a = butter(2, fc / (fs / 2), btype="highpass")
    return filtfilt(b, a, sig)

def resample_to(sig: np.ndarray, fs_in: int, fs_out: int) -> tuple[np.ndarray, int]:
    if fs_in == fs_out:
        return sig, fs_in
    g = gcd(fs_in, fs_out)
    up, down = fs_out // g, fs_in // g
    return resample_poly(sig, up, down), fs_out

def peak_normalize(sig: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    peak = float(np.max(np.abs(sig)) + eps)
    return sig / peak
