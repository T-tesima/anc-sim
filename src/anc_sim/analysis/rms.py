from __future__ import annotations
import numpy as np

def frame_rms(x: np.ndarray, fs: int, win_sec: float = 0.2, hop_sec: float = 0.02):
    W = int(win_sec * fs)
    H = int(hop_sec * fs)
    out = []
    for start in range(0, len(x) - W + 1, H):
        seg = x[start:start + W]
        out.append(np.sqrt(np.mean(seg**2) + 1e-18))
    t = np.arange(len(out)) * hop_sec
    return np.asarray(out, dtype=np.float64), t
