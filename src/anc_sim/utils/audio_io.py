from __future__ import annotations
import numpy as np
import soundfile as sf

def load_wav(path: str) -> tuple[np.ndarray, int]:
    x, fs = sf.read(path)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(np.float64), int(fs)
