from __future__ import annotations
import numpy as np

def lagrange_frac_delay_taps(D: float, M: int = 8) -> np.ndarray:
    """
    Lagrange fractional delay FIR taps for delay D in [0,1) samples (typical usage).
    """
    h = np.ones(M + 1, dtype=np.float64)
    for k in range(M + 1):
        for m in range(M + 1):
            if m != k:
                h[k] *= (D - m) / (k - m)
    return h
