from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt

def _band_limited_noise(N: int, fs: int, band: tuple[float, float], seed: int | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(N).astype(np.float64)

    f1, f2 = float(band[0]), float(band[1])
    f2n = min(f2 / (fs / 2), 0.99)
    f1n = max(f1 / (fs / 2), 1e-6)
    if f2n > f1n:
        b, a = butter(4, [f1n, f2n], btype="bandpass")
        u = filtfilt(b, a, u)

    u = u / (np.max(np.abs(u)) + 1e-12)
    return u

def build_rmt_calibration_signals(
    x_ref: np.ndarray,
    fs: int,
    # primary paths (disturbance)
    P_e: np.ndarray, P_m1: np.ndarray, P_m2: np.ndarray,
    # true secondary paths (control -> mic)
    G_e: np.ndarray, G_m1: np.ndarray, G_m2: np.ndarray,
    # estimated secondary paths (for subtraction)
    Ghat_e: np.ndarray, Ghat_m1: np.ndarray, Ghat_m2: np.ndarray,
    # calibration settings
    calib_seconds: float,
    u_band: tuple[float, float],
    u_level: float,
    seed: int = 0,
) -> dict:
    """
    Paper-like calibration:
      - generate a control-like signal u_cal (band-limited)
      - compute mic pressures including control sound: p = d + G*u
      - estimate disturbances by subtracting estimated control contribution:
          d_hat = p - Ghat*u
      Returns dm1_hat, dm2_hat, de_hat_dist for observation-filter fitting.
    """
    N = int(calib_seconds * fs)
    N = min(N, len(x_ref))
    x = x_ref[:N].astype(np.float64)

    # disturbance-only components
    d_e = np.convolve(x, P_e, mode="full")[:N]
    d_m1 = np.convolve(x, P_m1, mode="full")[:N]
    d_m2 = np.convolve(x, P_m2, mode="full")[:N]

    # control-like calibration signal
    u = _band_limited_noise(N, fs, u_band, seed=seed + 999)
    u = u * float(u_level)  # set level

    # true control contributions
    ye_true  = np.convolve(u, G_e,  mode="full")[:N]
    ym1_true = np.convolve(u, G_m1, mode="full")[:N]
    ym2_true = np.convolve(u, G_m2, mode="full")[:N]

    # measured pressures at each mic
    p_e  = d_e  + ye_true
    p_m1 = d_m1 + ym1_true
    p_m2 = d_m2 + ym2_true

    # subtract estimated control contribution to estimate disturbances
    ye_hat  = np.convolve(u, Ghat_e,  mode="full")[:N]
    ym1_hat = np.convolve(u, Ghat_m1, mode="full")[:N]
    ym2_hat = np.convolve(u, Ghat_m2, mode="full")[:N]

    d_e_hat_dist  = p_e  - ye_hat
    d_m1_hat_dist = p_m1 - ym1_hat
    d_m2_hat_dist = p_m2 - ym2_hat

    return {
        "N": N,
        "u_cal": u,
        "d_e": d_e, "d_m1": d_m1, "d_m2": d_m2,
        "p_e": p_e, "p_m1": p_m1, "p_m2": p_m2,
        "d_e_hat_dist": d_e_hat_dist,
        "d_m1_hat_dist": d_m1_hat_dist,
        "d_m2_hat_dist": d_m2_hat_dist,
    }
