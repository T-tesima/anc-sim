from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from scipy.signal import butter, sosfilt


def _bandpass_causal(x: np.ndarray, fs: int, band: Tuple[float, float], order: int = 4) -> np.ndarray:
    """Causal bandpass (no filtfilt)."""
    f_lo, f_hi = float(band[0]), float(band[1])
    nyq = fs / 2.0
    f_lo = max(1.0, f_lo)
    f_hi = min(f_hi, nyq * 0.98)
    if f_hi <= f_lo:
        raise ValueError(f"Invalid band: {band} for fs={fs}")
    sos = butter(order, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
    return sosfilt(sos, x).astype(np.float64)


def _band_limited_noise(fs: int, N: int, band: Tuple[float, float], seed: int, level: float = 0.8) -> np.ndarray:
    """Band-limited white noise, causal filtering."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(N).astype(np.float64)
    u = _bandpass_causal(u, fs, band, order=4)

    # normalize to RMS ~= level (roughly)
    rms = float(np.sqrt(np.mean(u * u) + 1e-18))
    if rms > 0:
        u = u * (float(level) / rms)
    return u


def _convolve_N(x: np.ndarray, h: np.ndarray, N: int) -> np.ndarray:
    return np.convolve(x, h, mode="full")[:N]


def build_rmt_calibration_signals(
    *,
    # ★NEW: physical source drive for primary disturbances
    x_drive: np.ndarray,
    # reference signal (can be non-ideal); used only as "available reference" if needed
    x_ref: np.ndarray,
    fs: int,
    # primary paths: source -> each mic (remote/monitor)
    P_e: np.ndarray, P_m1: np.ndarray, P_m2: np.ndarray,
    # true secondary paths: control -> each mic
    G_e: np.ndarray, G_m1: np.ndarray, G_m2: np.ndarray,
    # estimated secondary paths used to form disturbance estimates
    Ghat_e: np.ndarray, Ghat_m1: np.ndarray, Ghat_m2: np.ndarray,
    # calibration settings
    calib_seconds: float,
    u_band: Tuple[float, float] = (30.0, 1800.0),
    u_level: float = 0.8,
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Build signals for fitting observation filters o1,o2 in RMT.

    Key point:
      - True disturbances d_* MUST be generated from x_drive (physical source drive),
        NOT from x_ref (reference mic observation).

    During calibration we inject control signal u_cal and observe pressures:
      p_* = d_* + (G_* * u_cal)

    Then form estimated disturbances using Ghat:
      d_*_hat = p_* - (Ghat_* * u_cal)

    Finally, the "teacher" for O fitting is d_e_hat at the remote point.
    """
    x_drive = np.asarray(x_drive, dtype=np.float64)
    x_ref = np.asarray(x_ref, dtype=np.float64)
    N_all = int(min(len(x_drive), len(x_ref)))
    if N_all <= 0:
        raise ValueError("x_drive/x_ref length must be > 0")

    N = int(round(float(calib_seconds) * fs))
    N = int(min(N, N_all))
    if N <= 0:
        raise ValueError("calib_seconds too short for given fs / signals")

    x_drive = x_drive[:N]
    x_ref = x_ref[:N]  # not used for physics, but returned for logging/consistency

    # calibration control injection (band-limited noise)
    u_cal = _band_limited_noise(fs=fs, N=N, band=u_band, seed=seed, level=float(u_level))

    # ---- true disturbances from x_drive ----
    d_e = _convolve_N(x_drive, P_e, N)
    d_m1 = _convolve_N(x_drive, P_m1, N)
    d_m2 = _convolve_N(x_drive, P_m2, N)

    # ---- true control contribution ----
    y_e = _convolve_N(u_cal, G_e, N)
    y_m1 = _convolve_N(u_cal, G_m1, N)
    y_m2 = _convolve_N(u_cal, G_m2, N)

    # ---- true observed pressures at mics during calibration ----
    p_e = d_e + y_e
    p_m1 = d_m1 + y_m1
    p_m2 = d_m2 + y_m2

    # ---- estimated control contributions using estimated secondary paths ----
    yhat_e = _convolve_N(u_cal, Ghat_e, N)
    yhat_m1 = _convolve_N(u_cal, Ghat_m1, N)
    yhat_m2 = _convolve_N(u_cal, Ghat_m2, N)

    # ---- estimated disturbances (what O sees) ----
    d_e_hat_dist = p_e - yhat_e
    d_m1_hat_dist = p_m1 - yhat_m1
    d_m2_hat_dist = p_m2 - yhat_m2

    return {
        "N": np.array([N], dtype=np.int64),

        "x_drive": x_drive,
        "x_ref": x_ref,

        "u_cal": u_cal,

        "d_e": d_e,
        "d_m1": d_m1,
        "d_m2": d_m2,

        "p_e": p_e,
        "p_m1": p_m1,
        "p_m2": p_m2,

        "d_e_hat_dist": d_e_hat_dist,
        "d_m1_hat_dist": d_m1_hat_dist,
        "d_m2_hat_dist": d_m2_hat_dist,
    }
