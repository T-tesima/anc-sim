from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt
from anc_sim.dsp.fractional_delay import lagrange_frac_delay_taps

def identify_secondary_path_nlms(true_s: np.ndarray,
                                 fs: int,
                                 Lhat: int = 256,
                                 id_seconds: float = 1.5,
                                 mu_id: float = 0.2,
                                 eps: float = 1e-6,
                                 leak: float = 0.0,
                                 snr_db: float = 25.0,
                                 band: tuple[float, float] = (30.0, 1800.0),
                                 frac_delay_jitter: float = 0.25,
                                 extra_int_delay_choices: list[int] | None = None,
                                 mild_nonlinear: float = 0.02,
                                 seed: int | None = None) -> np.ndarray:
    """
    "Measured" secondary path estimate:
    - band-limited identification input
    - observation noise (SNR)
    - integer + fractional timing mismatch
    - mild cubic distortion
    - NLMS FIR identification
    """
    rng = np.random.default_rng(seed)
    if extra_int_delay_choices is None:
        extra_int_delay_choices = [-2, -1, 0, 1, 2]

    Nid = int(id_seconds * fs)
    u = rng.standard_normal(Nid).astype(np.float64)

    # band-limit u
    f1, f2 = float(band[0]), float(band[1])
    f2n = min(f2 / (fs / 2), 0.99)
    f1n = max(f1 / (fs / 2), 1e-6)
    if f2n > f1n:
        b, a = butter(4, [f1n, f2n], btype="bandpass")
        u = filtfilt(b, a, u)

    u /= (np.max(np.abs(u)) + 1e-12)

    # true output + mild nonlinearity
    y_clean = np.convolve(u, true_s, mode="full")[:Nid]
    if mild_nonlinear and mild_nonlinear > 0:
        y_clean = y_clean + float(mild_nonlinear) * (y_clean ** 3)

    # add observation noise by SNR
    sig_pow = float(np.mean(y_clean ** 2) + 1e-18)
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    noise_pow = sig_pow / snr_lin
    v = rng.standard_normal(Nid) * np.sqrt(noise_pow)
    y_obs = y_clean + v

    # apply timing mismatch to identification input (what the estimator "thinks" it drove)
    u_use = u.copy()

    # fractional jitter
    if frac_delay_jitter and frac_delay_jitter > 0:
        Dj = rng.uniform(-abs(frac_delay_jitter), abs(frac_delay_jitter))
        Dabs = abs(Dj)
        hfd = lagrange_frac_delay_taps(Dabs, M=8)
        u_fd = np.convolve(u_use, hfd, mode="full")[:Nid]
        if Dj < 0:
            u_fd = np.concatenate([u_fd[1:], [0.0]])
        u_use = u_fd

    # integer delay mismatch
    dint = int(rng.choice(extra_int_delay_choices))
    if dint > 0:
        u_use = np.concatenate([np.zeros(dint), u_use[:-dint]])
    elif dint < 0:
        u_use = np.concatenate([u_use[-dint:], np.zeros(-dint)])

    # NLMS identify FIR
    w = np.zeros(int(Lhat), dtype=np.float64)
    u_buf = np.zeros(int(Lhat), dtype=np.float64)

    for n in range(Nid):
        u_buf[1:] = u_buf[:-1]
        u_buf[0] = u_use[n]

        yhat = float(np.dot(w, u_buf))
        e = float(y_obs[n] - yhat)

        p = float(np.dot(u_buf, u_buf))
        if p < 1e-12:
            continue

        mu = float(mu_id) / (float(eps) + p)
        w = (1.0 - float(leak)) * w + mu * e * u_buf

    # taper tail (post processing like measurement cleanup)
    taper = np.hanning(len(w)).astype(np.float64)
    w = w * taper
    return w
