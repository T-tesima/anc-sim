# src/anc_sim/identification/secondary_id_nlms.py
from __future__ import annotations
import numpy as np
from scipy.signal import butter, filtfilt

def identify_secondary_path(
    true_s: np.ndarray,
    fs: int,
    Lhat: int = 256,
    id_seconds: float = 1.5,
    mu_id: float = 0.2,
    eps: float = 1e-6,
    leak: float = 0.0,
    snr_db: float = 35.0,
    band: tuple[float, float] = (30.0, 1800.0),
    mild_nonlinear: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """
    Offline NLMS identification of secondary path:
      u -> (true_s) -> y_obs  を生成し、NLMSで FIR(長さLhat) を同定して返す。
    実測っぽさ:
      - 入力を帯域制限
      - 出力にSNR相当の観測ノイズ
      - (任意) 軽い非線形
    """
    rng = np.random.default_rng(seed)
    N = max(1, int(id_seconds * fs))

    # identification input (band-limited noise)
    u = rng.standard_normal(N).astype(np.float64)

    f1, f2 = float(band[0]), float(band[1])
    f1n = max(f1 / (fs / 2), 1e-6)
    f2n = min(f2 / (fs / 2), 0.99)
    if f2n > f1n:
        b, a = butter(4, [f1n, f2n], btype="bandpass")
        u = filtfilt(b, a, u)

    u /= (np.max(np.abs(u)) + 1e-12)

    # true output
    y_clean = np.convolve(u, true_s, mode="full")[:N]
    if mild_nonlinear and mild_nonlinear > 0:
        y_clean = y_clean + float(mild_nonlinear) * (y_clean ** 3)

    # add observation noise (SNR)
    sig_pow = float(np.mean(y_clean ** 2) + 1e-18)
    snr_lin = 10.0 ** (float(snr_db) / 10.0)
    noise_pow = sig_pow / snr_lin
    y_obs = y_clean + rng.standard_normal(N) * np.sqrt(noise_pow)

    # NLMS FIR identification
    L = int(Lhat)
    w = np.zeros(L, dtype=np.float64)
    u_buf = np.zeros(L, dtype=np.float64)

    for n in range(N):
        u_buf[1:] = u_buf[:-1]
        u_buf[0] = u[n]

        y_hat = float(np.dot(w, u_buf))
        e = float(y_obs[n] - y_hat)

        p = float(np.dot(u_buf, u_buf))
        if p < 1e-12:
            continue

        mu = float(mu_id) / (float(eps) + p)
        w = (1.0 - float(leak)) * w + mu * e * u_buf

    return w
