from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

def _bandpass_zerophase(x: np.ndarray, fs: int, band: tuple[float, float], order: int = 4) -> np.ndarray:
    f_lo, f_hi = float(band[0]), float(band[1])
    nyq = fs / 2.0
    f_lo = max(1.0, f_lo)
    f_hi = min(f_hi, nyq * 0.98)
    if f_hi <= f_lo:
        raise ValueError(f"Invalid reference band: {band} for fs={fs}")
    b, a = butter(order, [f_lo / nyq, f_hi / nyq], btype="bandpass")
    return filtfilt(b, a, x).astype(np.float64)

def make_reference_signal(
    x_source: np.ndarray,
    fs: int,
    P_ref: np.ndarray,
    snr_db: float,
    extra_delay_ms: float = 0.0,
    band: tuple[float, float] | None = (30.0, 3000.0),
    seed: int = 0,
) -> np.ndarray:
    """
    x_source: 一次音源の“元信号”（いまのコードでは x）
    P_ref: 一次音源 -> 参照マイクの一次経路IR
    snr_db: 参照のSNR（大きいほど理想に近い）
    extra_delay_ms: 追加の遅延（参照系のI/O遅延など）
    band: 参照マイクの帯域（Noneなら帯域制限しない）
    """
    N = len(x_source)

    # 参照マイクで観測される信号（一次経路を通す）
    x_ref = np.convolve(x_source, P_ref, mode="full")[:N]

    # 追加遅延
    d = int(round(extra_delay_ms * 1e-3 * fs))
    if d > 0:
        x_ref = np.concatenate([np.zeros(d), x_ref])[:N]

    # 帯域制限（参照マイク/回路の帯域のつもり）
    if band is not None:
        x_ref = _bandpass_zerophase(x_ref, fs, band)

    # 参照雑音を加えて SNR を合わせる
    rng = np.random.default_rng(seed)
    sigp = float(np.mean(x_ref**2) + 1e-18)
    noisep = sigp / (10.0 ** (float(snr_db) / 10.0))
    x_ref = x_ref + np.sqrt(noisep) * rng.standard_normal(N)

    return x_ref.astype(np.float64)
