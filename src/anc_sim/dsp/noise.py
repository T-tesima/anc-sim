from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt


def _bandpass(
    sig: np.ndarray,
    fs: int,
    f_lo: float,
    f_hi: float,
    order: int = 6,
    *,
    zero_phase: bool = False,
) -> np.ndarray:
    """
    Bandpass filter.
    - zero_phase=False: 因果（sosfilt）  ← ANCシミュレーションでは基本こちら推奨
    - zero_phase=True : ゼロ位相（sosfiltfilt）← 評価目的などでのみ使用推奨
    """
    nyq = fs / 2.0
    f_lo = max(1.0, float(f_lo))
    f_hi = min(float(f_hi), nyq * 0.98)
    if f_hi <= f_lo:
        raise ValueError(f"Invalid band: f_lo={f_lo}, f_hi={f_hi}, fs={fs}")

    sos = butter(order, [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")

    x = sig.astype(np.float64, copy=False)
    if zero_phase:
        return sosfiltfilt(sos, x).astype(np.float64)
    return sosfilt(sos, x).astype(np.float64)


def _apply_fade(x: np.ndarray, fs: int, fade_ms: float) -> np.ndarray:
    n = len(x)
    fade = int(round(float(fade_ms) * 1e-3 * fs))
    fade = max(0, min(fade, n // 4))
    if fade <= 1:
        return x

    w = np.ones(n, dtype=np.float64)
    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float64)
    w[:fade] *= ramp
    w[-fade:] *= ramp[::-1]
    return x * w


def _rms_normalize(x: np.ndarray, target_rms: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    if rms > 0:
        x = x * (float(target_rms) / rms)
    return x


def _peak_guard(x: np.ndarray, peak_max: float = 0.999) -> np.ndarray:
    pk = float(np.max(np.abs(x)) + 1e-12)
    if pk > peak_max:
        x = x * (peak_max / pk)
    return x


def _pink_voss(n: int, rng: np.random.Generator, n_rows: int = 16) -> np.ndarray:
    """
    Voss-McCartney の簡易版で 1/f（ピンク）ノイズを生成。
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)

    rows = rng.standard_normal((n_rows, n))
    out = np.zeros(n, dtype=np.float64)

    for k in range(n_rows):
        step = 1 << k
        rows[k, :] = np.repeat(rows[k, ::step], step)[:n]
        out += rows[k, :]

    out -= float(out.mean())
    out /= float(out.std() + 1e-12)
    return out.astype(np.float64)


def generate_band_limited_pink(
    fs: int,
    seconds: float,
    band: tuple[float, float] = (30.0, 1500.0),
    seed: int | None = None,
    level: float = 0.8,
    fade_ms: float = 20.0,
    *,
    zero_phase: bool = False,
    bp_order: int = 6,
    n_rows: int = 16,
) -> np.ndarray:
    """
    バンド制限ピンクノイズ（float64）
    - zero_phase: True にすると非因果（評価用途向け）。デフォルト False（因果）
    """
    rng = np.random.default_rng(seed)
    n = int(round(float(seconds) * fs))

    x = _pink_voss(n, rng, n_rows=int(n_rows))

    f_lo, f_hi = float(band[0]), float(band[1])
    x = _bandpass(x, fs, f_lo, f_hi, order=int(bp_order), zero_phase=bool(zero_phase))

    # スケーリング + クリック回避
    x = _rms_normalize(x, float(level))
    x = _peak_guard(x, peak_max=0.999)
    x = _apply_fade(x, fs, float(fade_ms))

    return x.astype(np.float64)


def generate_band_limited_white(
    fs: int,
    seconds: float,
    band: tuple[float, float] = (30.0, 3000.0),
    seed: int | None = None,
    level: float = 0.8,
    fade_ms: float = 20.0,
    *,
    zero_phase: bool = False,
    bp_order: int = 6,
) -> np.ndarray:
    """
    バンド制限ホワイトノイズ（float64）
    - zero_phase: True にすると非因果（評価用途向け）。デフォルト False（因果）
    """
    rng = np.random.default_rng(seed)
    n = int(round(float(seconds) * fs))

    x = rng.standard_normal(n).astype(np.float64)
    x -= float(x.mean())

    f_lo, f_hi = float(band[0]), float(band[1])
    x = _bandpass(x, fs, f_lo, f_hi, order=int(bp_order), zero_phase=bool(zero_phase))

    x = _rms_normalize(x, float(level))
    x = _peak_guard(x, peak_max=0.999)
    x = _apply_fade(x, fs, float(fade_ms))

    return x.astype(np.float64)
