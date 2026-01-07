from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

def _bandpass(sig: np.ndarray, fs: int, f_lo: float, f_hi: float, order: int = 4) -> np.ndarray:
    nyq = fs / 2.0
    f_lo = max(1.0, float(f_lo))
    f_hi = min(float(f_hi), nyq * 0.98)
    if f_hi <= f_lo:
        raise ValueError(f"Invalid band: f_lo={f_lo}, f_hi={f_hi}, fs={fs}")

    b, a = butter(order, [f_lo / nyq, f_hi / nyq], btype="bandpass")
    # ゼロ位相（評価用に歪みを入れない）。リアルさ優先なら lfilter にしてもOK。
    return filtfilt(b, a, sig).astype(np.float64)

def _pink_voss(n: int, rng: np.random.Generator, n_rows: int = 16) -> np.ndarray:
    """
    Voss-McCartney 法の簡易実装で 1/f ノイズ（ピンク）を作る。
    音質的には十分で、研究用にも扱いやすい。
    """
    n = int(n)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)

    # 各「オクターブ」成分の更新周期を変える
    rows = rng.standard_normal((n_rows, n))
    out = np.zeros(n, dtype=np.float64)

    # row k は 2^k サンプルに1回だけ更新したい → ブロックごとに定数化
    for k in range(n_rows):
        step = 1 << k
        # ブロックごとに先頭値を繰り返す（簡単に更新周期を作る）
        rows[k, :] = np.repeat(rows[k, ::step], step)[:n]
        out += rows[k, :]

    # 平均0、標準偏差1に正規化
    out -= out.mean()
    out /= (out.std() + 1e-12)
    return out

def generate_band_limited_pink(
    fs: int,
    seconds: float,
    band: tuple[float, float] = (30.0, 1500.0),
    seed: int | None = None,
    level: float = 0.8,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """
    バンド制限ピンクノイズ（float64, -1..+1目安）を生成する。
    - band: (f_lo, f_hi) [Hz]
    - level: RMS目標（ざっくり）。最終的に peak も見て安全側に収める。
    - fade_ms: 立ち上がり/立ち下がりでクリックを防ぐ
    """
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    x = _pink_voss(n, rng, n_rows=16)

    f_lo, f_hi = band
    x = _bandpass(x, fs, f_lo, f_hi, order=4)

    # RMS を level に合わせる（過大なときは下げる）
    rms = np.sqrt(np.mean(x**2) + 1e-18)
    if rms > 0:
        x = x * (level / rms)

    # peak で軽く抑える（クリップ回避）
    peak = np.max(np.abs(x)) + 1e-12
    if peak > 1.0:
        x = x / peak

    # フェード
    fade = int(round(fade_ms * 1e-3 * fs))
    fade = max(0, min(fade, n // 4))
    if fade > 1:
        w = np.ones(n, dtype=np.float64)
        ramp = np.linspace(0.0, 1.0, fade)
        w[:fade] *= ramp
        w[-fade:] *= ramp[::-1]
        x *= w

    return x.astype(np.float64)
