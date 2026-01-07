from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch


def apply_two_fir(dm1: np.ndarray, dm2: np.ndarray, o1: np.ndarray, o2: np.ndarray) -> np.ndarray:
    """
    d_pred = o1 * dm1 + o2 * dm2
    FIR畳み込みは線形畳み込み(full)→教師と長さ合わせ。
    """
    dm1 = np.asarray(dm1, dtype=np.float64)
    dm2 = np.asarray(dm2, dtype=np.float64)
    o1 = np.asarray(o1, dtype=np.float64)
    o2 = np.asarray(o2, dtype=np.float64)

    y1 = np.convolve(dm1, o1, mode="full")
    y2 = np.convolve(dm2, o2, mode="full")
    y = y1 + y2

    # 長さは教師に合わせる（呼び出し側でトリムしても良いが、ここで安全に）
    N = len(dm1)  # dm1, dm2, de は同じ長さの想定
    return y[:N]


def plot_rmt_de_reconstruction(
    de_teacher: np.ndarray,
    dm1: np.ndarray,
    dm2: np.ndarray,
    o1: np.ndarray,
    o2: np.ndarray,
    fs: int,
    title: str = "RMT calibration: d_e reconstruction",
    show_seconds: float = 1.0,
):
    """
    - 時間波形（先頭 show_seconds 秒）
    - 予測誤差（teacher - pred）
    - PSD比較（Welch）
    を作図する（保存は runner の save_all_figures に任せる）
    """
    de_teacher = np.asarray(de_teacher, dtype=np.float64)
    dm1 = np.asarray(dm1, dtype=np.float64)
    dm2 = np.asarray(dm2, dtype=np.float64)

    de_pred = apply_two_fir(dm1, dm2, o1, o2)

    # --- time-domain (zoom) ---
    n_show = int(max(1, show_seconds * fs))
    n_show = min(n_show, len(de_teacher))
    t = np.arange(n_show) / fs

    plt.figure()
    plt.plot(t, de_teacher[:n_show], label="teacher: d_e_hat_dist", alpha=0.8)
    plt.plot(t, de_pred[:n_show], label="pred: o1*dm1 + o2*dm2", alpha=0.8)
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.title(title + " (time-domain)")
    plt.grid(True)
    plt.legend()

    # --- error waveform ---
    err = de_teacher - de_pred
    plt.figure()
    plt.plot(t, err[:n_show])
    plt.xlabel("Time [s]")
    plt.ylabel("Error (teacher - pred)")
    plt.title(title + " (prediction error, zoom)")
    plt.grid(True)

    # --- PSD (Welch) ---
    nperseg = min(4096, len(de_teacher))
    noverlap = nperseg // 2
    f1, Ptt = welch(de_teacher, fs=fs, nperseg=nperseg, noverlap=noverlap)
    f2, Ppp = welch(de_pred, fs=fs, nperseg=nperseg, noverlap=noverlap)
    _, Pee = welch(err, fs=fs, nperseg=nperseg, noverlap=noverlap)

    Lt = 10 * np.log10(Ptt + 1e-30)
    Lp = 10 * np.log10(Ppp + 1e-30)
    Le = 10 * np.log10(Pee + 1e-30)

    plt.figure()
    plt.semilogx(f1[1:], Lt[1:], label="teacher PSD", alpha=0.8)
    plt.semilogx(f2[1:], Lp[1:], label="pred PSD", alpha=0.8)
    plt.semilogx(f1[1:], Le[1:], label="error PSD", alpha=0.8)
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Level [dB]")
    plt.title(title + " (PSD via Welch)")
    plt.grid(True, which="both")
    plt.legend()

    # --- summary numbers (prints) ---
    rms = lambda v: np.sqrt(np.mean(v**2) + 1e-18)
    rel = 20 * np.log10((rms(err) + 1e-18) / (rms(de_teacher) + 1e-18))
    print(f"[RMT diag] rel RMS error (teacher-pred vs teacher): {rel:.2f} dB (more negative is better)")

    return {"de_pred": de_pred, "err": err, "rel_rms_db": rel}
