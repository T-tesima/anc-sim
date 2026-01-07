from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

def plot_rmt_observation_filters(o1: np.ndarray, o2: np.ndarray, fs: int, title: str = "RMT Observation Filters"):
    """
    o1, o2 の周波数応答（ゲイン/位相）をプロットする。
    その場で plt.figure() を作るだけ（保存は save_all_figures に任せる）。
    """
    o1 = np.asarray(o1, dtype=np.float64)
    o2 = np.asarray(o2, dtype=np.float64)

    # 周波数応答（ゼロ詰めして見やすく）
    nfft = 8192
    O1 = np.fft.rfft(o1, n=nfft)
    O2 = np.fft.rfft(o2, n=nfft)
    f = np.fft.rfftfreq(nfft, d=1.0/fs)

    # magnitude [dB]
    mag1 = 20*np.log10(np.abs(O1) + 1e-12)
    mag2 = 20*np.log10(np.abs(O2) + 1e-12)

    # phase [deg]（unwrap）
    ph1 = np.unwrap(np.angle(O1)) * 180/np.pi
    ph2 = np.unwrap(np.angle(O2)) * 180/np.pi

    # ---- magnitude plot ----
    plt.figure()
    plt.semilogx(f[1:], mag1[1:], label="|O1(f)| [dB]")
    plt.semilogx(f[1:], mag2[1:], label="|O2(f)| [dB]")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Magnitude [dB]")
    plt.title(title + " - Magnitude")
    plt.grid(True, which="both")
    plt.legend()

    # ---- phase plot ----
    plt.figure()
    plt.semilogx(f[1:], ph1[1:], label="∠O1(f) [deg]")
    plt.semilogx(f[1:], ph2[1:], label="∠O2(f) [deg]")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Phase [deg]")
    plt.title(title + " - Phase (unwrapped)")
    plt.grid(True, which="both")
    plt.legend()

    # ---- time-domain taps ----
    plt.figure()
    n = np.arange(len(o1))
    plt.plot(n, o1, label="o1 taps")
    plt.plot(n, o2, label="o2 taps")
    plt.xlabel("Tap index")
    plt.ylabel("Amplitude")
    plt.title(title + " - Time-domain taps")
    plt.grid(True)
    plt.legend()
